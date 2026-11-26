"""Population prior center and selection of the prior spread (and beta).

Everything here uses learning choices only. Test answers and repeats are never
read, so tuning cannot see the evaluation labels.
"""

from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .core import design, log_loss, posterior


def pooled_center(ds, weights, beta):
    """Penalized ideal point fitted to the weighted participants' learning choices.

    A participant with weight zero contributes nothing, which is how the
    evaluated person (and a validation person) are excluded.
    """
    answers = ds.labels[:, ds.learn]
    seen = ~np.isnan(answers)
    weight = np.asarray(weights, dtype=float)[:, None] * seen
    count = weight.sum(axis=0)
    wins = (weight * np.nan_to_num(answers)).sum(axis=0)
    if count.sum() == 0:
        raise ValueError("No other participants' learning choices remain")
    d, offset = design(ds.a[ds.learn], ds.b[ds.learn])

    def objective(center):
        logits = beta * (np.einsum("ij,j->i", d, center) + offset)
        loss = np.sum(count * np.logaddexp(0, logits) - wins * logits) + np.dot(center, center) / 2
        return loss, beta * np.einsum("ij,i->j", d, count * expit(logits) - wins) + center

    result = minimize(objective, np.zeros(3), jac=True, method="BFGS")
    if not result.success and np.linalg.norm(result.jac) > 1e-4:
        raise RuntimeError(f"Population fit failed: {result.message}")
    return result.x


class Tuner:
    """Choose tau and beta from other participants' learning choices.

    Each other participant's learning pairs are split once into fitting and
    validation pairs (8 and 4 when there are 12). For every candidate setting,
    that participant's fitting choices update a prior centered either on the
    population (fitted without them and without the evaluated person) or on
    their own writing, and the four validation choices are scored. The setting
    with the lowest validation log loss, averaged over participants and both
    centers, is chosen. Ties go to the value closest to 1.

    The relative writing prior is tuned the same way with one substitution: the
    writing center becomes the population center plus the difference between
    that participant's writing and the remaining participants' average writing.
    """

    def __init__(self, ds, taus=(0.5, 1.0, 2.0), betas=(1.0,), order=11, seed=329):
        self.ds, self.order = ds, order
        learning = np.flatnonzero(ds.learn)
        held = np.random.default_rng(seed).permutation(learning)[:max(1, round(len(learning) / 3))]
        self.validate = np.zeros(len(ds.learn), dtype=bool)
        self.validate[held] = True
        self.fit = ds.learn & ~self.validate
        self.grid = sorted(product(taus, betas),
                           key=lambda setting: (abs(np.log(setting[0])), abs(np.log(setting[1]))))
        self._writing = {}

    def loss(self, person, center, tau, beta):
        answers = self.ds.labels[person]
        fit = self.fit & ~np.isnan(answers)
        validate = self.validate & ~np.isnan(answers)
        if not validate.any():
            return np.nan
        fitted = posterior(self.ds.a[fit], self.ds.b[fit], answers[fit], center, tau, beta, self.order)
        return log_loss(fitted.predict(self.ds.a[validate], self.ds.b[validate]), answers[validate])

    def writing_loss(self, person, tau, beta):
        """Does not depend on who else is in the sample, so compute it once."""
        key = (person, tau, beta)
        if key not in self._writing:
            self._writing[key] = self.loss(person, self.ds.writing[person], tau, beta)
        return self._writing[key]

    def warm(self):
        for person in range(len(self.ds.participants)):
            for tau, beta in self.grid:
                self.writing_loss(person, tau, beta)
        return self

    def select(self, weights, exclude):
        """Return (tau, beta, scores) without using the excluded person's data."""
        return self.select_both(weights, exclude, relative=False)["proposal"]

    def select_both(self, weights, exclude, relative=True):
        """Settings for the proposal's writing prior and for the relative one.

        Returns {"proposal": (tau, beta, scores), "relative": (tau, beta, scores)}.
        The proposal's selection is the same whether or not relative is requested.
        """
        weight = np.asarray(weights, dtype=float).copy()
        weight[exclude] = 0
        totals = {arm: np.zeros(len(self.grid))
                  for arm in (("proposal", "relative") if relative else ("proposal",))}
        mass = 0.0
        for person in np.flatnonzero(weight):
            others = weight.copy()
            others[person] = 0
            if not others.any() or np.isnan(self.writing_loss(person, *self.grid[0])):
                continue
            if relative:
                gap = self.ds.writing[person] - np.average(self.ds.writing, axis=0, weights=others)
            centers = {}
            for index, (tau, beta) in enumerate(self.grid):
                if beta not in centers:
                    centers[beta] = pooled_center(self.ds, others, beta)
                population = self.loss(person, centers[beta], tau, beta)
                totals["proposal"][index] += (weight[person]
                                              * (population + self.writing_loss(person, tau, beta)) / 2)
                if relative:
                    shifted = self.loss(person, centers[beta] + gap, tau, beta)
                    totals["relative"][index] += weight[person] * (population + shifted) / 2
            mass += weight[person]
        if mass == 0:
            raise ValueError("Tuning needs at least two other participants with validation answers")
        chosen = {}
        for arm, total in totals.items():
            scores = total / mass
            best = int(np.flatnonzero(scores <= scores.min() + 1e-12)[0])
            chosen[arm] = self.grid[best][0], self.grid[best][1], scores
        return chosen
