"""Checks of how much three features can explain, separate from the primary test.

These use each person's first answer to all 32 pairs, so they see test labels
and must be reported apart from the primary comparison. A repeated pair's
second answer is used only for repeat agreement, never for fitting, so
excluding a pair always excludes both of its presentations.

Two per-person models are fitted by penalized logistic regression:

ideal point  logit = w.(zA - zB) + s * offset, with s > 0. This is the
             proposal's model with theta = w / s and a free beta = s.
flexible     logit = w.(zA - zB) + v.(zA^2 - zB^2). The ideal point model is
             the special case where every entry of v equals -s / 2.

Both are shrunk toward the proposal's model at theta = 0 and beta = 1.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .core import accuracy, design, log_loss
from .data import FEATURES

MODELS = ("ideal_point", "flexible")


def model_design(a, b, model):
    """Return features, the coefficients shrunk toward, and lower bounds."""
    d, offset = design(a, b)
    if model == "ideal_point":
        return (np.column_stack([d, offset]), np.array([0, 0, 0, 1.0]),
                [(None, None)] * 3 + [(1e-6, None)])
    return (np.column_stack([d, a * a - b * b]), np.array([0, 0, 0, -0.5, -0.5, -0.5]),
            [(None, None)] * 6)


def fit(x, y, target, bounds, penalty):
    def objective(coefficients):
        logits = np.einsum("ij,j->i", x, coefficients)
        gap = coefficients - target
        loss = np.sum(np.logaddexp(0, logits) - y * logits) + penalty * np.dot(gap, gap) / 2
        return loss, np.einsum("ij,i->j", x, expit(logits) - y) + penalty * gap

    result = minimize(objective, target, jac=True, method="L-BFGS-B", bounds=bounds)
    if not result.success:
        raise RuntimeError(f"Diagnostic fit failed: {result.message}")
    return result.x


def person_fit(ds, person, model, penalty):
    """In-sample and leave-one-pair-out probabilities for one participant."""
    answered = np.flatnonzero(~np.isnan(ds.labels[person]))
    x, target, bounds = model_design(ds.a[answered], ds.b[answered], model)
    y = ds.labels[person, answered]
    inside = expit(np.einsum("ij,j->i", x, fit(x, y, target, bounds, penalty)))
    outside = np.empty(len(y))
    for k in range(len(y)):
        keep = np.arange(len(y)) != k
        outside[k] = expit(np.dot(x[k], fit(x[keep], y[keep], target, bounds, penalty)))
    return answered, y, inside, outside


def _summary(values):
    values = np.asarray(values, dtype=float)
    spread = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return {"mean": float(values.mean()), "standard_error_across_participants": spread}


def representation(ds, penalty=1.0):
    """Optimistic fit, excluded-pair prediction and scenario residuals."""
    people = range(len(ds.participants))
    report, kept = {"penalty": penalty, "chance_log_loss": float(np.log(2))}, {}
    for model in MODELS:
        scores = {key: [] for key in ("in_sample_log_loss", "in_sample_accuracy",
                                      "excluded_pair_log_loss", "excluded_pair_accuracy")}
        for person in people:
            pairs, y, inside, outside = person_fit(ds, person, model, penalty)
            scores["in_sample_log_loss"].append(log_loss(inside, y))
            scores["in_sample_accuracy"].append(accuracy(inside, y))
            scores["excluded_pair_log_loss"].append(log_loss(outside, y))
            scores["excluded_pair_accuracy"].append(accuracy(outside, y))
            kept[model, person] = pairs, y, outside
        report[model] = {key: {**_summary(values), "per_participant": values}
                         for key, values in scores.items()}

    # Signed residuals of the ideal point model's excluded-pair predictions.
    # Positive means people chose the draft that is higher on that feature
    # more often than predicted in that scenario.
    by_scenario = {}
    for scenario in sorted(set(ds.scenario)):
        losses, signed = [], [[] for _ in FEATURES]
        for person in people:
            pairs, y, outside = kept["ideal_point", person]
            here = ds.scenario[pairs] == scenario
            if not here.any():
                continue
            losses.append(log_loss(outside[here], y[here]))
            direction = np.sign(ds.a[pairs[here]] - ds.b[pairs[here]])
            for f in range(len(FEATURES)):
                varies = direction[:, f] != 0
                if varies.any():
                    signed[f].append(np.mean(direction[varies, f] * (y[here] - outside[here])[varies]))
        by_scenario[scenario] = {
            "pairs": int(np.sum(ds.scenario == scenario)),
            "excluded_pair_log_loss": _summary(losses),
            "signed_residual": {name: _summary(signed[f]) for f, name in enumerate(FEATURES) if signed[f]},
        }
    report["ideal_point_by_scenario_exploratory"] = by_scenario
    return report


def repeat_agreement(ds, resamples=2000, seed=329):
    """Share of repeated questions answered the same way both times.

    The interval resamples participants. The converted figure assumes each
    answer independently matches a stable preference with one common
    probability; when difficulty varies across pairs it overstates that
    probability, so treat it as a rough upper reference only.
    """
    both = ~np.isnan(ds.repeats) & ~np.isnan(ds.labels)
    if not both.any():
        return {"repeat_answers": 0}
    same = (both & (ds.labels == ds.repeats)).sum(axis=1).astype(float)
    count = both.sum(axis=1).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(count), size=(resamples, len(count)))
    totals = count[draws].sum(axis=1)
    rates = same[draws].sum(axis=1)[totals > 0] / totals[totals > 0]
    convert = lambda rate: float((1 + np.sqrt(max(0.0, 2 * rate - 1))) / 2)
    rate, interval = float(same.sum() / count.sum()), np.quantile(rates, [0.025, 0.975]).tolist()
    return {
        "repeat_answers": int(count.sum()), "participants_with_repeats": int((count > 0).sum()),
        "agreement": rate, "agreement_interval": interval,
        "assumption_dependent_match_probability": convert(rate),
        "assumption_dependent_interval": [convert(end) for end in interval],
    }
