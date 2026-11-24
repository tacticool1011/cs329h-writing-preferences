"""Primary analysis: four conditions on the original learning and test split.

Test predictions use first presentations of the test pairs only. Repeats are
never used here.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .core import accuracy, fit_map, log_loss, posterior
from .priors import pooled_center

CONDITIONS = ("population", "samples_only", "comparisons_only", "samples_and_comparisons")


def evaluate(ds, tuner, weights=None):
    """Score every participant with nonzero weight.

    weights are bootstrap multiplicities. The evaluated person is removed from
    the population fit and from tuning however many copies were drawn, and
    their own learning choices update their model once.
    """
    n = len(ds.participants)
    weight = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    loss = np.full((n, 4), np.nan)
    correct = loss.copy()
    centers = np.full((n, 4, 3), np.nan)
    settings = np.full((n, 2), np.nan)
    for i in np.flatnonzero(weight):
        answers = ds.labels[i]
        learn = ds.learn & ~np.isnan(answers)
        test = ds.test & ~np.isnan(answers)
        if not test.any():
            continue
        tau, beta, _ = tuner.select(weight, i)
        others = weight.copy()
        others[i] = 0
        population = pooled_center(ds, others, beta)
        settings[i] = tau, beta
        for c, (center, use_choices) in enumerate(((population, False), (ds.writing[i], False),
                                                   (population, True), (ds.writing[i], True))):
            used = learn if use_choices else np.zeros_like(learn)
            fitted = posterior(ds.a[used], ds.b[used], answers[used], center, tau, beta, tuner.order)
            p = fitted.predict(ds.a[test], ds.b[test])
            loss[i, c] = log_loss(p, answers[test])
            correct[i, c] = accuracy(p, answers[test])
            centers[i, c] = fit_map(ds.a[used], ds.b[used], answers[used], center, tau, beta)
    scored = ~np.isnan(loss[:, 0])
    if not scored.any():
        raise ValueError("No participant has test answers")
    mean = lambda values: np.average(values[scored], axis=0, weights=weight[scored])
    mean_loss, mean_correct = mean(loss), mean(correct)
    return {
        "conditions": {name: {"log_loss": float(mean_loss[c]), "accuracy": float(mean_correct[c])}
                       for c, name in enumerate(CONDITIONS)},
        "delta_after_feedback": float(mean_loss[3] - mean_loss[2]),
        "delta_before_feedback": float(mean_loss[1] - mean_loss[0]),
        "per_participant": {"log_loss": loss, "accuracy": correct,
                            "map_ideal_point": centers, "tau_beta": settings},
    }


_shared = {}


def _start(ds, tuner):
    _shared["ds"], _shared["tuner"] = ds, tuner


def _one(frequencies):
    result = evaluate(_shared["ds"], _shared["tuner"], frequencies)
    return result["delta_after_feedback"], result["delta_before_feedback"]


def bootstrap(ds, tuner, resamples=1000, seed=329, jobs=1):
    """Participant bootstrap with full refitting and retuning per resample."""
    if resamples < 2:
        raise ValueError("Need at least two bootstrap resamples")
    n = len(ds.participants)
    rng = np.random.default_rng(seed)
    draws, redrawn = [], 0
    while len(draws) < resamples:
        frequencies = rng.multinomial(n, np.full(n, 1 / n))
        if np.count_nonzero(frequencies) < 3:  # tuning needs two people besides the evaluated one
            redrawn += 1
            continue
        draws.append(frequencies)
    tuner.warm()
    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=_start, initargs=(ds, tuner)) as pool:
            deltas = list(pool.map(_one, draws, chunksize=max(1, resamples // (jobs * 8))))
    else:
        _start(ds, tuner)
        deltas = [_one(frequencies) for frequencies in draws]
    after, before = np.array(deltas).T
    return {
        "resamples": resamples, "seed": seed, "degenerate_resamples_redrawn": redrawn,
        "delta_after_feedback_interval": np.quantile(after, [0.025, 0.975]).tolist(),
        "delta_before_feedback_interval": np.quantile(before, [0.025, 0.975]).tolist(),
    }
