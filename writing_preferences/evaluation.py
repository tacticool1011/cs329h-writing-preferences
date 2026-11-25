"""Primary analysis: four conditions on the original learning and test split.

Test predictions use first presentations of the test pairs only. Repeats are
never used here.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .core import accuracy, fit_map, log_loss, posterior
from .priors import pooled_center

CONDITIONS = ("population", "samples_only", "comparisons_only", "samples_and_comparisons")


def evaluate(ds, tuner, weights=None, true_probability=None):
    """Score every participant with nonzero weight.

    weights are bootstrap multiplicities. The evaluated person is removed from
    the population fit and from tuning however many copies were drawn, and
    their own learning choices update their model once.

    true_probability (participants, pairs) is only known in simulations. When
    given, test predictions are also scored by expected log loss against it,
    which removes test label noise from the reference effect.
    """
    n = len(ds.participants)
    weight = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    loss = np.full((n, 4), np.nan)
    correct = loss.copy()
    expected = loss.copy()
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
            if true_probability is not None:
                expected[i, c] = log_loss(p, true_probability[i, test])
            centers[i, c] = fit_map(ds.a[used], ds.b[used], answers[used], center, tau, beta)
    scored = ~np.isnan(loss[:, 0])
    if not scored.any():
        raise ValueError("No participant has test answers")
    mean = lambda values: np.average(values[scored], axis=0, weights=weight[scored])
    mean_loss, mean_correct = mean(loss), mean(correct)
    result = {
        "conditions": {name: {"log_loss": float(mean_loss[c]), "accuracy": float(mean_correct[c])}
                       for c, name in enumerate(CONDITIONS)},
        "delta_after_feedback": float(mean_loss[3] - mean_loss[2]),
        "delta_before_feedback": float(mean_loss[1] - mean_loss[0]),
        "per_participant": {"log_loss": loss, "accuracy": correct,
                            "map_ideal_point": centers, "tau_beta": settings},
    }
    if true_probability is not None:
        mean_expected = mean(expected)
        result["expected_delta_after_feedback"] = float(mean_expected[3] - mean_expected[2])
        result["expected_delta_before_feedback"] = float(mean_expected[1] - mean_expected[0])
    return result


_shared = {}


def _start(ds, tuner):
    _shared["ds"], _shared["tuner"] = ds, tuner


def _one(frequencies):
    result = evaluate(_shared["ds"], _shared["tuner"], frequencies)
    return result["delta_after_feedback"], result["delta_before_feedback"]


def bootstrap(ds, tuner, resamples=1000, seed=329, jobs=1, keep_draws=False, progress=None):
    """Participant bootstrap with full refitting and retuning per resample.

    The interval is the 2.5th to 97.5th percentile of the resampled deltas.
    keep_draws also returns the deltas, which the simulation uses to judge how
    many resamples are needed for stable interval endpoints. progress, if
    given, is called once after each finished resample.
    """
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
    deltas = []
    if jobs > 1:
        with ProcessPoolExecutor(jobs, initializer=_start, initargs=(ds, tuner)) as pool:
            for delta in pool.map(_one, draws, chunksize=max(1, resamples // (jobs * 32))):
                deltas.append(delta)
                if progress:
                    progress()
    else:
        _start(ds, tuner)
        for frequencies in draws:
            deltas.append(_one(frequencies))
            if progress:
                progress()
    after, before = np.array(deltas).T
    result = {
        "resamples": resamples, "seed": seed, "degenerate_resamples_redrawn": redrawn,
        "delta_after_feedback_interval": np.quantile(after, [0.025, 0.975]).tolist(),
        "delta_before_feedback_interval": np.quantile(before, [0.025, 0.975]).tolist(),
    }
    if keep_draws:
        result["delta_after_feedback_draws"] = after
        result["delta_before_feedback_draws"] = before
    return result
