"""Primary analysis: four conditions on the original learning and test split.

Test predictions use first presentations of the test pairs only. Repeats are
never used here.

A second arm repeats the whole procedure with a relative writing prior, as a
prespecified sensitivity analysis. Its center is the population center plus
the difference between the person's writing and the other participants'
average writing. A gap between how everyone writes in the survey and what they
prefer, such as everyone writing short emails, cancels out of that difference.
The relative arm selects its own tau and beta with the relative center in
place of the writing center, and is compared with population and comparisons
only conditions fitted at those settings. Nothing in it feeds back into the
primary arm, so adding it does not change any primary number.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .core import accuracy, fit_map, log_loss, posterior
from .priors import pooled_center

CONDITIONS = ("population", "samples_only", "comparisons_only", "samples_and_comparisons")
RELATIVE_CONDITIONS = ("relative_arm_population", "relative_samples_only",
                       "relative_arm_comparisons_only", "relative_samples_and_comparisons")

# Each comparison is (writing condition, baseline condition) as column numbers
# in the order CONDITIONS + RELATIVE_CONDITIONS. Negative means writing helps.
COMPARISONS = {"delta_after_feedback": (3, 2), "delta_before_feedback": (1, 0),
               "relative_delta_after_feedback": (7, 6), "relative_delta_before_feedback": (5, 4)}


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
    names = CONDITIONS + RELATIVE_CONDITIONS
    loss = np.full((n, len(names)), np.nan)
    correct = loss.copy()
    expected = loss.copy()
    centers = np.full((n, len(names), 3), np.nan)
    settings = {"proposal": np.full((n, 2), np.nan), "relative": np.full((n, 2), np.nan)}
    for i in np.flatnonzero(weight):
        answers = ds.labels[i]
        learn = ds.learn & ~np.isnan(answers)
        test = ds.test & ~np.isnan(answers)
        if not test.any():
            continue
        chosen = tuner.select_both(weight, i)
        others = weight.copy()
        others[i] = 0
        gap = ds.writing[i] - np.average(ds.writing, axis=0, weights=others)
        populations, c = {}, 0
        for arm in ("proposal", "relative"):
            tau, beta, _ = chosen[arm]
            settings[arm][i] = tau, beta
            if beta not in populations:
                populations[beta] = pooled_center(ds, others, beta)
            population = populations[beta]
            writing = ds.writing[i] if arm == "proposal" else population + gap
            for center, use_choices in ((population, False), (writing, False),
                                        (population, True), (writing, True)):
                used = learn if use_choices else np.zeros_like(learn)
                fitted = posterior(ds.a[used], ds.b[used], answers[used], center, tau, beta,
                                   tuner.order)
                p = fitted.predict(ds.a[test], ds.b[test])
                loss[i, c] = log_loss(p, answers[test])
                correct[i, c] = accuracy(p, answers[test])
                if true_probability is not None:
                    expected[i, c] = log_loss(p, true_probability[i, test])
                centers[i, c] = fit_map(ds.a[used], ds.b[used], answers[used], center, tau, beta)
                c += 1
    scored = ~np.isnan(loss[:, 0])
    if not scored.any():
        raise ValueError("No participant has test answers")
    mean = lambda values: np.average(values[scored], axis=0, weights=weight[scored])
    mean_loss, mean_correct = mean(loss), mean(correct)
    scores = lambda c: {"log_loss": float(mean_loss[c]), "accuracy": float(mean_correct[c])}
    result = {
        "conditions": {name: scores(c) for c, name in enumerate(CONDITIONS)},
        "relative_conditions": {name: scores(len(CONDITIONS) + c)
                                for c, name in enumerate(RELATIVE_CONDITIONS)},
        **{key: float(mean_loss[c] - mean_loss[base]) for key, (c, base) in COMPARISONS.items()},
        "per_participant": {"condition_order": names, "log_loss": loss, "accuracy": correct,
                            "map_ideal_point": centers, "tau_beta": settings["proposal"],
                            "relative_tau_beta": settings["relative"]},
    }
    if true_probability is not None:
        mean_expected = mean(expected)
        for key, (c, base) in COMPARISONS.items():
            result[f"expected_{key}"] = float(mean_expected[c] - mean_expected[base])
    return result


_shared = {}


def _start(ds, tuner):
    _shared["ds"], _shared["tuner"] = ds, tuner


def _one(frequencies):
    result = evaluate(_shared["ds"], _shared["tuner"], frequencies)
    return tuple(result[key] for key in COMPARISONS)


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
    result = {"resamples": resamples, "seed": seed, "degenerate_resamples_redrawn": redrawn}
    for key, draws in zip(COMPARISONS, np.array(deltas).T):
        result[f"{key}_interval"] = np.quantile(draws, [0.025, 0.975]).tolist()
        if keep_draws:
            result[f"{key}_draws"] = draws
    return result
