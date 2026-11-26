"""Synthetic study calibration. This module never reads participant files.

Simulated studies go through the same procedure as the real analysis: the
population center is fitted from other participants, tau (and beta, when
several candidates are given) is selected on the 8 and 4 split of learning
choices, and the participant bootstrap refits and retunes in every resample.
A grid over writing informativeness, choice noise and a shared gap between how
people write and what they prefer reports how often the analysis detects a
benefit, how often it reports one when none exists, and how often its interval
contains the reference effect. Every rate is given for the proposal's writing
prior and for the relative writing prior.

Every simulated study, including the reference studies, is an independent
task. All tasks of all settings go to one pool of worker processes, and each
worker runs one complete study, including its bootstrap, at a time.
"""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from itertools import product
import json
from multiprocessing import Manager
from pathlib import Path
from queue import Empty
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .core import choice_probability, design, log_loss
from .data import DESIGN, Dataset, load_drafts
from .evaluation import COMPARISONS, bootstrap, evaluate
from .priors import Tuner
from .progress import bar, format_seconds, log, setup_logging


@dataclass(frozen=True)
class Settings:
    participants: int = 20
    learn: int = 12
    test: int = 20
    taus: tuple = (0.5, 1.0, 2.0)
    betas: tuple = (1.0,)
    true_beta: float = 1.0
    writing_signal: float = 0.8
    writing_noise: float = 0.25
    writing_offset: float = 0.0
    order: int = 11

    def __post_init__(self):
        if self.participants < 3 or self.learn < 3 or self.test < 1:
            raise ValueError("Need at least 3 participants, 3 learning pairs and 1 test pair")
        if min(self.taus + self.betas + (self.true_beta,)) <= 0:
            raise ValueError("tau and beta values must be positive")
        if not 0 <= self.writing_signal <= 1 or self.writing_noise < 0:
            raise ValueError("Writing signal must be in [0,1] and noise nonnegative")


@dataclass
class Study:
    ds: Dataset
    theta: np.ndarray
    true_probability: np.ndarray


def generate(settings, rng, stimuli=None):
    """A standardized synthetic study in the analysis's Dataset form.

    stimuli, a data.Drafts, fixes the draft pairs to the prepared ones; without
    it every study draws new random pairs. Writing centers interpolate between
    the population center and each ideal point, plus noise. They stand for the
    average of a person's emails. writing_offset then shifts everyone's written
    length, in draft standard deviations, away from what they prefer. Negative
    means people write shorter emails in the survey than they like to send.
    """
    population = np.array([0.4, -0.2, 0.3])
    theta = population + rng.normal(size=(settings.participants, 3))
    if stimuli is None:
        count = settings.learn + settings.test
        a, b = rng.normal(size=(2, count, 3))
        learn = np.arange(count) < settings.learn
        pair_ids = tuple(f"pair_{k + 1:02d}" for k in range(count))
        scenario = np.where(learn, "learn", "test")
    else:
        a, b, learn = stimuli.a, stimuli.b, stimuli.learn
        pair_ids, scenario = stimuli.pair_ids, stimuli.scenario
    writing = population + settings.writing_signal * (theta - population)
    writing += settings.writing_noise * rng.normal(size=theta.shape)
    writing[:, 0] += settings.writing_offset
    p = np.array([choice_probability(a, b, t, settings.true_beta) for t in theta])
    labels = rng.binomial(1, p).astype(float)
    ds = Dataset(participants=tuple(f"S{i + 1:02d}" for i in range(settings.participants)),
                 pair_ids=pair_ids, scenario=scenario, learn=learn, a=a, b=b,
                 writing=writing, labels=labels, repeats=np.full_like(labels, np.nan),
                 info={"synthetic": True})
    return Study(ds, theta, p)


def tuner_for(study, settings, seed):
    return Tuner(study.ds, settings.taus, settings.betas, settings.order, seed)


# Tasks. Each runs one simulated study in a worker process and reports
# progress by putting the number of finished study evaluations on ticks.

def _reference_task(settings, stimuli, seed, ticks):
    """Expected deltas of one study, scored against the true choice probabilities."""
    data_seed, split_seed = seed.generate_state(2)
    study = generate(settings, np.random.default_rng(data_seed), stimuli)
    result = evaluate(study.ds, tuner_for(study, settings, int(split_seed)),
                      true_probability=study.true_probability)
    ticks.put(1)
    return tuple(result[f"expected_{key}"] for key in COMPARISONS)


def _trial_task(settings, stimuli, seed, resamples, ticks):
    """Analyze one study as the real data would be: point estimates and bootstrap intervals."""
    data_seed, boot_seed, split_seed = seed.generate_state(3)
    study = generate(settings, np.random.default_rng(data_seed), stimuli)
    tuner = tuner_for(study, settings, int(split_seed))
    point = evaluate(study.ds, tuner)
    ticks.put(1)
    boot = bootstrap(study.ds, tuner, resamples, int(boot_seed), jobs=1, keep_draws=True,
                     progress=lambda: ticks.put(1))
    return {
        **{key: point[key] for key in COMPARISONS},
        **{_interval_key(key): boot[f"{key}_interval"] for key in COMPARISONS},
        "endpoint_drift": _endpoint_drift(boot["delta_after_feedback_draws"]),
        "selected_tau_beta": [list(map(float, row)) for row in point["per_participant"]["tau_beta"]],
        "conditions": point["conditions"],
    }


def _summary_name(key):
    """delta_after_feedback -> after_feedback; relative_delta_... -> relative_..."""
    return key.replace("delta_", "")


def _interval_key(key):
    """delta_after_feedback -> after_interval; relative_delta_... -> relative_after_interval"""
    return key.replace("delta_", "").replace("feedback", "interval")


class _Direct:
    """Stands in for the worker queue when everything runs in this process."""

    def __init__(self, progress):
        self.progress = progress

    def put(self, count):
        if self.progress:
            self.progress(count)


def _endpoint_drift(draws):
    """How far the interval endpoints move between the first half and all resamples."""
    full = np.quantile(draws, [0.025, 0.975])
    half = np.quantile(draws[:len(draws) // 2], [0.025, 0.975])
    return float(np.max(np.abs(full - half)))


def evaluations_per_cell(trials, reference_trials, resamples):
    """Study evaluations one setting performs, for progress totals."""
    return reference_trials + trials * (resamples + 1)


def _summarize(settings, seed, trials, reference_trials, resamples, reference, records):
    """Rates for one setting.

    Coverage is approximate because the reference effect is itself estimated.
    With prepared stimuli both the intervals and the reference are conditional
    on the same pairs; with random stimuli the reference also averages over pairs.
    """
    summary = {"settings": asdict(settings), "seed": seed, "trials": trials,
               "reference_trials": reference_trials, "bootstrap_resamples": resamples,
               "reference": {}}
    for column, key in enumerate(COMPARISONS):
        name = _summary_name(key)
        values = np.array([row[column] for row in reference])
        effect = float(values.mean())
        summary["reference"][name] = {"effect": effect,
                                      "mc_se": float(values.std(ddof=1) / np.sqrt(len(values)))}
        intervals = np.array([r[_interval_key(key)] for r in records])
        rate = float(np.mean(intervals[:, 1] < 0))
        summary[name] = {
            "benefit_detection_rate": rate,
            "detection_rate_mc_se": float(np.sqrt(rate * (1 - rate) / trials)),
            # With no individual information in writing, every detected benefit is a false one.
            "false_positive_rate": rate if settings.writing_signal == 0 else None,
            # The interval lies entirely above zero: writing is reported to hurt.
            "harm_detection_rate": float(np.mean(intervals[:, 0] > 0)),
            "approximate_interval_coverage": float(np.mean(
                (intervals[:, 0] <= effect) & (effect <= intervals[:, 1]))),
            "mean_interval_width": float(np.mean(intervals[:, 1] - intervals[:, 0])),
        }
    taus = np.array([row[0] for r in records for row in r["selected_tau_beta"]])
    betas = np.array([row[1] for r in records for row in r["selected_tau_beta"]])
    summary["selected_tau_share"] = {str(t): float(np.mean(taus == t)) for t in settings.taus}
    summary["selected_beta_share"] = {str(b): float(np.mean(betas == b)) for b in settings.betas}
    summary["mean_endpoint_drift_half_vs_all_resamples"] = float(
        np.mean([r["endpoint_drift"] for r in records]))
    summary["records"] = records
    return summary


def run_cells(cells, seed=329, trials=20, reference_trials=50, resamples=200, jobs=1,
              progress=None, stimuli=None):
    """Run every setting's reference studies and trials, as independent tasks.

    cells is a list of (label, Settings). Every setting reuses the same seeds,
    so settings differ only in what they change. Returns one summary per cell.
    """
    if min(trials, reference_trials) < 2:
        raise ValueError("Need at least two trials and two reference studies")
    reference_seed, experiment_seed = np.random.SeedSequence(seed).spawn(2)
    reference_seeds = reference_seed.spawn(reference_trials)
    trial_seeds = experiment_seed.spawn(trials)
    tasks = []   # (cell, kind, index, function, arguments)
    for c, (_, settings) in enumerate(cells):
        tasks += [(c, "reference", k, _reference_task, (settings, stimuli, s))
                  for k, s in enumerate(reference_seeds)]
        tasks += [(c, "trial", k, _trial_task, (settings, stimuli, s, resamples))
                  for k, s in enumerate(trial_seeds)]
    results = [{"reference": [None] * reference_trials, "trial": [None] * trials} for _ in cells]
    remaining = [reference_trials + trials for _ in cells]
    started = [None] * len(cells)
    summaries = [None] * len(cells)

    def finished(c, kind, k, value):
        results[c][kind][k] = value
        label, settings = cells[c]
        if kind == "trial":
            low, high = value["after_interval"]
            taus = Counter(row[0] for row in value["selected_tau_beta"])
            log.info(f"[{label}] study {sum(r is not None for r in results[c]['trial'])}/{trials}: "
                     f"delta {value['delta_after_feedback']:+.4f}, "
                     f"interval [{low:+.4f}, {high:+.4f}]"
                     f"{' (benefit detected)' if high < 0 else ''}, "
                     f"most chosen tau {taus.most_common(1)[0][0]:g}")
        remaining[c] -= 1
        if remaining[c] == 0:
            summary = _summarize(settings, seed, trials, reference_trials, resamples,
                                 results[c]["reference"], results[c]["trial"])
            summaries[c] = summary
            log.info(f"[{label}] setting done after {format_seconds(time.monotonic() - started[c])}")
            for name, title in (("after_feedback", "proposal prior"),
                                ("relative_after_feedback", "relative prior")):
                after = summary[name]
                fpr = after["false_positive_rate"]
                log.info(f"[{label}]   {title}: "
                         f"reference delta {summary['reference'][name]['effect']:+.4f}, "
                         f"detection rate {after['benefit_detection_rate']:.2f}"
                         f"{f' (false positive rate {fpr:.2f})' if fpr is not None else ''}, "
                         f"coverage {after['approximate_interval_coverage']:.2f}")

    if jobs <= 1:
        ticks = _Direct(progress)
        for c, kind, k, function, arguments in tasks:
            if started[c] is None:
                started[c] = time.monotonic()
            finished(c, kind, k, function(*arguments, ticks))
        return summaries

    with Manager() as manager, ProcessPoolExecutor(jobs) as pool:
        ticks = manager.Queue()
        futures = {}
        for c, kind, k, function, arguments in tasks:
            futures[pool.submit(function, *arguments, ticks)] = (c, kind, k)
        now = time.monotonic()
        started = [now] * len(cells)
        pending = set(futures)

        def drain():
            count = 0
            try:
                while True:
                    count += ticks.get_nowait()
            except Empty:
                pass
            if count and progress:
                progress(count)

        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            drain()
            for future in done:
                finished(*futures[future], future.result())
        drain()
    return summaries


def calibration(settings, seed=329, trials=20, reference_trials=50, resamples=200, jobs=1,
                progress=None, stimuli=None):
    """Detection rate, false positive rate and approximate coverage for one setting."""
    return run_cells([("setting", settings)], seed, trials, reference_trials, resamples, jobs,
                     progress, stimuli)[0]


def grid(base, writing_signals, true_betas, beta_candidates, writing_offsets=(0.0,), **options):
    """Run calibration across writing informativeness, choice noise, beta handling
    and the shared gap between written and preferred length.

    beta_candidates maps a label (for example fixed_at_1 or tuned) to the
    fitted beta candidates, so the report can show whether tuning beta helps.
    """
    combinations = list(product(writing_signals, writing_offsets, true_betas,
                                beta_candidates.items()))
    cells = [(f"signal {signal}, length offset {offset:+g}, true beta {true_beta}, {label}",
              replace(base, writing_signal=signal, writing_offset=offset, true_beta=true_beta,
                      betas=tuple(betas)))
             for signal, offset, true_beta, (label, betas) in combinations]
    summaries = run_cells(cells, **options)
    return [{"writing_signal": signal, "writing_offset": offset, "true_beta": true_beta,
             "beta_handling": label, **summary}
            for (signal, offset, true_beta, (label, _)), summary in zip(combinations, summaries)]


def context_diagnostic(seed=330, count=2000, strength=1.5, beta=1.0):
    """Fit a global ideal point to one user's known contextual probabilities.

    Both fitting and scoring use the same finite stimulus distribution, giving
    an optimistic representation check with no sampled response noise.
    """
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, count, 3))
    context = rng.integers(0, 2, count)
    centers = np.array([[-strength, 0.3, 0.5], [strength, 0.3, 0.5]])
    p = expit(beta * (-0.5 * np.sum((a - centers[context])**2, axis=1)
                     + 0.5 * np.sum((b - centers[context])**2, axis=1)))
    d, offset = design(a, b)

    def objective(theta):
        logits = beta * (np.einsum("ij,j->i", d, theta) + offset)
        loss = np.mean(np.logaddexp(0, logits) - p * logits)
        grad = beta * np.einsum("ij,i->j", d, expit(logits) - p) / count
        return loss, grad

    result = minimize(objective, np.zeros(3), jac=True, method="BFGS")
    if not result.success and np.linalg.norm(result.jac) > 1e-5:
        raise RuntimeError(f"Context diagnostic failed: {result.message}")
    fitted = choice_probability(a, b, result.x, beta)
    truth_loss, global_loss = log_loss(p, p), log_loss(fitted, p)
    return {"seed": seed, "stimulus_pairs": count, "context_strength": strength,
            "true_beta": beta, "fitted_global_theta": result.x.tolist(),
            "true_reward_expected_log_loss": truth_loss,
            "global_model_expected_log_loss": global_loss,
            "representation_excess_log_loss": global_loss - truth_loss,
            "scope": "One synthetic user; beta fixed to truth; finite stimulus distribution."}


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--reference-trials", type=int, default=50)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--participants", type=int, default=20)
    parser.add_argument("--order", type=int, default=11)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--tuned-betas", type=float, nargs="*", default=[0.5, 1.0, 2.0],
                        help="beta candidates for the tuned arm; pass nothing to run only beta = 1")
    parser.add_argument("--writing-signals", type=float, nargs="+", default=[0.0, 0.4, 0.8])
    parser.add_argument("--writing-noise", type=float, default=0.25)
    parser.add_argument("--writing-offsets", type=float, nargs="+", default=[0.0, -1.0],
                        help="shared shift of written length away from preferred length, in "
                             "draft standard deviations; negative means people write shorter "
                             "emails than they prefer")
    parser.add_argument("--true-betas", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                        help="lower true beta means noisier choices")
    parser.add_argument("--drafts", type=Path,
                        help="drafts.csv with the prepared, rated pairs; without it every "
                             "simulated study draws random pairs")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    setup_logging()

    stimuli = None
    base = Settings(participants=args.participants, order=args.order, taus=tuple(args.taus),
                    writing_noise=args.writing_noise)
    if args.drafts:
        stimuli = load_drafts(args.drafts)
        base = replace(base, learn=int(stimuli.learn.sum()), test=int((~stimuli.learn).sum()))
        log.info(f"using {len(stimuli.pair_ids)} prepared pairs from {args.drafts} "
                 f"({base.learn} learning, {base.test} test)")
        if (base.learn, base.test) != (DESIGN["learning_pairs"], DESIGN["test_pairs"]):
            log.warning(f"the study design has {DESIGN['learning_pairs']} learning and "
                        f"{DESIGN['test_pairs']} test pairs")
    beta_candidates = {"fixed_at_1": (1.0,)}
    if args.tuned_betas:
        beta_candidates["tuned"] = tuple(args.tuned_betas)

    cells = (len(args.writing_signals) * len(args.writing_offsets) * len(args.true_betas)
             * len(beta_candidates))
    total = cells * evaluations_per_cell(args.trials, args.reference_trials, args.bootstrap)
    log.info(f"{cells} settings, {args.trials} studies each with {args.bootstrap} resamples, "
             f"{args.reference_trials} reference studies: {total} study evaluations "
             f"on {args.jobs} worker(s)")
    started = time.monotonic()
    with bar(total, "simulation") as progress:
        cell_results = grid(base, args.writing_signals, args.true_betas, beta_candidates,
                            writing_offsets=args.writing_offsets, seed=args.seed, trials=args.trials,
                            reference_trials=args.reference_trials, resamples=args.bootstrap,
                            jobs=args.jobs, progress=progress.update, stimuli=stimuli)
    report = {
        "status": "design_calibration",
        "stimuli": (f"prepared pairs from {args.drafts}" if stimuli is not None
                    else "random pairs drawn for every simulated study"),
        "notes": ["Uses the real analysis's tau and beta selection and participant bootstrap.",
                  "The false positive rate is the detection rate when writing carries no "
                  "individual information (writing signal 0).",
                  "after_feedback and before_feedback use the proposal's writing prior. "
                  "relative_after_feedback and relative_before_feedback use the relative "
                  "writing prior, which removes a gap shared by all participants.",
                  "With a nonzero writing offset the proposal's prior can truly hurt, so "
                  "check the reference effect's sign and the harm detection rate.",
                  "Increase trials, reference studies and resamples until the Monte Carlo "
                  "errors and endpoint drift are small relative to interval widths."],
        "grid": cell_results,
        "context_diagnostic": context_diagnostic(args.seed + 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_plain(report), indent=2) + "\n")
    log.info(f"finished in {format_seconds(time.monotonic() - started)}")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
