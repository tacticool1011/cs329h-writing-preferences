"""Synthetic study calibration. This module never reads participant files."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .core import accuracy, choice_probability, design, log_loss, posterior


@dataclass(frozen=True)
class Settings:
    participants: int = 20
    learn: int = 12
    test: int = 20
    tau: float = 1.0
    beta: float = 1.0
    true_beta: float = 1.0
    writing_signal: float = 0.8
    writing_noise: float = 0.25
    order: int = 15

    def __post_init__(self):
        if self.participants < 3 or self.learn < 1 or self.test < 1:
            raise ValueError("Need at least 3 participants and positive choice counts")
        if min(self.tau, self.beta, self.true_beta) <= 0:
            raise ValueError("tau and beta values must be positive")
        if not 0 <= self.writing_signal <= 1 or self.writing_noise < 0:
            raise ValueError("Writing signal must be in [0,1] and noise nonnegative")


@dataclass
class Study:
    a: np.ndarray
    b: np.ndarray
    theta: np.ndarray
    writing: np.ndarray
    labels: np.ndarray
    true_probability: np.ndarray


def generate(settings, rng):
    """Features are already standardized; this is not a real data loader."""
    count = settings.learn + settings.test
    population = np.array([0.4, -0.2, 0.3])
    theta = population + rng.normal(size=(settings.participants, 3))
    a, b = rng.normal(size=(2, count, 3))
    writing = population + settings.writing_signal * (theta - population)
    writing += settings.writing_noise * rng.normal(size=theta.shape)
    p = np.array([choice_probability(a, b, t, settings.true_beta) for t in theta])
    return Study(a, b, theta, writing, rng.binomial(1, p), p)


def population_center(study, settings, frequencies, exclude):
    """Fit other people's learning labels, excluding every copy of exclude."""
    weights = np.asarray(frequencies, dtype=float).copy()
    weights[exclude] = 0
    if weights.sum() == 0:
        raise ValueError("No other participants remain")
    d, offset = design(study.a[:settings.learn], study.b[:settings.learn])
    weighted_labels = np.einsum("i,ij->j", weights, study.labels[:, :settings.learn])
    total = weights.sum()

    def objective(center):
        logits = settings.beta * (np.einsum("ij,j->i", d, center) + offset)
        loss = np.sum(total * np.logaddexp(0, logits) - weighted_labels * logits)
        loss += np.dot(center, center) / 2
        grad = settings.beta * np.einsum("ij,i->j", d, total * expit(logits) - weighted_labels) + center
        return loss, grad

    result = minimize(objective, np.zeros(3), jac=True, method="BFGS")
    if not result.success and np.linalg.norm(result.jac) > 1e-4:
        raise RuntimeError(f"Population fit failed: {result.message}")
    return result.x


CONDITIONS = ("population", "samples_only", "comparisons_only", "samples_and_comparisons")


def evaluate(study, settings, frequencies=None, include_before=True):
    """Refit population centers; own learning labels are used once per user.

    Hyperparameters are fixed in this design simulation. Nested real data
    hyperparameter selection belongs to the later prior fitting module.
    """
    n = settings.participants
    if frequencies is None:
        frequencies = np.ones(n, dtype=int)
    conditions = CONDITIONS if include_before else CONDITIONS[2:]
    losses = np.full((n, len(conditions)), np.nan)
    expected = losses.copy()
    accuracies = losses.copy()
    learning = slice(0, settings.learn)
    testing = slice(settings.learn, None)
    empty = np.empty((0, 3))
    for i in np.flatnonzero(frequencies):
        center = population_center(study, settings, frequencies, i)
        for j, condition in enumerate(conditions):
            use_samples = condition in ("samples_only", "samples_and_comparisons")
            use_choices = condition in CONDITIONS[2:]
            prior_center = study.writing[i] if use_samples else center
            distribution = posterior(
                study.a[learning] if use_choices else empty,
                study.b[learning] if use_choices else empty,
                study.labels[i, learning] if use_choices else np.empty(0),
                prior_center, settings.tau, settings.beta, settings.order,
            )
            p = distribution.predict(study.a[testing], study.b[testing])
            losses[i, j] = log_loss(p, study.labels[i, testing])
            expected[i, j] = log_loss(p, study.true_probability[i, testing])
            accuracies[i, j] = accuracy(p, study.labels[i, testing])
    active = frequencies > 0
    average = lambda values: np.average(values[active], axis=0, weights=frequencies[active])
    mean_loss, mean_expected = average(losses), average(expected)
    return {
        "conditions": {key: {"log_loss": float(mean_loss[j]),
                             "accuracy": float(average(accuracies)[j])}
                       for j, key in enumerate(conditions)},
        "delta": float(mean_loss[-1] - mean_loss[-2]),
        "expected_delta": float(mean_expected[-1] - mean_expected[-2]),
    }


def bootstrap_interval(study, settings, rng, resamples):
    if resamples < 2:
        raise ValueError("Need at least two bootstrap resamples")
    deltas = []
    skipped = 0
    while len(deltas) < resamples:
        frequencies = rng.multinomial(settings.participants,
                                     np.full(settings.participants, 1 / settings.participants))
        if np.count_nonzero(frequencies) < 2:
            skipped += 1
            continue
        deltas.append(evaluate(study, settings, frequencies, include_before=False)["delta"])
    return np.quantile(deltas, [0.025, 0.975]).tolist(), skipped


def calibration(settings, seed=329, trials=20, reference_trials=100, resamples=100):
    """Estimate coverage against an independent Monte Carlo reference effect.

    Coverage is approximate because the population effect is itself estimated.
    Reference expected losses integrate out test label noise, not user sampling.
    """
    if min(trials, reference_trials) < 2:
        raise ValueError("Need at least two trials and two reference studies")
    reference_seed, experiment_seed = np.random.SeedSequence(seed).spawn(2)
    reference_rng = np.random.default_rng(reference_seed)
    reference = [evaluate(generate(settings, reference_rng), settings,
                          include_before=False)["expected_delta"]
                 for _ in range(reference_trials)]
    effect = float(np.mean(reference))
    effect_se = float(np.std(reference, ddof=1) / np.sqrt(reference_trials))
    records = []
    for index, trial_seed in enumerate(experiment_seed.spawn(trials)):
        data_seed, boot_seed = trial_seed.spawn(2)
        study = generate(settings, np.random.default_rng(data_seed))
        point = evaluate(study, settings)
        interval, skipped = bootstrap_interval(study, settings,
                                               np.random.default_rng(boot_seed), resamples)
        records.append({"trial": index, **point, "interval": interval,
                        "degenerate_resamples_redrawn": skipped})
        print(f"  trial {index + 1}/{trials}", flush=True)
    detected = np.array([r["interval"][1] < 0 for r in records])
    coverage = np.array([r["interval"][0] <= effect <= r["interval"][1] for r in records])
    rate = float(detected.mean())
    return {
        "settings": asdict(settings), "seed": seed, "trials": trials,
        "reference_trials": reference_trials, "bootstrap_resamples": resamples,
        "reference_effect": effect, "reference_effect_mc_se": effect_se,
        "benefit_detection_rate": rate,
        "detection_rate_mc_se": float(np.sqrt(rate * (1 - rate) / trials)),
        "false_positive_rate": rate if effect - 2 * effect_se >= 0 else None,
        "false_positive_note": "Only labeled when reference effect is clearly nonnegative.",
        "approximate_interval_coverage": float(coverage.mean()),
        "records": records,
    }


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--reference-trials", type=int, default=100)
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--participants", type=int, default=20)
    parser.add_argument("--order", type=int, default=15)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--true-beta", type=float, default=1.0)
    parser.add_argument("--writing-signal", type=float, default=0.8)
    parser.add_argument("--writing-noise", type=float, default=0.25)
    args = parser.parse_args()
    settings = Settings(participants=args.participants, order=args.order,
                        tau=args.tau, beta=args.beta, true_beta=args.true_beta,
                        writing_signal=args.writing_signal, writing_noise=args.writing_noise)
    report = {"status": "design_calibration_not_frozen",
              "notes": ["Fixed hyperparameters; no real data tuning implemented.",
                        "Bootstrap uncertainty is conditional on the prepared stimulus set.",
                        "Increase trials, reference studies, quadrature order and resamples before decisions."]}
    for name, config in (("requested", settings),
                         ("uninformative_writing", replace(settings, writing_signal=0))):
        print(name, flush=True)
        report[name] = calibration(config, args.seed, args.trials,
                                   args.reference_trials, args.bootstrap)
    report["context_diagnostic"] = context_diagnostic(args.seed + 1, beta=args.true_beta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
