"""Bootstrap interval for the accuracy difference before feedback (exploratory).

    python -m writing_preferences.accuracy_interval --jobs 8

The planned analysis reports intervals for differences in log loss. This
script repeats the same participant bootstrap (same seed and draws, with the
population centers refitted and tau reselected in every resample) and records
the difference in test accuracy between the samples only and population
conditions, so the three-feature row of the full text table can show an
interval in the same units as the language model rows. It writes
results/accuracy_interval.json.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .data import load
from .evaluation import evaluate
from .priors import Tuner

_shared = {}


def _start(ds, tuner):
    _shared["ds"], _shared["tuner"] = ds, tuner


def _one(frequencies):
    conditions = evaluate(_shared["ds"], _shared["tuner"], frequencies)["conditions"]
    return conditions["samples_only"]["accuracy"] - conditions["population"]["accuracy"]


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=here / "study_data")
    parser.add_argument("--output", type=Path, default=here / "results" / "accuracy_interval.json")
    parser.add_argument("--order", type=int, default=21)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)

    ds = load(args.data)
    tuner = Tuner(ds, (0.5, 1.0, 2.0), (1.0,), args.order, args.seed)
    conditions = evaluate(ds, tuner)["conditions"]
    estimate = conditions["samples_only"]["accuracy"] - conditions["population"]["accuracy"]
    n = len(ds.participants)
    rng = np.random.default_rng(args.seed)
    draws = []
    while len(draws) < args.bootstrap:  # the same draws as evaluation.bootstrap
        frequencies = rng.multinomial(n, np.full(n, 1 / n))
        if np.count_nonzero(frequencies) >= 3:
            draws.append(frequencies)
    tuner.warm()
    with ProcessPoolExecutor(args.jobs, initializer=_start, initargs=(ds, tuner)) as pool:
        differences = list(pool.map(_one, draws, chunksize=max(1, args.bootstrap // (args.jobs * 32))))
    report = {"note": "Exploratory. Samples only minus population, test accuracy.",
              "settings": {"quadrature_order": args.order, "bootstrap_resamples": args.bootstrap,
                           "seed": args.seed},
              "difference": float(estimate),
              "interval": np.quantile(differences, [0.025, 0.975]).tolist()}
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
