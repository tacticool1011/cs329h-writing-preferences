"""Run the primary analysis and the diagnostics on a folder of study tables.

Fix tau and beta candidates, quadrature order, bootstrap count and seed before
pointing this at real responses. The report records every setting used.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

from .data import load
from .diagnostics import repeat_agreement, representation
from .evaluation import CONDITIONS, RELATIVE_CONDITIONS, bootstrap, evaluate
from .priors import Tuner
from .progress import bar, format_seconds, log, setup_logging


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def run(folder, taus=(0.5, 1.0, 2.0), betas=(1.0,), order=11, check_order=21,
        resamples=1000, seed=329, penalty=1.0, jobs=1, strict=True):
    started = time.monotonic()
    log.info(f"loading {folder}")
    ds = load(folder, strict)
    log.info(f"{len(ds.participants)} participants, {int(ds.learn.sum())} learning and "
             f"{int(ds.test.sum())} test pairs")
    log.info(f"primary evaluation (quadrature order {order})")
    tuner = Tuner(ds, taus, betas, order, seed)
    primary = evaluate(ds, tuner)
    log.info(f"quadrature check at order {check_order}")
    finer = evaluate(ds, Tuner(ds, taus, betas, check_order, seed))
    shift = max(abs(primary["conditions"][name]["log_loss"] - finer["conditions"][name]["log_loss"])
                for name in CONDITIONS)
    log.info(f"largest log loss change at the finer order: {shift:.2g}")
    log.info(f"participant bootstrap, {resamples} resamples on {jobs} worker(s)")
    with bar(resamples, "bootstrap") as progress:
        intervals = bootstrap(ds, tuner, resamples, seed, jobs, progress=progress.update)
    log.info("diagnostics")
    diagnostics = {
        "note": ("Fitted on first answers to all pairs, so these see test labels. "
                 "Report separately from the primary comparison."),
        "representation": representation(ds, penalty),
        "repeat_agreement": repeat_agreement(ds, seed=seed),
    }
    log.info(f"finished in {format_seconds(time.monotonic() - started)}")
    return _plain({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {"taus": taus, "betas": betas, "quadrature_order": order,
                     "bootstrap_resamples": resamples, "seed": seed,
                     "diagnostic_penalty": penalty,
                     "validation_pairs": [ds.pair_ids[k] for k in np.flatnonzero(tuner.validate)]},
        "data": {**ds.info, "participant_ids": ds.participants},
        "primary": {**primary, **intervals,
                    "note": ("Negative delta means the writing prior predicts better. Keys "
                             "starting with relative_ are the prespecified sensitivity "
                             "analysis: the population center shifted by how the person's "
                             "writing differs from the other participants' writing.")},
        "quadrature_check": {"finer_order": check_order,
                             "largest_change_in_condition_log_loss": shift},
        "diagnostics": diagnostics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--betas", type=float, nargs="+", default=[1.0])
    parser.add_argument("--order", type=int, default=11)
    parser.add_argument("--check-order", type=int, default=21)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--allow-design-deviations", action="store_true",
                        help="analyze tables that differ from the study design and list the differences")
    args = parser.parse_args()
    setup_logging()
    try:  # check the tables first, so a problem in them is one line and not a traceback
        load(args.data, strict=not args.allow_design_deviations)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Cannot analyze {args.data}: {error}")
    report = run(args.data, tuple(args.taus), tuple(args.betas), args.order, args.check_order,
                 args.bootstrap, args.seed, args.penalty, args.jobs,
                 strict=not args.allow_design_deviations)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    primary = report["primary"]
    if report["data"]["synthetic"]:
        print("SYNTHETIC DATA: these numbers say nothing about participants.")
    for deviation in report["data"]["design_deviations"]:
        print(f"Design deviation: {deviation}")
    for name in CONDITIONS:
        scores = primary["conditions"][name]
        print(f"{name:32s} log loss {scores['log_loss']:.4f}  accuracy {scores['accuracy']:.3f}")
    for name in RELATIVE_CONDITIONS:
        scores = primary["relative_conditions"][name]
        print(f"{name:32s} log loss {scores['log_loss']:.4f}  accuracy {scores['accuracy']:.3f}")
    for label, key in (("Primary delta after feedback", "delta_after_feedback"),
                       ("Relative prior delta after feedback", "relative_delta_after_feedback")):
        low, high = primary[f"{key}_interval"]
        print(f"{label:36s} {primary[key]:+.4f}  95% interval [{low:+.4f}, {high:+.4f}]")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
