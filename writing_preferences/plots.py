"""Figures and tables for the paper, built from the saved reports.

    python -m writing_preferences.plots

Reads the saved reports in results/ and writes the figures (PDF) and tables
(LaTeX tabular) of the paper into plots/, plus plots/summary.txt with the
numbers quoted in the text. Nothing is refitted here, so it runs in a few
seconds. The tables on the direct link tests and the simulated participants
come from exploratory/tables.py.

The language model predictor's report (results/llm_writing_predictor.json)
needs model calls to rebuild. When it is absent its figure and table are
skipped with a note and everything else is still written.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
FEATURE_NAMES = ["Length (log words)", "Formality", "Warmth"]
SCENARIO_CONTEXT = {"L1": "Student", "L2": "Workplace", "L3": "Workplace", "L4": "Personal",
                    "T1": "Student", "T2": "Student", "T3": "Workplace", "T4": "Workplace",
                    "T5": "Personal"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def spread(count, width=0.28):
    """Fixed vertical offsets so overlapping dots stay visible."""
    return np.random.default_rng(0).uniform(-width, width, count)


def delta_figure(primary, path):
    """Per-participant log loss differences, before and after feedback."""
    losses = np.array(primary["per_participant"]["log_loss"])
    rows = [("Before feedback\n(samples only $-$ population)", losses[:, 1] - losses[:, 0],
             primary["delta_before_feedback"], primary["delta_before_feedback_interval"]),
            ("After 12 choices\n(samples and comparisons\n$-$ comparisons only)",
             losses[:, 3] - losses[:, 2],
             primary["delta_after_feedback"], primary["delta_after_feedback_interval"])]
    fig, ax = plt.subplots(figsize=(5.5, 2.1))
    for level, (label, values, mean, interval) in enumerate(rows):
        y = 1 - level
        ax.scatter(values, y + spread(len(values)), s=16, color=BLUE, alpha=0.75,
                   edgecolor="white", linewidth=0.5, zorder=2)
        ax.plot(interval, [y - 0.42, y - 0.42], color=INK, linewidth=1.6, zorder=3)
        ax.scatter([mean], [y - 0.42], s=26, color=INK, marker="D", zorder=4)
        ax.annotate(f"mean {mean:+.3f}", (interval[1], y - 0.42), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks([1, 0], [row[0] for row in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(-0.75, 1.5)
    ax.set_xlabel(r"$\Delta$ log loss per participant (negative favors the writing prior)")
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(path)
    plt.close(fig)


def writing_figure(primary, path):
    """Writing centers against ideal points estimated from 12 choices."""
    points = np.array(primary["per_participant"]["map_ideal_point"])
    writing, chosen = points[:, 1, :], points[:, 2, :]
    low, high = -3.4, 3.4
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.05), sharey=True)
    correlations = []
    for f, ax in enumerate(axes):
        r = float(np.corrcoef(writing[:, f], chosen[:, f])[0, 1])
        correlations.append(r)
        ax.plot([low, high], [low, high], color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        ax.axhline(0, color=GRID, linewidth=0.5, zorder=0)
        ax.axvline(0, color=GRID, linewidth=0.5, zorder=0)
        ax.scatter(writing[:, f], chosen[:, f], s=16, color=BLUE, alpha=0.8,
                   edgecolor="white", linewidth=0.5, zorder=2)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-3, 0, 3])
        ax.set_title(FEATURE_NAMES[f])
        ax.text(0.04, 0.96, f"$r$ = {r:+.2f}", transform=ax.transAxes, va="top", fontsize=8)
    axes[0].set_ylabel("Ideal point from\n12 choices (MAP)")
    axes[1].set_xlabel("Mean of the participant's three emails (draft standard deviations)")
    fig.subplots_adjust(wspace=0.12)
    fig.savefig(path)
    plt.close(fig)
    return correlations, writing, chosen


def llm_figure(llm, path):
    """Paired accuracy of the language model without and with each person's emails."""
    block = llm["test_20_pairs"]
    without = np.array(block["accuracy_no_emails"]["per_participant"]) * 100
    with_emails = np.array(block["accuracy_with_emails"]["per_participant"]) * 100
    fig, ax = plt.subplots(figsize=(2.7, 2.3))
    for a, b in zip(without, with_emails):
        ax.plot([0, 1], [a, b], color=BLUE, alpha=0.3, linewidth=0.8, zorder=1)
    ax.plot([0, 1], [without.mean(), with_emails.mean()], color=INK, linewidth=2,
            marker="D", markersize=5, zorder=3)
    ax.annotate(f"{without.mean():.1f}%", (0, without.mean()), xytext=(-7, 0),
                textcoords="offset points", ha="right", va="center", fontsize=8)
    ax.annotate(f"{with_emails.mean():.1f}%", (1, with_emails.mean()), xytext=(7, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8)
    ax.axhline(50, color=MUTED, linewidth=0.8, linestyle="--", zorder=0)
    ax.text(-0.42, 50.8, "chance", ha="left", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks([0, 1], ["No emails", "With the\nperson's emails"])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(35, 90)
    ax.set_ylabel("Accuracy on 20 test pairs (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(path)
    plt.close(fig)


def tabular(columns, header, rows):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for row in rows:
        lines.append(row if isinstance(row, str) else " & ".join(row) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def interval(pair, digits=3):
    return f"[{pair[0]:+.{digits}f}, {pair[1]:+.{digits}f}]".replace("-", "$-$").replace("+", "$+$")


def signed(value, digits=3):
    return f"{value:+.{digits}f}".replace("-", "$-$").replace("+", "$+$")


def conditions_table(primary):
    names = [("population", "Population", "Other participants", "0"),
             ("samples_only", "Samples only", "Own three emails", "0"),
             ("comparisons_only", "Comparisons only", "Other participants", "12"),
             ("samples_and_comparisons", "Samples and comparisons", "Own three emails", "12")]
    rows = [[label, center, choices, f"{primary['conditions'][key]['log_loss']:.3f}",
             f"{100 * primary['conditions'][key]['accuracy']:.1f}"]
            for key, label, center, choices in names]
    return tabular("lllcc", ["Condition", "Prior center", "Own choices", "Log loss", "Accuracy (\\%)"],
                   rows)


def deltas_table(primary):
    rows = []
    for label, prefix in (("Writing prior (primary analysis)", ""),
                          ("Relative writing prior (sensitivity)", "relative_")):
        for moment, key in (("After 12 choices", "delta_after_feedback"),
                            ("Before feedback", "delta_before_feedback")):
            rows.append([label, moment, signed(primary[prefix + key]),
                         interval(primary[prefix + key + "_interval"])])
            label = ""
        rows.append(r"\addlinespace")
    return tabular("llcc", ["Prior", "Comparison", r"$\Delta$ log loss", "95\\% interval"], rows[:-1])


def oracle_table(diagnostics):
    rep, repeat = diagnostics["representation"], diagnostics["repeat_agreement"]

    def cell(block, key, percent=False):
        mean, error = block[key]["mean"], block[key]["standard_error_across_participants"]
        return f"{100 * mean:.1f} ({100 * error:.1f})" if percent else f"{mean:.3f} ({error:.3f})"

    rows = []
    for key, label in (("ideal_point", r"Ideal point, free $\beta$ (4 coefficients)"),
                       ("flexible", "Flexible quadratic (6 coefficients)")):
        rows.append([label, cell(rep[key], "in_sample_log_loss"),
                     cell(rep[key], "in_sample_accuracy", True),
                     cell(rep[key], "excluded_pair_log_loss"),
                     cell(rep[key], "excluded_pair_accuracy", True)])
    rows.append(r"\midrule")
    rows.append(["Chance", f"{rep['chance_log_loss']:.3f}", "50.0", f"{rep['chance_log_loss']:.3f}", "50.0"])
    low, high = repeat["agreement_interval"]
    rows.append([r"Repeat agreement (80 answers)", "", "", "",
                 f"{100 * repeat['agreement']:.1f} [{100 * low:.0f}, {100 * high:.0f}]"])
    header = ["Model fitted to each person's 32 answers", "Log loss", "Acc. (\\%)", "Log loss", "Acc. (\\%)"]
    table = tabular("lcccc", header, rows)
    top = (r" & \multicolumn{2}{c}{In sample} & \multicolumn{2}{c}{Left-out pair} \\"
           "\n" r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}")
    return table.replace(r"\toprule", r"\toprule" + "\n" + top, 1)


def llm_table(llm, primary, accuracy_interval):
    rows = []
    for key, label in (("test_20_pairs", "Language model, 20 test pairs"),
                       ("all_32_pairs", "Language model, all 32 pairs")):
        block, diff = llm[key], llm[key]["difference"]
        low, high = diff["interval"]
        rows.append([label, f"{100 * block['accuracy_no_emails']['mean']:.1f}",
                     f"{100 * block['accuracy_with_emails']['mean']:.1f}",
                     signed(100 * diff["mean"], 1),
                     f"[{signed(100 * low, 1)}, {signed(100 * high, 1)}]",
                     f"{diff['participants_worse_with_emails']} / {diff['participants_better_with_emails']}"])
    rows.append(r"\midrule")
    conditions = primary["conditions"]
    order = primary["per_participant"]["condition_order"]
    accuracy = np.array(primary["per_participant"]["accuracy"])
    change = accuracy[:, order.index("samples_only")] - accuracy[:, order.index("population")]
    rows.append(["Three features, 20 test pairs", f"{100 * conditions['population']['accuracy']:.1f}",
                 f"{100 * conditions['samples_only']['accuracy']:.1f}",
                 signed(100 * (conditions["samples_only"]["accuracy"] - conditions["population"]["accuracy"]), 1),
                 "[{}, {}]".format(*(signed(100 * v, 1) for v in accuracy_interval["interval"])),
                 f"{int((change < 0).sum())} / {int((change > 0).sum())}"])
    header = ["Predictor and pairs scored", "No samples", "Samples", "Diff.", "95\\% interval",
              "Worse / better"]
    return tabular("lccccc", header, rows)


def scenario_table(diagnostics):
    rows = []
    for scenario, block in diagnostics["representation"]["ideal_point_by_scenario_exploratory"].items():
        cells = [scenario, SCENARIO_CONTEXT[scenario], str(block["pairs"]),
                 f"{block['excluded_pair_log_loss']['mean']:.3f}"]
        for feature in ("log_words", "formality", "warmth"):
            value = block["signed_residual"][feature]
            cells.append(f"{signed(value['mean'], 2)} ({value['standard_error_across_participants']:.2f})")
        rows.append(cells)
    header = ["Scenario", "Context", "Pairs", "Log loss", "Length", "Formality", "Warmth"]
    return tabular("llccccc", header, rows)


def robustness_table(human, model):
    """The planned tests and model fit under human and language model ratings."""
    def test(report, key):
        primary = report["primary"]
        return f"{signed(primary[key])} {interval(primary[key + '_interval'])}"

    def percent(value):
        return f"{100 * value:.1f}"

    def agreement(report, feature):
        return f"{report['data']['rater_agreement'][feature]['pearson']:.2f}"

    def oracle(report):
        return percent(report["diagnostics"]["representation"]["ideal_point"]["excluded_pair_accuracy"]["mean"])

    rows = [[r"$\Delta$ after 12 choices (primary)"] + [test(r, "delta_after_feedback") for r in (human, model)],
            [r"$\Delta$ before feedback (secondary)"] + [test(r, "delta_before_feedback") for r in (human, model)],
            r"\midrule"]
    for key, label in (("population", "Population"), ("samples_only", "Samples only"),
                       ("comparisons_only", "Comparisons only"),
                       ("samples_and_comparisons", "Samples and comparisons")):
        rows.append([f"{label}: accuracy (\\%)"]
                    + [percent(r["primary"]["conditions"][key]["accuracy"]) for r in (human, model)])
    rows.append(["Oracle, left-out pair: accuracy (\\%)", oracle(human), oracle(model)])
    rows.append(r"\midrule")
    rows.append(["Rater agreement, formality / warmth ($r$)"]
                + [f"{agreement(r, 'formality')} / {agreement(r, 'warmth')}" for r in (human, model)])
    return tabular("lcc", ["", "Human ratings", "Model ratings"], rows)


def read_report(path, command, optional=False):
    """Load a saved report, or say which command makes it."""
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    message = f"{path} is missing. Create it with: {command}"
    if not optional:
        sys.exit(message)
    print(f"Skipping what depends on it: {message}", file=sys.stderr)
    return None


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, default=here / "results" / "report_order21.json")
    parser.add_argument("--llm", type=Path, default=here / "results" / "llm_writing_predictor.json")
    parser.add_argument("--llm-rater", type=Path, default=here / "results" / "report_llm_rater.json")
    parser.add_argument("--rater-agreement", type=Path,
                        default=here / "results" / "llm_rater_agreement.json")
    parser.add_argument("--checks", type=Path, default=here / "results" / "writing_checks.json")
    parser.add_argument("--output", type=Path, default=here / "plots")
    args = parser.parse_args(argv)

    analyze = "python -m writing_preferences.analyze --order 21 --check-order 31 --jobs 8 --data "
    report = read_report(args.report, f"{analyze}study_data --output {args.report}")
    rated = read_report(args.llm_rater, f"{analyze}study_data_llm_rater --output {args.llm_rater}")
    rater = read_report(args.rater_agreement, "python -m writing_preferences.llm_rater --from-tables")
    checks = read_report(args.checks, "python -m writing_preferences.writing_checks")
    llm = read_report(args.llm, "python -m writing_preferences.llm_predictor (makes model calls)",
                      optional=True)
    primary, diagnostics = report["primary"], report["diagnostics"]
    args.output.mkdir(parents=True, exist_ok=True)
    style()

    delta_figure(primary, args.output / "delta_per_participant.pdf")
    correlations, writing, chosen = writing_figure(primary, args.output / "writing_vs_ideal_point.pdf")
    tables = {"table_conditions.tex": conditions_table(primary),
              "table_deltas.tex": deltas_table(primary),
              "table_oracle.tex": oracle_table(diagnostics),
              "table_scenarios.tex": scenario_table(diagnostics),
              "table_robustness.tex": robustness_table(report, rated)}
    figures = 2
    if llm:
        llm_figure(llm, args.output / "llm_accuracy.pdf")
        interval_path = args.report.parent / "accuracy_interval.json"
        tables["table_llm.tex"] = llm_table(llm, primary, read_report(
            interval_path, "python -m writing_preferences.accuracy_interval"))
        figures += 1
    for name, text in tables.items():
        (args.output / name).write_text(text, encoding="utf-8")

    losses = np.array(primary["per_participant"]["log_loss"])
    after, before = losses[:, 3] - losses[:, 2], losses[:, 1] - losses[:, 0]
    summary = [
        f"participants better with the writing prior after feedback: {int((after < 0).sum())} of {len(after)}",
        f"participants better with the writing prior before feedback: {int((before < 0).sum())} of {len(before)}",
        "writing center mean (length, formality, warmth): " + ", ".join(f"{v:+.2f}" for v in writing.mean(axis=0)),
        "ideal point from 12 choices, mean: " + ", ".join(f"{v:+.2f}" for v in chosen.mean(axis=0)),
        "correlation of writing center with that ideal point: " + ", ".join(f"{v:+.2f}" for v in correlations),
        f"selected tau per participant: {sorted(set(row[0] for row in primary['per_participant']['tau_beta']))}",
        f"quadrature check, largest change at the finer order: "
        f"{report['quadrature_check']['largest_change_in_condition_log_loss']:.1e}",
    ]
    if llm:
        summary.append(f"language model, form version agreement: {llm['form_version_agreement']}")
    summary += [
        "language model ratings against the human mean, correlation (formality, warmth): "
        + ", ".join(f"{rater[f]['model_mean_vs_human_mean_pearson']:.2f}" for f in ("formality", "warmth")),
        f"language model ratings, quadrature check: "
        f"{rated['quadrature_check']['largest_change_in_condition_log_loss']:.1e}",
        f"language model ratings, relative prior after / before: "
        f"{rated['primary']['relative_delta_after_feedback']:+.3f} "
        f"{rated['primary']['relative_delta_after_feedback_interval']} / "
        f"{rated['primary']['relative_delta_before_feedback']:+.3f} "
        f"{rated['primary']['relative_delta_before_feedback_interval']}",
    ]
    for name in ("study_data", "study_data_llm_rater"):
        block = checks[name]
        summary.append(f"{name}: reliability of the three-email mean: "
                       + ", ".join(f"{k} {v['three_email_mean']:.2f}" for k, v in block["reliability"].items()))
        summary.append(f"{name}: writing-only accuracy on 32 pairs: "
                       + ", ".join(f"{k} {100 * v:.1f}" for k, v in block["context_match"]["accuracy"].items()))
        summary.append(f"{name}: " + "; ".join(
            f"{k} {100 * v['mean']:+.1f} [{100 * v['interval'][0]:+.1f}, {100 * v['interval'][1]:+.1f}]"
            for k, v in block["context_match"]["differences"].items()))
    (args.output / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"wrote {len(tables)} tables and {figures} figures to {args.output}")


if __name__ == "__main__":
    main()
