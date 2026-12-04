"""Build the two tables on the direct link tests and the simulated participants.

Reads the saved reports in results/ and writes plots/table_simulated.tex and
plots/table_tests.tex. It also prints the other numbers quoted in the text, so
every figure in that section can be traced to a result file.

    python exploratory/tables.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS, PLOTS = ROOT / "results", ROOT / "plots"

GROUPS = (   # label, link tests, main report, section heading
    ("Human ratings", "exploratory_rescue.json", "report_order21.json", "Participants"),
    ("Model ratings", "exploratory_llm_rater.json", "report_llm_rater.json", "Participants"),
    ("No persona", "exploratory_sim_no_persona.json", "report_sim_no_persona.json", "Simulated participants"),
    ("Persona", "exploratory_sim_persona.json", "report_sim_persona.json", "Simulated participants"),
    ("Persona and style", "exploratory_sim_persona_style.json", "report_sim_persona_style.json",
     "Simulated participants"),
)
TESTS = (
    ("1_match3", "Writing center against lean"),
    ("2_cross3", "Any feature against any lean"),
    ("3_style", "Fifteen style features from the text"),
    ("4_embedding", "Sentence embeddings"),
    ("5_context", "Context-matched emails"),
    ("6_map_before", "Learned map, before feedback"),
    ("7_map_after", "Learned map, after 12 choices"),
)


def load(name):
    return json.loads((RESULTS / name).read_text())


def signed(value, digits):
    text = f"{abs(value):.{digits}f}"
    if float(text) == 0:
        return text
    return ("$-$" if value < 0 else "$+$") + text


def with_interval(value, interval, digits):
    return f"{signed(value, digits)} [{signed(interval[0], digits)}, {signed(interval[1], digits)}]"


def p_value(value):
    return "$<$0.0001" if value < 0.0001 else f"{value:.2f}" if value >= 0.01 else f"{value:.4f}"


def main():
    rows, heading = [], None
    for label, tests_file, report_file, section in GROUPS:
        tests, report = load(tests_file), load(report_file)
        primary = report["primary"]
        if section != heading:
            if heading is not None:
                rows.append("\\addlinespace")
            rows.append(f"\\emph{{{section}}} \\\\")
            heading = section
        match = tests["all"]["1_match3"]
        rows.append(" & ".join([
            f"\\quad {label}", str(report["data"]["participants"]),
            with_interval(match["statistic"], match["interval"], 2),
            with_interval(primary["relative_delta_before_feedback"],
                          primary["relative_delta_before_feedback_interval"], 3),
            with_interval(primary["relative_delta_after_feedback"],
                          primary["relative_delta_after_feedback_interval"], 3)]) + " \\\\")
    (PLOTS / "table_simulated.tex").write_text("\n".join([
        "\\begin{tabular}{lcccc}", "\\toprule",
        " & $N$ & Correlation & $\\Delta$ before feedback & $\\Delta$ after 12 choices \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", ""]))

    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Participants, by ratings} & \\multicolumn{3}{c}{Simulated, by persona} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
             "Test & Human & Model & None & Persona & With style \\\\",
             "\\midrule"]
    reports = [load(tests_file) for _, tests_file, _, _ in GROUPS]
    for key, name in TESTS:
        lines.append(" & ".join([name] + [p_value(report["all"][key]["p"]) for report in reports]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (PLOTS / "table_tests.tex").write_text("\n".join(lines))

    print((PLOTS / "table_simulated.tex").read_text())
    print((PLOTS / "table_tests.tex").read_text())
    print("Numbers quoted in the text")
    for label, tests_file, report_file, _ in GROUPS:
        tests, report = load(tests_file), load(report_file)
        primary, checks = report["primary"], report["diagnostics"]
        accuracy = lambda group, name: 100 * primary[group][name]["accuracy"]
        features = {name: round(value["r"], 2) for name, value in tests["all"]["1_match3"]["features"].items()}
        style = tests["all"]["3_style"]["features"]
        top = max(style, key=lambda name: style[name]["r"])
        print(f"  {label}: per feature r {features}; smallest p "
              f"{min(test['p'] for test in tests['all'].values()):.4f}; largest Holm p "
              f"{max(tests['holm_adjusted_p'].values()):.4f}; top style feature {top} "
              f"r {style[top]['r']:+.2f} (p within test {style[top]['p_corrected_within_test']:.3f})")
        print(f"     relative arm accuracy: population {accuracy('relative_conditions', 'relative_arm_population'):.1f}, "
              f"samples only {accuracy('relative_conditions', 'relative_samples_only'):.1f}, comparisons only "
              f"{accuracy('relative_conditions', 'relative_arm_comparisons_only'):.1f}; writing prior after: "
              f"{primary['delta_after_feedback']:+.3f} {[round(v, 3) for v in primary['delta_after_feedback_interval']]}; "
              f"oracle left-out accuracy "
              f"{100 * checks['representation']['ideal_point']['excluded_pair_accuracy']['mean']:.1f}; repeat agreement "
              f"{100 * checks['repeat_agreement']['agreement']:.0f}; bootstrap resamples "
              f"{report['settings']['bootstrap_resamples']}, quadrature order {report['settings']['quadrature_order']}")


if __name__ == "__main__":
    main()
