"""LLM writing-only predictor (exploratory).

Asks a language model to predict each participant's draft choices from the full
text of their three emails, with none of their choices. It is the full-text
counterpart of the "samples only" condition. A control run gives the model no
emails and asks what a typical participant picked, so the comparison of
interest is with emails versus without.

    python -m writing_preferences.llm_predictor --data study_data \
        --output results/llm_writing_predictor.json

Every model response is cached under --cache (default results/llm_cache). With
a complete cache the script only rescores and needs neither the SDK nor a
login. New calls go through the Claude Agent SDK (`pip install
claude-agent-sdk`, Python 3.10+), which uses the local Claude Code login.

Each call covers one participant and all 32 pairs, in the survey's question
order. It is made twice, once per form version (the two versions swap which
draft is shown as Draft 1), and the two probabilities are averaged. This was
added after the primary results were seen; report it as exploratory.
"""

import argparse
import asyncio
import csv
import json
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import re
import sys

import numpy as np

MODEL = "claude-opus-5-5"
EFFORT = "medium"
VERSIONS = ("form_a", "form_b")
CONTROL = "no_emails"
INSTRUCTION = ("Imagine you are the sender in each situation. Read both drafts, then pick "
               "the one you would send. There are no right or wrong answers.")
SYSTEM = ("You predict which of two email drafts a study participant chose to send. "
          "Give your predictions only through the structured output.")
SCHEMA = {
    "type": "object",
    "properties": {"predictions": {"type": "array", "items": {
        "type": "object",
        "properties": {"pair_id": {"type": "string"},
                       "choice": {"type": "integer", "enum": [1, 2]},
                       "probability_draft_1": {"type": "number"}},
        "required": ["pair_id", "choice", "probability_draft_1"],
        "additionalProperties": False}}},
    "required": ["predictions"],
    "additionalProperties": False,
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_draft_text(path):
    """Text of every draft, keyed by (pair_id, side), plus each pair's scenario."""
    texts, scenarios, scenario, key, lines = {}, {}, None, None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines() + ["#"]:
        situation = re.match(r"^## (\w+): ", line)
        draft = re.match(r"^### Pair (\d+) ([AB])\s*$", line)
        if line.startswith("#"):
            if key:
                texts[key] = "\n".join(lines).strip()
            key, lines = None, []
        if situation:
            scenario = situation[1]
        elif draft:
            key = (f"pair_{int(draft[1]):02d}", draft[2])
            scenarios[key[0]] = scenario
        elif key:
            lines.append(line)
    return texts, scenarios


def load_situations(path):
    """Scenario id to the text shown in the survey (writing prompt or situation)."""
    shown = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"[WLT]\d+", cells[0]):
            shown[cells[0]] = cells[2]
    return shown


def load_study(data, materials):
    texts, pair_scenario = load_draft_text(materials / "drafts.md")
    shown = load_situations(materials / "situations.md")
    order = [row for row in read_csv(materials / "survey_order.csv") if row["presentation"] == "1"]
    order.sort(key=lambda row: int(row["position"]))
    drafts = {row["pair_id"]: row["phase"] for row in read_csv(data / "drafts.csv")}
    emails, chosen = {}, {}
    for row in read_csv(data / "writing.csv"):
        emails.setdefault(row["participant"], []).append((row["scenario"], row["text"]))
    for row in read_csv(data / "choices.csv"):
        if row["presentation"] == "1":
            chosen.setdefault(row["participant"], {})[row["pair_id"]] = row["chosen"]
    return {"texts": texts, "pair_scenario": pair_scenario, "shown": shown, "order": order,
            "phase": drafts, "emails": emails, "chosen": chosen}


def first_side(row, version):
    """Which draft (A or B) is shown as Draft 1 in this form version."""
    return row["draft_1"] if version == "form_a" else row["draft_2"]


def build_prompt(study, participant, version):
    parts = []
    if participant == CONTROL:
        parts.append("University students took part in a study about email writing. Each "
                     "participant was shown pairs of email drafts with this instruction:")
    else:
        parts.append("A university student took part in a study about email writing. They first "
                     "wrote the three emails below, each for a fictional situation and without "
                     "AI help.")
        for number, (scenario, text) in enumerate(sorted(study["emails"][participant]), 1):
            parts.append(f"EMAIL {number}\nPrompt: {study['shown'][scenario]}\n\n{text.strip()}")
        parts.append("The same participant was then shown pairs of email drafts for other "
                     "situations, with this instruction:")
    parts.append(f'"{INSTRUCTION}"')
    if participant == CONTROL:
        parts.append("For each pair below, predict which draft a typical participant picked, and "
                     "give the probability from 0 to 1 that a participant picked Draft 1.")
    else:
        parts.append("For each pair below, predict which draft this participant picked, and give "
                     "the probability from 0 to 1 that they picked Draft 1. Their own emails are "
                     "the only information you have about them.")
    for row in study["order"]:
        pair = row["pair_id"]
        one = first_side(row, version)
        two = "B" if one == "A" else "A"
        parts.append(f"=== {pair} ===\nSituation: {study['shown'][study['pair_scenario'][pair]]}\n\n"
                     f"DRAFT 1\n{study['texts'][(pair, one)]}\n\nDRAFT 2\n{study['texts'][(pair, two)]}")
    parts.append("Return one prediction for every pair, using the pair ids exactly as written.")
    return "\n\n".join(parts)


def parse_predictions(output, study):
    """Validated {pair_id: probability of Draft 1}; raises ValueError when incomplete."""
    wanted = {row["pair_id"] for row in study["order"]}
    found = {}
    for item in output["predictions"]:
        probability = float(item["probability_draft_1"])
        if item["pair_id"] in wanted and 0.0 <= probability <= 1.0:
            found[item["pair_id"]] = {"probability_draft_1": probability, "choice": int(item["choice"])}
    if set(found) != wanted:
        raise ValueError(f"missing pairs: {sorted(wanted - set(found))}")
    return found


def require_sdk():
    """Stop with instructions when model calls are needed and the SDK is not installed."""
    if importlib.util.find_spec("claude_agent_sdk") is None:
        sys.exit("Some model responses are not in the cache, and new calls need the Claude Agent "
                 "SDK (Python 3.10+) and a local Claude Code login: "
                 "pip install -r requirements-optional.txt")


async def ask(prompt, study):
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=MODEL, effort=EFFORT, system_prompt=SYSTEM, tools=[], setting_sources=[],
        max_turns=4, output_format={"type": "json_schema", "schema": SCHEMA})
    result = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            result = message
    if result is None or result.is_error or not result.structured_output:
        raise RuntimeError(f"no structured output: {getattr(result, 'result', None)!r:.300}")
    return parse_predictions(result.structured_output, study)


async def collect(study, cache, jobs, retries):
    """Fill the cache with one response per (participant or control, form version)."""
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(who, version) for who in [CONTROL] + sorted(study["emails"]) for version in VERSIONS
            if not (cache / f"{who}_{version}.json").exists()]
    if not todo:
        return
    require_sdk()
    print(f"{len(todo)} model calls to make ({MODEL}, effort {EFFORT})", file=sys.stderr)
    gate = asyncio.Semaphore(jobs)

    async def run(who, version):
        prompt = build_prompt(study, who, version)
        async with gate:
            for attempt in range(retries + 1):
                try:
                    predictions = await ask(prompt, study)
                    break
                except Exception as error:  # retried, then reported
                    if attempt == retries:
                        print(f"FAILED {who} {version}: {error}", file=sys.stderr)
                        return
        record = {"participant": who, "version": version, "model": MODEL, "effort": EFFORT,
                  "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "prompt": prompt, "predictions": predictions}
        (cache / f"{who}_{version}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"done {who} {version}", file=sys.stderr)

    await asyncio.gather(*(run(who, version) for who, version in todo))


def probability_of_a(study, cache, who):
    """P(draft A chosen) per pair, averaged over the two form versions, and their agreement."""
    by_version = []
    for version in VERSIONS:
        record = json.loads((cache / f"{who}_{version}.json").read_text(encoding="utf-8"))
        row_of = {row["pair_id"]: row for row in study["order"]}
        by_version.append({
            pair: value["probability_draft_1"] if first_side(row_of[pair], version) == "A"
            else 1.0 - value["probability_draft_1"]
            for pair, value in record["predictions"].items()})
    pairs = sorted(by_version[0])
    mean = {pair: (by_version[0][pair] + by_version[1][pair]) / 2 for pair in pairs}
    agree = np.mean([(by_version[0][pair] > 0.5) == (by_version[1][pair] > 0.5) for pair in pairs])
    return mean, float(agree)


def credit(probability_a, chosen):
    """1 for a correct prediction, 0.5 for equal probabilities, 0 otherwise (as in the proposal)."""
    if probability_a == 0.5:
        return 0.5
    return float((probability_a > 0.5) == (chosen == "A"))


def summarize(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()),
            "standard_error_across_participants": float(values.std(ddof=1) / np.sqrt(len(values))),
            "per_participant": [float(v) for v in values]}


def bootstrap_interval(values, resamples, seed):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def score(study, cache, resamples, seed):
    participants = sorted(study["chosen"])
    control, control_agreement = probability_of_a(study, cache, CONTROL)
    subsets = {"all_32_pairs": sorted(study["phase"]),
               "test_20_pairs": sorted(p for p, phase in study["phase"].items() if phase == "test")}
    per_person, agreement = {}, []
    for who in participants:
        per_person[who], agree = probability_of_a(study, cache, who)
        agreement.append(agree)
    report = {"participants": participants, "form_version_agreement": {
        "with_emails": float(np.mean(agreement)), "no_emails": control_agreement}}
    for name, pairs in subsets.items():
        with_emails = [np.mean([credit(per_person[who][p], study["chosen"][who][p]) for p in pairs])
                       for who in participants]
        without = [np.mean([credit(control[p], study["chosen"][who][p]) for p in pairs])
                   for who in participants]
        difference = np.subtract(with_emails, without)
        report[name] = {
            "pairs": len(pairs),
            "accuracy_with_emails": summarize(with_emails),
            "accuracy_no_emails": summarize(without),
            "difference": {**summarize(difference),
                           "interval": bootstrap_interval(difference, resamples, seed),
                           "participants_better_with_emails": int((difference > 0).sum()),
                           "participants_worse_with_emails": int((difference < 0).sum())}}
    return report


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=here / "study_data")
    parser.add_argument("--materials", type=Path, default=here / "materials")
    parser.add_argument("--cache", type=Path, default=here / "results" / "llm_cache")
    parser.add_argument("--output", type=Path, default=here / "results" / "llm_writing_predictor.json")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=329)
    args = parser.parse_args(argv)

    study = load_study(args.data, args.materials)
    asyncio.run(collect(study, args.cache, args.jobs, args.retries))
    missing = [f"{who}_{version}" for who in [CONTROL] + sorted(study["emails"]) for version in VERSIONS
               if not (args.cache / f"{who}_{version}.json").exists()]
    if missing:
        sys.exit(f"{len(missing)} responses are missing; run again to retry: {missing}")
    report = {
        "note": ("Exploratory, added after the primary results were seen. The model sees a "
                 "participant's three emails and none of their choices. Negative difference means "
                 "the emails made predictions worse than the no-emails control."),
        "settings": {"model": MODEL, "effort": EFFORT, "form_versions": list(VERSIONS),
                     "bootstrap_resamples": args.bootstrap, "seed": args.seed},
        **score(study, args.cache, args.bootstrap, args.seed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name in ("all_32_pairs", "test_20_pairs"):
        block = report[name]
        print(f"{name}: with emails {block['accuracy_with_emails']['mean']:.3f}, "
              f"no emails {block['accuracy_no_emails']['mean']:.3f}, "
              f"difference {block['difference']['mean']:+.3f} "
              f"[{block['difference']['interval'][0]:+.3f}, {block['difference']['interval'][1]:+.3f}]")


if __name__ == "__main__":
    main()
