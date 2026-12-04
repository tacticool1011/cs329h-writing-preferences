"""Language model ratings of formality and warmth (exploratory).

Replaces the two human raters with two independent passes of a language model
over the same 124 texts, using the rubric the human raters saw. It writes a
copy of the study tables in which formality_r1/warmth_r1 hold the first pass
and formality_r2/warmth_r2 the second, so the usual analysis runs unchanged:

    python -m writing_preferences.llm_rater
    python -m writing_preferences.analyze --data study_data_llm_rater \
        --output results/report_llm_rater.json --order 21 --check-order 31 --jobs 8

It also prints how the model's ratings compare with the human ones and saves
that comparison to results/llm_rater_agreement.json. Responses are cached under
results/llm_rater_cache, and a complete cache needs neither the SDK nor a
login. New calls go through the Claude Agent SDK and the local Claude Code
login. Each text is rated in its own request.

With --from-tables no ratings are collected: the comparison is recomputed from
the tables already saved in study_data_llm_rater.
"""

import argparse
import asyncio
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from .llm_predictor import load_draft_text, load_situations, read_csv, require_sdk

MODEL = "claude-opus-5-5"
EFFORT = "medium"
PASSES = (1, 2)
SYSTEM = ("You rate the style of emails for a research study. Give your ratings only through "
          "the structured output.")
RUBRIC = """Rate the email below on two scales from 1 to 5. Use whole numbers; 2 and 4 are fine for in between.

Formality
1: Texting register: lowercase, fragments, slang, emoticons.
3: Neutral and polite: "Hi Maya," contractions fine.
5: "Dear ...," full sentences, no contractions, formal closing and full name.

Warmth
1: Purely transactional, no pleasantries or thanks.
3: Courteous: a brief thanks or well wish.
5: Personal and appreciative: care, gratitude or enthusiasm."""
SCHEMA = {
    "type": "object",
    "properties": {"formality": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
                   "warmth": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
    "required": ["formality", "warmth"],
    "additionalProperties": False,
}


def load_items(data, materials):
    """Every text to rate: key, the context raters saw, and the text."""
    texts, pair_scenario = load_draft_text(materials / "drafts.md")
    shown = load_situations(materials / "situations.md")
    items = [{"key": f"draft_{pair}_{side}", "context": shown[pair_scenario[pair]], "text": text}
             for (pair, side), text in sorted(texts.items())]
    for row in read_csv(data / "writing.csv"):
        items.append({"key": f"email_{row['email_id']}", "context": shown[row["scenario"]],
                      "text": row["text"].strip()})
    return items


async def ask(item):
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=MODEL, effort=EFFORT, system_prompt=SYSTEM, tools=[], setting_sources=[],
        max_turns=4, output_format={"type": "json_schema", "schema": SCHEMA})
    prompt = f"{RUBRIC}\n\nSituation: {item['context']}\n\nEMAIL\n{item['text']}"
    result = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            result = message
    output = getattr(result, "structured_output", None)
    if result is None or result.is_error or not output:
        raise RuntimeError(f"no structured output: {getattr(result, 'result', None)!r:.300}")
    return {"formality": int(output["formality"]), "warmth": int(output["warmth"])}


async def collect(items, cache, jobs, retries):
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(item, number) for item in items for number in PASSES
            if not (cache / f"{item['key']}_pass{number}.json").exists()]
    if not todo:
        return
    require_sdk()
    print(f"{len(todo)} model calls to make ({MODEL}, effort {EFFORT})", file=sys.stderr)
    gate, done = asyncio.Semaphore(jobs), [0]

    async def run(item, number):
        async with gate:
            for attempt in range(retries + 1):
                try:
                    rating = await ask(item)
                    break
                except Exception as error:  # retried, then reported
                    if attempt == retries:
                        print(f"FAILED {item['key']} pass {number}: {error}", file=sys.stderr)
                        return
        record = {"key": item["key"], "pass": number, "model": MODEL, "effort": EFFORT, **rating}
        (cache / f"{item['key']}_pass{number}.json").write_text(json.dumps(record), encoding="utf-8")
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"{done[0]} of {len(todo)} done", file=sys.stderr)

    await asyncio.gather(*(run(item, number) for item, number in todo))


def rating(cache, key, number):
    return json.loads((cache / f"{key}_pass{number}.json").read_text(encoding="utf-8"))


def write_tables(data, output, cache):
    """Copy the study tables with the model's two passes in the rating columns."""
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(data / "choices.csv", output / "choices.csv")
    for name, key_of in (("drafts.csv", lambda row: f"draft_{row['pair_id']}_{row['side']}"),
                         ("writing.csv", lambda row: f"email_{row['email_id']}")):
        with open(data / name, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            for feature in ("formality", "warmth"):
                for k in PASSES:
                    row[f"{feature}_r{k}"] = rating(cache, key_of(row), k)[feature]
        with open(output / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "LLM_RATED.txt").write_text(
        f"Ratings in this folder are from {MODEL} (two passes), not the human raters.\n",
        encoding="utf-8")


def compare(data, output):
    """Human and model scores of every text and feature, read from the two sets of tables."""
    pairs = []  # (table, feature, human mean, model mean, human scores, model scores)
    for name, keys in (("drafts.csv", ("pair_id", "side")), ("writing.csv", ("email_id",))):
        for human, model in zip(read_csv(data / name), read_csv(output / name)):
            if any(human[key] != model[key] for key in keys):
                raise ValueError(f"{name} in {data} and {output} list different texts")
            for feature in ("formality", "warmth"):
                scores = [[float(row[f"{feature}_r{k}"]) for k in PASSES] for row in (human, model)]
                pairs.append((name, feature, np.mean(scores[0]), np.mean(scores[1]), *scores))
    return pairs


def agreement(pairs):
    report = {}
    for feature in ("formality", "warmth"):
        rows = [p for p in pairs if p[1] == feature]
        human, model = np.array([p[2] for p in rows]), np.array([p[3] for p in rows])
        humans, models = np.array([p[4] for p in rows]), np.array([p[5] for p in rows])
        report[feature] = {
            "texts": len(rows),
            "model_mean_vs_human_mean_pearson": float(np.corrcoef(human, model)[0, 1]),
            "model_mean_minus_human_mean": float((model - human).mean()),
            "mean_absolute_difference": float(np.abs(model - human).mean()),
            "human_rater_1_vs_2_pearson": float(np.corrcoef(humans[:, 0], humans[:, 1])[0, 1]),
            "model_pass_1_vs_2_pearson": float(np.corrcoef(models[:, 0], models[:, 1])[0, 1]),
            "model_passes_exact_agreement": float(np.mean(models[:, 0] == models[:, 1])),
            "by_table": {name: {"human_mean": float(np.mean([p[2] for p in rows if p[0] == name])),
                                "model_mean": float(np.mean([p[3] for p in rows if p[0] == name]))}
                         for name in ("drafts.csv", "writing.csv")}}
    return report


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, default=here / "study_data")
    parser.add_argument("--materials", type=Path, default=here / "materials")
    parser.add_argument("--cache", type=Path, default=here / "results" / "llm_rater_cache")
    parser.add_argument("--output", type=Path, default=here / "study_data_llm_rater")
    parser.add_argument("--agreement", type=Path, default=here / "results" / "llm_rater_agreement.json")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--from-tables", action="store_true",
                        help="make no calls; recompute the comparison from the tables in --output")
    args = parser.parse_args(argv)

    if not args.from_tables:
        items = load_items(args.data, args.materials)
        asyncio.run(collect(items, args.cache, args.jobs, args.retries))
        missing = [f"{item['key']}_pass{number}" for item in items for number in PASSES
                   if not (args.cache / f"{item['key']}_pass{number}.json").exists()]
        if missing:
            sys.exit(f"{len(missing)} ratings are missing; run again to retry: {missing[:5]}")
        write_tables(args.data, args.output, args.cache)
    report = {"settings": {"model": MODEL, "effort": EFFORT, "passes": len(PASSES)},
              **agreement(compare(args.data, args.output))}
    args.agreement.parent.mkdir(parents=True, exist_ok=True)
    args.agreement.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"Wrote {args.output} and {args.agreement}")


if __name__ == "__main__":
    main()
