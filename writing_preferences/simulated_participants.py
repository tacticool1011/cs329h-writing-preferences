"""Language model participants taking the same survey (exploratory).

Simulated participants write the three emails and then answer the 36 draft
choices, and the result is saved in the same table format as the real study so
the usual analysis runs on it unchanged. Nothing here is participant data, and
nothing here can show that people's writing reveals their preferences. It asks
two other questions: can the analysis find a link between writing and choices
when one exists, and do simulated participants behave like the real ones?

Three groups of simulated participants:

  no_persona     The same instructions every time. Differences between these
                 participants are sampling noise, so writing should not predict
                 choices. Negative control.
  persona        A synthetic person from NVIDIA's Nemotron-Personas-USA dataset
                 (CC BY 4.0). The description says nothing about email style.
  persona_style  The same person plus an explicit email style on the three
                 study features, drawn at random. The link is planted, so the
                 analysis should find it. Positive control.

The emails and the choices come from two separate model calls that share only
the description of the person. The model never sees its own emails while
choosing, so a link between the two can only come from who the person is.
Form versions alternate as in the real study. Emails are rated for formality
and warmth by the language model rater (llm_rater), and the drafts keep that
rater's scores (study_data_llm_rater/drafts.csv), so both use one scale.

The groups in simulated_study/ were made and analyzed with

    python -m writing_preferences.simulated_participants --arms persona --participants 100
    python -m writing_preferences.simulated_participants --arms no_persona persona_style \
        --participants 50
    python -m writing_preferences.analyze --data simulated_study/persona \
        --output results/report_sim_persona.json --bootstrap 200 --jobs 8

Every response is cached under --cache, and a run with a complete cache makes
no calls. New calls go through the Claude Agent SDK and the local Claude Code
login. Try it on a small scale first with --participants 2 and --output and
--cache pointing at scratch folders, so the saved study is left alone.
"""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from .llm_predictor import load_draft_text, load_situations, read_csv, require_sdk

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
ARMS = ("no_persona", "persona", "persona_style")
DATASET = "nvidia/Nemotron-Personas-USA"
DATASET_ROWS = 1_000_000
PERSONA_FIELDS = ("uuid", "persona", "professional_persona", "cultural_background", "sex", "age",
                  "education_level", "occupation", "city", "state")

WRITE_INTRO = ("Write three emails\n\nWrite each email as you normally would, without AI "
               "assistance. Use fictional names or placeholders.")
CHOOSE_INTRO = ("Draft choices\n\nImagine you are the sender in each situation. Read both drafts, "
                "then pick the one you would send. There are no right or wrong answers.")
SYSTEM_PLAIN = ("You are taking part in a research study about email. Answer as yourself. Give "
                "your answers only through the structured output.")
SYSTEM_PERSON = ("You are taking part in a research study about email as the person described "
                 "below. Answer exactly as this person would, in their own voice and with their "
                 "own habits and tastes. Never mention this description or that you are an AI. "
                 "Give your answers only through the structured output.\n\nWho you are:\n{person}")
STYLE = {
    "length": ("very short, two or three sentences at most", "short and to the point",
               "of medium length", "fairly detailed, with context and explanation",
               "long and thorough, running to several paragraphs"),
    "formality": ("very casual, like texting, with lowercase, fragments and slang",
                  "casual and relaxed", "neutral and polite", "fairly formal",
                  "very formal, with \"Dear ...\", full sentences, no contractions and a formal closing"),
    "warmth": ("strictly businesslike, with no pleasantries", "mostly businesslike, with few pleasantries",
               "courteous, with a brief thanks or well wish", "friendly and appreciative",
               "very warm and personal, with real care, gratitude or enthusiasm"),
}
WRITE_SCHEMA = {
    "type": "object",
    "properties": {"emails": {"type": "array", "minItems": 3, "maxItems": 3, "items": {
        "type": "object",
        "properties": {"number": {"type": "integer", "enum": [1, 2, 3]}, "text": {"type": "string"}},
        "required": ["number", "text"], "additionalProperties": False}}},
    "required": ["emails"], "additionalProperties": False,
}
CHOOSE_SCHEMA = {
    "type": "object",
    "properties": {"answers": {"type": "array", "items": {
        "type": "object",
        "properties": {"choice_number": {"type": "integer"}, "draft": {"type": "integer", "enum": [1, 2]}},
        "required": ["choice_number", "draft"], "additionalProperties": False}}},
    "required": ["answers"], "additionalProperties": False,
}


def word_count(text):
    """The same rule as materials/build_drafts_csv.py."""
    return sum(1 for token in text.split() if re.search(r"[A-Za-z0-9]", token))


def fetch_personas(count, seed, path):
    """Random adults from the persona dataset, fetched one at a time and kept in a file.

    Rows are visited in one fixed shuffle of the whole dataset, so asking for
    more people later extends the same list. People under 18 are skipped: the
    survey asks for emails to a professor and a manager.
    """
    path = Path(path)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if len(saved) >= count:
        return saved[:count]
    offsets = np.random.default_rng(seed).permutation(DATASET_ROWS).tolist()
    position = offsets.index(saved[-1]["offset"]) + 1 if saved else 0
    while len(saved) < count:
        offset = offsets[position]
        position += 1
        query = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "train",
                                        "offset": offset, "length": 1})
        request = urllib.request.Request(f"https://datasets-server.huggingface.co/rows?{query}",
                                         headers={"User-Agent": "python-urllib"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    row = json.load(response)["rows"][0]["row"]
                break
            except urllib.error.HTTPError as error:    # the server limits how fast rows can be read
                if error.code != 429 or attempt == 7:
                    raise
                time.sleep(float(error.headers.get("Retry-After") or 20 * (attempt + 1)))
        if int(row["age"]) < 18:
            continue
        saved.append({"offset": offset, **{field: row[field] for field in PERSONA_FIELDS}})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    return saved


def describe(persona):
    return (f"{persona['age']} years old, {persona['sex'].lower()}, "
            f"{persona['occupation'].replace('_', ' ')}, education: "
            f"{persona['education_level'].replace('_', ' ')}, lives in {persona['city']}, "
            f"{persona['state']}.\n\n{persona['persona']}\n\n{persona['professional_persona']}\n\n"
            f"{persona['cultural_background']}")


def roster(count, personas, seed):
    """Who the simulated participants are in each group. Style levels are drawn once per person."""
    rng = np.random.default_rng(seed + 1)
    levels = rng.integers(0, 5, size=(10000, 3))[:count]    # the same people whatever the count
    people = {arm: [] for arm in ARMS}
    for k in range(count):
        form = "original" if k % 2 == 0 else "swapped"
        style = dict(zip(STYLE, (int(v) for v in levels[k])))
        sentence = ("Your email style, both in what you write and in what you like to send: emails "
                    "that are " + ", ".join(STYLE[name][level] for name, level in style.items()) + ".")
        people["no_persona"].append({"id": f"n{k + 1:03d}", "form": form, "system": SYSTEM_PLAIN})
        if personas:
            person = describe(personas[k])
            people["persona"].append({"id": f"q{k + 1:03d}", "form": form, "persona": personas[k]["uuid"],
                                      "system": SYSTEM_PERSON.format(person=person)})
            people["persona_style"].append({
                "id": f"s{k + 1:03d}", "form": form, "persona": personas[k]["uuid"], "style": style,
                "system": SYSTEM_PERSON.format(person=person + "\n\n" + sentence)})
    return people


def load_survey(materials):
    texts, pair_scenario = load_draft_text(materials / "drafts.md")
    shown = load_situations(materials / "situations.md")
    order = sorted(read_csv(materials / "survey_order.csv"), key=lambda row: int(row["position"]))
    return {"texts": texts, "pair_scenario": pair_scenario, "shown": shown, "order": order,
            "prompts": sorted(key for key in shown if key.startswith("W"))}


def sides(row, form):
    """(side shown as Draft 1, side shown as Draft 2) for this form version."""
    first = row["draft_1"] if form == "original" else row["draft_2"]
    return first, "B" if first == "A" else "A"


def write_prompt(survey):
    parts = [WRITE_INTRO]
    parts += [f"Email {number} of 3. {survey['shown'][prompt]}"
              for number, prompt in enumerate(survey["prompts"], 1)]
    return "\n\n".join(parts)


def choose_prompt(survey, form):
    parts = [CHOOSE_INTRO]
    for row in survey["order"]:
        first, second = sides(row, form)
        pair = row["pair_id"]
        parts.append(f"Choice {row['position']} of {len(survey['order'])}. Which draft would you send?\n"
                     f"{survey['shown'][survey['pair_scenario'][pair]]}\n\n"
                     f"DRAFT 1\n{survey['texts'][(pair, first)]}\n\n"
                     f"DRAFT 2\n{survey['texts'][(pair, second)]}")
    parts.append(f"Answer every choice from 1 to {len(survey['order'])}.")
    return "\n\n".join(parts)


def parse_emails(output):
    emails = {int(item["number"]): item["text"].strip() for item in output["emails"]}
    if sorted(emails) != [1, 2, 3] or any(word_count(text) == 0 for text in emails.values()):
        raise ValueError("need three emails with text")
    return [emails[number] for number in (1, 2, 3)]


def parse_answers(output, survey):
    answers = {int(item["choice_number"]): int(item["draft"]) for item in output["answers"]}
    wanted = [int(row["position"]) for row in survey["order"]]
    if sorted(answers) != wanted:
        raise ValueError(f"answers for {len(answers)} of {len(wanted)} choices")
    return [answers[position] for position in wanted]


async def ask(system, prompt, schema, model, effort):
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=model, effort=effort, system_prompt=system, tools=[], setting_sources=[],
        max_turns=4, output_format={"type": "json_schema", "schema": schema})
    result = None
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, ResultMessage):
            result = message
    if result is None or result.is_error or not result.structured_output:
        raise RuntimeError(f"no structured output: {getattr(result, 'result', None)!r:.300}")
    return result.structured_output


async def collect(people, survey, cache, model, effort, jobs, retries, tasks=("write", "choose")):
    """One writing call and one separate choosing call per simulated participant."""
    gate = asyncio.Semaphore(jobs)
    stamp = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")

    async def run(arm, person, task):
        path = cache / arm / f"{person['id']}_{task}.json"
        if path.exists():
            return
        if task == "write":
            prompt, schema = write_prompt(survey), WRITE_SCHEMA
            parse = parse_emails
        else:
            prompt, schema = choose_prompt(survey, person["form"]), CHOOSE_SCHEMA
            parse = lambda output: parse_answers(output, survey)
        async with gate:
            for attempt in range(retries + 1):
                try:
                    answer = parse(await ask(person["system"], prompt, schema, model, effort))
                    break
                except Exception as error:  # retried, then reported
                    if attempt == retries:
                        print(f"FAILED {arm} {person['id']} {task}: {error}", file=sys.stderr)
                        return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"participant": person["id"], "arm": arm, "task": task,
                                    "model": model, "effort": effort, "created_utc": stamp(),
                                    "system": person["system"], "prompt": prompt, "answer": answer},
                                   indent=1), encoding="utf-8")
        print(f"done {arm} {person['id']} {task}", file=sys.stderr)

    await asyncio.gather(*(run(arm, person, task) for arm, members in people.items()
                           for person in members for task in tasks))


def answer(cache, arm, person, task):
    path = cache / arm / f"{person['id']}_{task}.json"
    return json.loads(path.read_text(encoding="utf-8"))["answer"] if path.exists() else None


def email_items(people, survey, cache):
    """Every simulated email that has been written, in the form the rater takes."""
    return [{"key": f"email_{arm}_{person['id']}_e{number}", "context": survey["shown"][prompt], "text": text}
            for arm, members in people.items() for person in members
            if answer(cache, arm, person, "write")
            for number, (prompt, text) in enumerate(zip(survey["prompts"],
                                                        answer(cache, arm, person, "write")), 1)]


async def run_all(people, survey, cache, model, effort, jobs, rating_jobs, retries):
    """Emails first, then the choices and the email ratings side by side."""
    from . import llm_rater

    await collect(people, survey, cache, model, effort, jobs, retries, tasks=("write",))
    await asyncio.gather(
        collect(people, survey, cache, model, effort, jobs, retries, tasks=("choose",)),
        llm_rater.collect(email_items(people, survey, cache), cache / "ratings", rating_jobs, retries))


def load_ratings(items, cache):
    from . import llm_rater

    return {(item["key"], number): llm_rater.rating(cache, item["key"], number)
            for item in items for number in llm_rater.PASSES
            if (cache / f"{item['key']}_pass{number}.json").exists()}


def write_tables(arm, members, survey, cache, ratings, drafts, output):
    folder = output / arm
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(drafts, folder / "drafts.csv")
    (folder / "SYNTHETIC.txt").write_text(
        "Simulated participants from writing_preferences.simulated_participants "
        f"(group: {arm}). Not participant data.\n", encoding="utf-8")
    writing, choices = [], []
    for person in members:
        emails = answer(cache, arm, person, "write")
        for number, (prompt, text) in enumerate(zip(survey["prompts"], emails), 1):
            key = f"email_{arm}_{person['id']}_e{number}"
            writing.append({"participant": person["id"], "email_id": f"{person['id']}_e{number}",
                            "scenario": prompt, "word_count": word_count(text),
                            "formality_r1": ratings[(key, 1)]["formality"],
                            "formality_r2": ratings[(key, 2)]["formality"],
                            "warmth_r1": ratings[(key, 1)]["warmth"],
                            "warmth_r2": ratings[(key, 2)]["warmth"], "text": text})
        for row, draft in zip(survey["order"], answer(cache, arm, person, "choose")):
            choices.append({"participant": person["id"], "pair_id": row["pair_id"],
                            "presentation": row["presentation"], "position": row["position"],
                            "chosen": sides(row, person["form"])[draft - 1], "form": person["form"]})
    for name, rows in (("writing.csv", writing), ("choices.csv", choices)):
        with open(folder / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (folder / "participants.json").write_text(json.dumps(
        [{key: value for key, value in person.items() if key != "system"} for person in members],
        indent=1), encoding="utf-8")
    return folder


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--participants", type=int, default=100, help="simulated participants per group")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--materials", type=Path, default=here / "materials")
    parser.add_argument("--drafts", type=Path, default=here / "study_data_llm_rater" / "drafts.csv")
    parser.add_argument("--personas", type=Path, default=here / "simulated_study" / "personas.json")
    parser.add_argument("--output", type=Path, default=here / "simulated_study")
    parser.add_argument("--cache", type=Path, default=here / "results" / "sim_cache")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default=EFFORT)
    parser.add_argument("--jobs", type=int, default=8, help="participant calls at once")
    parser.add_argument("--rating-jobs", type=int, default=8, help="rating calls at once")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=329)
    args = parser.parse_args(argv)

    survey = load_survey(args.materials)
    needs_personas = any(arm != "no_persona" for arm in args.arms)
    personas = fetch_personas(args.participants, args.seed, args.personas) if needs_personas else []
    everyone = roster(args.participants, personas, args.seed)
    people = {arm: everyone[arm] for arm in args.arms}
    if any(answer(args.cache, arm, person, task) is None for arm, members in people.items()
           for person in members for task in ("write", "choose")):
        require_sdk()
    asyncio.run(run_all(people, survey, args.cache, args.model, args.effort, args.jobs,
                        args.rating_jobs, args.retries))

    complete = {arm: [person for person in members
                      if answer(args.cache, arm, person, "write") and answer(args.cache, arm, person, "choose")]
                for arm, members in people.items()}
    missing = sum(len(people[arm]) - len(complete[arm]) for arm in people)
    if missing:
        sys.exit(f"{missing} simulated participants are incomplete; run again to retry")
    items = email_items(complete, survey, args.cache)
    ratings = load_ratings(items, args.cache / "ratings")
    if len(ratings) != 2 * len(items):
        sys.exit(f"{2 * len(items) - len(ratings)} ratings are missing; run again to retry")
    for arm, members in complete.items():
        folder = write_tables(arm, members, survey, args.cache, ratings, args.drafts, args.output)
        print(f"Wrote {len(members)} simulated participants to {folder}")


if __name__ == "__main__":
    main()
