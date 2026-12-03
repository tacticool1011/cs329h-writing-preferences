"""Turn the Google Forms response export into the study tables.

Download the responses as CSV (Responses tab, three dot menu, Download
responses) and save it under study_data/. Then run

    python materials/import_responses.py study_data/form_responses.csv

If a second version of the form showed every pair with Draft 1 and Draft 2
swapped, pass its export too and mark it with --swapped:

    python materials/import_responses.py original.csv --swapped version_b.csv

This writes, into study_data/:

- choices.csv: every answer translated from screen position (Draft 1 or
  Draft 2) to draft identity (A or B) with survey_order.csv.
- writing.csv: the three emails per participant with word counts and empty
  rating columns for the two raters. Running the script again keeps ratings
  already entered, matched by participant and email.
- drafts.csv: a copy of materials/drafts.csv, since the analysis reads all
  three tables from one folder.

Participants are renamed p01, p02, ... in submission order across all files.
Only the emails and choices are copied; every other column (timestamps,
names, email addresses) is left out. Every response is imported.
"""

import argparse
import csv
from pathlib import Path
import re
import shutil
from datetime import datetime

from build_drafts_csv import word_count

HERE = Path(__file__).parent
WRITING_COLUMNS = ["participant", "email_id", "scenario", "word_count",
                   "formality_r1", "formality_r2", "warmth_r1", "warmth_r2", "text"]
RATINGS = WRITING_COLUMNS[4:8]
SCENARIOS = ["W1", "W2", "W3"]


def read_order(path):
    with open(path, newline="") as handle:
        return {int(row["position"]): row for row in csv.DictReader(handle)}


def find_columns(header):
    """Map each email number and choice position to its column in the export."""
    emails, choices = {}, {}
    for index, title in enumerate(header):
        email = re.match(r"^Email (\d) of 3\.", title)
        choice = re.match(r"^Choice (\d+) of 36\.", title)
        if email:
            emails[int(email[1])] = index
        elif choice:
            choices[int(choice[1])] = index
    if sorted(emails) != [1, 2, 3] or sorted(choices) != list(range(1, 37)):
        raise ValueError("The export does not have the expected 3 email and 36 choice columns. "
                         f"Found emails {sorted(emails)} and {len(choices)} choices.")
    return emails, choices


def read_responses(path, swapped):
    """Rows of one export as (timestamp, row, columns, swapped)."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        header, *rows = list(csv.reader(handle))
    columns = find_columns(header)
    stamp = header.index("Timestamp") if "Timestamp" in header else None
    out = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        when = datetime.min
        if stamp is not None:
            try:
                when = datetime.strptime(row[stamp].strip(), "%m/%d/%Y %H:%M:%S")
            except ValueError:
                pass
        out.append((when, row, columns, swapped))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("responses", type=Path, nargs="*", help="CSV downloaded from Google Forms")
    parser.add_argument("--swapped", type=Path, nargs="*", default=[],
                        help="exports of a form version with Draft 1 and Draft 2 swapped")
    parser.add_argument("--output", type=Path, default=Path("study_data"))
    parser.add_argument("--order", type=Path, default=HERE / "survey_order.csv")
    parser.add_argument("--drafts", type=Path, default=HERE / "drafts.csv")
    args = parser.parse_args()

    if not args.responses and not args.swapped:
        parser.error("give at least one export")
    order = read_order(args.order)
    responses = [r for path in args.responses for r in read_responses(path, False)]
    responses += [r for path in args.swapped for r in read_responses(path, True)]
    responses.sort(key=lambda r: r[0])

    writing, choices = [], []
    for _, row, (email_columns, choice_columns), swapped in responses:
        person = f"p{len({r['participant'] for r in choices}) + 1:02d}"
        for number, column in email_columns.items():
            text = row[column].strip()
            writing.append({"participant": person, "email_id": f"{person}_e{number}",
                            "scenario": SCENARIOS[number - 1], "word_count": word_count(text),
                            "text": text})
        for position, column in choice_columns.items():
            answer = row[column].strip()
            if answer not in ("Draft 1", "Draft 2"):
                raise ValueError(f"Response {person}, choice {position}: unexpected answer {answer!r}")
            question = order[position]
            first = (answer == "Draft 1") != swapped
            chosen = question["draft_1"] if first else question["draft_2"]
            choices.append({"participant": person, "pair_id": question["pair_id"],
                            "presentation": question["presentation"],
                            "position": position, "chosen": chosen,
                            "form": "swapped" if swapped else "original"})

    args.output.mkdir(parents=True, exist_ok=True)
    writing_path = args.output / "writing.csv"
    kept = {}
    if writing_path.exists():
        with open(writing_path, newline="") as handle:
            for row in csv.DictReader(handle):
                kept[row["email_id"]] = {k: row.get(k, "") for k in RATINGS}
    for row in writing:
        row.update(kept.get(row["email_id"], {k: "" for k in RATINGS}))

    with open(writing_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WRITING_COLUMNS)
        writer.writeheader()
        writer.writerows(writing)
    with open(args.output / "choices.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(choices[0]) if choices else [])
        writer.writeheader()
        writer.writerows(choices)
    shutil.copyfile(args.drafts, args.output / "drafts.csv")

    people = len(writing) // 3
    short = sum(1 for row in writing if row["word_count"] < 10)
    print(f"Imported {people} participants into {args.output}: "
          f"{len(choices)} choices, {len(writing)} emails to rate.")
    if short:
        print(f"Warning: {short} emails have fewer than 10 words. Check them in writing.csv.")


if __name__ == "__main__":
    main()
