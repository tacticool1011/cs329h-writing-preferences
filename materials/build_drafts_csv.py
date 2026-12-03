"""Build drafts.csv from drafts.md for the analysis and the simulation.

Fills pair_id, side, scenario, phase and word_count from the drafts file and
leaves the four rating columns for the raters. Running it again after ratings
were entered keeps them: rows are matched by pair and side, and only the
generated columns are refreshed.

    python materials/build_drafts_csv.py

Word counts include the greeting and sign off. Only tokens containing a letter
or digit count, so emoticons such as :) do not.
"""

import argparse
import csv
from pathlib import Path
import re

HERE = Path(__file__).parent
COLUMNS = ["pair_id", "side", "scenario", "phase", "word_count",
           "formality_r1", "formality_r2", "warmth_r1", "warmth_r2"]
RATINGS = COLUMNS[5:]
PHASES = {"learning": "learn", "test": "test"}


def word_count(text):
    return sum(1 for token in text.split() if re.search(r"[A-Za-z0-9]", token))


def parse(path):
    rows, scenario, title, phase, current, lines = [], None, None, None, None, []

    def finish():
        if current:
            text = "\n".join(lines).strip()
            rows.append({**current, "word_count": word_count(text), "text": text})

    for line in Path(path).read_text().splitlines():
        situation = re.match(r"^## (\w+): (.*) \((learning|test)\)\s*$", line)
        draft = re.match(r"^### Pair (\d+) ([AB])\s*$", line)
        if situation or draft or line.startswith("#"):
            finish()
            current, lines = None, []
        if situation:
            scenario, title, phase = situation[1], situation[2], PHASES[situation[3]]
        elif draft:
            if scenario is None:
                raise ValueError(f"Pair {draft[1]} {draft[2]} appears before any situation heading")
            current = {"pair_id": f"pair_{int(draft[1]):02d}", "side": draft[2],
                       "scenario": scenario, "phase": phase, "title": title}
        elif current is not None:
            lines.append(line)
    finish()

    sides = {}
    for row in rows:
        sides.setdefault(row["pair_id"], []).append(row["side"])
    broken = [pair for pair, found in sides.items() if sorted(found) != ["A", "B"]]
    if broken:
        raise ValueError(f"Pairs without exactly one A and one B: {broken}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, default=HERE / "drafts.md")
    parser.add_argument("--output", type=Path, default=HERE / "drafts.csv")
    args = parser.parse_args()

    rows = parse(args.drafts)
    kept = {}
    if args.output.exists():
        with open(args.output, newline="") as handle:
            for row in csv.DictReader(handle):
                kept[(row["pair_id"], row["side"])] = {k: row.get(k, "") for k in RATINGS}
    for row in rows:
        row.update(kept.get((row["pair_id"], row["side"]), {k: "" for k in RATINGS}))
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    rated = sum(all(row[k] for k in RATINGS) for row in rows)
    learn = len({row["pair_id"] for row in rows if row["phase"] == "learn"})
    test = len({row["pair_id"] for row in rows if row["phase"] == "test"})
    print(f"Wrote {args.output}: {len(rows)} drafts in {learn} learning and {test} test pairs, "
          f"{rated} fully rated")


if __name__ == "__main__":
    main()
