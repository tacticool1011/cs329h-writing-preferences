"""Load the three study tables (drafts, writing samples, choices).

Column schema, one CSV per table inside a single folder:

drafts.csv   pair_id, side (A or B), scenario, phase (learn or test),
             word_count, formality_r1, formality_r2, warmth_r1, warmth_r2
writing.csv  participant, email_id, scenario (the writing prompt),
             word_count, formality_r1, formality_r2, warmth_r1, warmth_r2
choices.csv  participant, pair_id, presentation (1, or 2 for a repeat),
             position (the question's place in that person's survey, 1 to 36),
             chosen (A or B, the draft's identity, not its screen position)

Features are log word count and the two raters' mean formality and warmth,
standardized with the mean and standard deviation of the prepared drafts.

The loader checks the study design: 12 learning and 20 test pairs, three
emails per participant, four repeated test questions each separated from its
first presentation by at least eight other questions, and different scenarios
for the writing tasks, learning pairs and test pairs. A deviation raises an
error unless strict=False, in which case it is listed in the report.
Unanswered questions are reported but are not deviations.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = ("log_words", "formality", "warmth")
RATED = ("formality", "warmth")
TEXT_COLUMNS = ["word_count"] + [f"{name}_r{k}" for name in RATED for k in (1, 2)]

# Study design.
DESIGN = {"learning_pairs": 12, "test_pairs": 20, "emails": 3, "repeats": 4,
          "repeat_separation": 8}


class DesignError(ValueError):
    """The tables do not follow the study design."""


@dataclass
class Dataset:
    participants: tuple
    pair_ids: tuple
    scenario: np.ndarray   # (pairs,) scenario name of each pair
    learn: np.ndarray      # (pairs,) True for learning pairs, False for test pairs
    a: np.ndarray          # (pairs, 3) standardized features of draft A
    b: np.ndarray          # (pairs, 3) standardized features of draft B
    writing: np.ndarray    # (participants, 3) mean standardized writing features
    labels: np.ndarray     # (participants, pairs) 1 if A chosen, nan if unanswered
    repeats: np.ndarray    # (participants, pairs) second presentation, nan if none
    info: dict

    @property
    def test(self):
        return ~self.learn


def read_table(path, required):
    if not Path(path).is_file():
        raise FileNotFoundError(f"{path} not found. A study folder holds drafts.csv, writing.csv "
                                "and choices.csv (see 'Study tables' in the README).")
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")
    missing = sorted(set(required) - set(rows[0]))
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    return [{key: (value or "").strip() for key, value in row.items()} for row in rows]


def raw_features(row, where):
    """Return [log words, mean formality, mean warmth] and the four ratings."""
    try:
        words = float(row["word_count"])
        ratings = [float(row[f"{name}_r{k}"]) for name in RATED for k in (1, 2)]
    except ValueError:
        raise ValueError(f"{where}: word count and ratings must be numbers") from None
    if not words > 0 or any(not 1 <= value <= 5 for value in ratings):
        raise ValueError(f"{where}: need a positive word count and ratings from 1 to 5")
    return [np.log(words), (ratings[0] + ratings[1]) / 2, (ratings[2] + ratings[3]) / 2], ratings


def rater_agreement(ratings):
    """Agreement between the two raters over every rated text."""
    ratings = np.asarray(ratings, dtype=float)
    result = {"texts": int(len(ratings))}
    for index, name in enumerate(RATED):
        first, second = ratings[:, 2 * index], ratings[:, 2 * index + 1]
        constant = first.std() == 0 or second.std() == 0
        gap = np.abs(first - second)
        result[name] = {
            "pearson": None if constant else float(np.corrcoef(first, second)[0, 1]),
            "mean_absolute_difference": float(gap.mean()),
            "exact_agreement": float(np.mean(gap == 0)),
            "within_one_point": float(np.mean(gap <= 1)),
        }
    return result


def design_deviations(learn, draft_scenarios, writing_scenarios, email_counts,
                      participants, pair_ids, labels, repeats, positions):
    """List every way the tables differ from DESIGN."""
    found = []
    if learn.sum() != DESIGN["learning_pairs"] or (~learn).sum() != DESIGN["test_pairs"]:
        found.append(f"{int(learn.sum())} learning and {int((~learn).sum())} test pairs; "
                     f"the design has {DESIGN['learning_pairs']} and {DESIGN['test_pairs']}")
    learn_scenarios = set(draft_scenarios[learn])
    test_scenarios = set(draft_scenarios[~learn])
    for first, second, names in ((learn_scenarios, test_scenarios, "learning and test pairs"),
                                 (writing_scenarios, learn_scenarios | test_scenarios,
                                  "writing tasks and draft pairs")):
        shared = sorted(first & second)
        if shared:
            found.append(f"{names} share scenarios {shared}")
    for i, person in enumerate(participants):
        if email_counts[i] != DESIGN["emails"]:
            found.append(f"{person} has {email_counts[i]} emails, not {DESIGN['emails']}")
        repeated = np.flatnonzero(~np.isnan(repeats[i]))
        if len(repeated) != DESIGN["repeats"]:
            found.append(f"{person} has {len(repeated)} repeated questions, not {DESIGN['repeats']}")
        for k in repeated:
            between = positions[i, k, 1] - positions[i, k, 0] - 1
            if between < DESIGN["repeat_separation"]:
                found.append(f"{person}: repeat of {pair_ids[k]} follows its first presentation "
                             f"after {int(between)} other questions, fewer than "
                             f"{DESIGN['repeat_separation']}")
    return found


@dataclass
class Drafts:
    pair_ids: tuple
    scenario: np.ndarray   # (pairs,)
    learn: np.ndarray      # (pairs,) True for learning pairs
    a: np.ndarray          # (pairs, 3) standardized features of draft A
    b: np.ndarray          # (pairs, 3) standardized features of draft B
    mean: np.ndarray       # (3,) raw feature means used for standardization
    sd: np.ndarray         # (3,) raw feature standard deviations
    ratings: list          # every draft's four ratings, for rater agreement


def load_drafts(path):
    """Read drafts.csv, one row per side of each pair, and standardize the features."""
    pairs, all_ratings = {}, []
    for number, row in enumerate(read_table(path,
                                            ["pair_id", "side", "scenario", "phase"] + TEXT_COLUMNS), 2):
        where = f"drafts.csv line {number}"
        side, phase = row["side"].upper(), row["phase"].lower()
        if side not in ("A", "B") or phase not in ("learn", "test"):
            raise ValueError(f"{where}: side must be A or B and phase learn or test")
        entry = pairs.setdefault(row["pair_id"], {"scenario": row["scenario"], "phase": phase})
        if side in entry or (entry["scenario"], entry["phase"]) != (row["scenario"], phase):
            raise ValueError(f"{where}: duplicate side or inconsistent scenario/phase for the pair")
        entry[side], ratings = raw_features(row, where)
        all_ratings.append(ratings)
    incomplete = [pair for pair, entry in pairs.items() if "A" not in entry or "B" not in entry]
    if incomplete:
        raise ValueError(f"Pairs missing a side: {incomplete}")
    pair_ids = tuple(pairs)
    raw_a = np.array([pairs[pair]["A"] for pair in pair_ids])
    raw_b = np.array([pairs[pair]["B"] for pair in pair_ids])
    learn = np.array([pairs[pair]["phase"] == "learn" for pair in pair_ids])
    if not learn.any() or learn.all():
        raise ValueError("Need both learning and test pairs")
    drafts = np.concatenate([raw_a, raw_b])
    mean, sd = drafts.mean(axis=0), drafts.std(axis=0)
    if np.any(sd == 0):
        raise ValueError("A feature does not vary across the prepared drafts")
    scenario = np.array([pairs[pair]["scenario"] for pair in pair_ids])
    return Drafts(pair_ids, scenario, learn, (raw_a - mean) / sd, (raw_b - mean) / sd,
                  mean, sd, all_ratings)


def load(folder, strict=True):
    folder = Path(folder)
    drafts = load_drafts(folder / "drafts.csv")
    pair_ids, learn, scenario, mean, sd = (drafts.pair_ids, drafts.learn, drafts.scenario,
                                           drafts.mean, drafts.sd)
    all_ratings = list(drafts.ratings)

    # Writing samples: average each person's standardized emails.
    emails, writing_scenarios = {}, set()
    for number, row in enumerate(read_table(folder / "writing.csv",
                                            ["participant", "email_id", "scenario"] + TEXT_COLUMNS), 2):
        features, ratings = raw_features(row, f"writing.csv line {number}")
        emails.setdefault(row["participant"], []).append(features)
        writing_scenarios.add(row["scenario"])
        all_ratings.append(ratings)

    # Choices: first presentations are the answers, second ones are repeats.
    rows = read_table(folder / "choices.csv",
                      ["participant", "pair_id", "presentation", "position", "chosen"])
    participants = tuple(dict.fromkeys(row["participant"] for row in rows))
    without_writing = [person for person in participants if person not in emails]
    if without_writing:
        raise ValueError(f"Participants with choices but no writing samples: {without_writing}")
    person_index = {person: i for i, person in enumerate(participants)}
    pair_index = {pair: i for i, pair in enumerate(pair_ids)}
    labels = np.full((len(participants), len(pair_ids)), np.nan)
    repeats = labels.copy()
    positions = np.full((len(participants), len(pair_ids), 2), np.nan)
    used_positions = {person: set() for person in participants}
    for number, row in enumerate(rows, 2):
        where = f"choices.csv line {number}"
        chosen = row["chosen"].upper()
        if row["pair_id"] not in pair_index or chosen not in ("A", "B"):
            raise ValueError(f"{where}: unknown pair or chosen is not A or B")
        if row["presentation"] not in ("1", "2"):
            raise ValueError(f"{where}: presentation must be 1 or 2")
        if not row["position"].isdigit() or int(row["position"]) < 1:
            raise ValueError(f"{where}: position must be a positive whole number")
        position = int(row["position"])
        if position in used_positions[row["participant"]]:
            raise ValueError(f"{where}: two questions share position {position}")
        used_positions[row["participant"]].add(position)
        table = labels if row["presentation"] == "1" else repeats
        cell = person_index[row["participant"]], pair_index[row["pair_id"]]
        if not np.isnan(table[cell]):
            raise ValueError(f"{where}: duplicate answer")
        table[cell] = float(chosen == "A")
        positions[cell + (int(row["presentation"]) - 1,)] = position
    if np.any(~np.isnan(repeats) & np.isnan(labels)):
        raise ValueError("A repeat answer has no first presentation")
    if np.any(~np.isnan(repeats[:, learn])):
        raise ValueError("Repeats must be test pairs; learning pairs are shown once")

    if np.any(positions[..., 1] <= positions[..., 0]):
        raise ValueError("A repeat must come after its first presentation")

    a, b = drafts.a, drafts.b
    writing = np.array([(np.mean(emails[person], axis=0) - mean) / sd for person in participants])
    email_counts = [len(emails[person]) for person in participants]
    deviations = design_deviations(learn, scenario, writing_scenarios, email_counts,
                                   participants, pair_ids, labels, repeats, positions)
    if deviations and strict:
        raise DesignError("The tables do not follow the study design:\n  "
                          + "\n  ".join(deviations))
    info = {
        "synthetic": (folder / "SYNTHETIC.txt").exists(),
        "participants": len(participants),
        "learning_pairs": int(learn.sum()),
        "test_pairs": int((~learn).sum()),
        "scenarios": sorted(set(scenario)),
        "writing_scenarios": sorted(writing_scenarios),
        "design_deviations": deviations,
        "emails_per_participant": [min(email_counts), max(email_counts)],
        "unanswered_learning_choices": int(np.isnan(labels[:, learn]).sum()),
        "unanswered_test_choices": int(np.isnan(labels[:, ~learn]).sum()),
        "repeat_answers": int((~np.isnan(repeats)).sum()),
        "writing_only_participants_ignored": sorted(set(emails) - set(participants)),
        "standardization": {"features": FEATURES, "mean": mean.tolist(), "sd": sd.tolist()},
        # Where participants' writing sits on the drafts' scale. A mean far from
        # zero is a shared gap between survey writing and the prepared drafts.
        "writing_centers_on_draft_scale": {"mean": dict(zip(FEATURES, writing.mean(axis=0).tolist())),
                                           "sd": dict(zip(FEATURES, writing.std(axis=0).tolist()))},
        "mean_absolute_feature_difference_within_pairs":
            dict(zip(FEATURES, np.abs(a - b).mean(axis=0).tolist())),
        "rater_agreement": rater_agreement(all_ratings),
    }
    return Dataset(participants, pair_ids, scenario, learn, a, b, writing, labels, repeats, info)
