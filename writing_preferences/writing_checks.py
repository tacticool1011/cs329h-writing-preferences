"""Two exploratory checks of the writing samples themselves.

    python -m writing_preferences.writing_checks

reliability    How well a person's three emails agree with each other on each
               feature, after removing the differences between the prompts.
               Reported for one email and for the three-email mean.
context match  Whether an email written for the same context (student,
               workplace or personal) as a draft pair predicts the choice on
               that pair better than the three-email mean or than the emails
               from the other two contexts. No choices are used for fitting, so
               all 32 pairs are scored. With a symmetric prior and no data, the
               predicted choice is the draft closer to the prior center.

Both run on the human ratings (study_data) and on the language model ratings
(study_data_llm_rater) and are written to results/writing_checks.json.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

FEATURES = ("log_words", "formality", "warmth")
PROMPTS = ("W1", "W2", "W3")
# The writing prompt with the same context as each draft situation (materials/situations.md).
MATCH = {"L1": "W1", "T1": "W1", "T2": "W1", "L2": "W2", "L3": "W2", "T3": "W2", "T4": "W2",
         "L4": "W3", "T5": "W3"}


def features(row):
    return [np.log(float(row["word_count"])),
            (float(row["formality_r1"]) + float(row["formality_r2"])) / 2,
            (float(row["warmth_r1"]) + float(row["warmth_r2"])) / 2]


def read(folder):
    def table(name):
        with open(folder / name, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    drafts = table("drafts.csv")
    raw = np.array([features(row) for row in drafts])
    mean, sd = raw.mean(axis=0), raw.std(axis=0)
    sides = {(row["pair_id"], row["side"]): (np.array(features(row)) - mean) / sd for row in drafts}
    scenario = {row["pair_id"]: row["scenario"] for row in drafts}
    writing, chosen = {}, {}
    for row in table("writing.csv"):
        writing.setdefault(row["participant"], {})[row["scenario"]] = (np.array(features(row)) - mean) / sd
    for row in table("choices.csv"):
        if row["presentation"] == "1":
            chosen.setdefault(row["participant"], {})[row["pair_id"]] = row["chosen"]
    return sides, scenario, writing, chosen


def reliability(writing):
    """One-way intraclass correlations after centering each prompt across participants."""
    people = sorted(writing)
    emails = np.array([[writing[person][prompt] for prompt in PROMPTS] for person in people])
    report = {}
    for f, name in enumerate(FEATURES):
        values = emails[:, :, f] - emails[:, :, f].mean(axis=0)
        n, k = values.shape
        between = k * values.mean(axis=1).var(ddof=1)
        within = ((values - values.mean(axis=1, keepdims=True)) ** 2).sum() / ((n - 1) * (k - 1))
        report[name] = {"single_email": float((between - within) / (between + (k - 1) * within)),
                        "three_email_mean": float((between - within) / between)}
    return report


def context_match(sides, scenario, writing, chosen, resamples, seed):
    people, pairs = sorted(writing), sorted(scenario)
    prompt_mean = {prompt: np.mean([writing[person][prompt] for person in people], axis=0)
                   for prompt in PROMPTS}

    def others(prompt):
        return [p for p in PROMPTS if p != prompt]

    def accuracy(center):
        scores = []
        for person in people:
            correct = []
            for pair in pairs:
                theta = center(person, MATCH[scenario[pair]])
                to_a = ((sides[pair, "A"] - theta) ** 2).sum()
                to_b = ((sides[pair, "B"] - theta) ** 2).sum()
                correct.append(0.5 if to_a == to_b else float((to_a < to_b) == (chosen[person][pair] == "A")))
            scores.append(np.mean(correct))
        return np.array(scores)

    centers = {
        "mean_of_three": lambda person, prompt: np.mean([writing[person][p] for p in PROMPTS], axis=0),
        "matched_email": lambda person, prompt: writing[person][prompt],
        "mismatched_emails": lambda person, prompt: np.mean([writing[person][p] for p in others(prompt)], axis=0),
        "gap_removed_mean_of_three": lambda person, prompt: np.mean(
            [writing[person][p] - prompt_mean[p] for p in PROMPTS], axis=0),
        "gap_removed_matched_email": lambda person, prompt: writing[person][prompt] - prompt_mean[prompt],
        "gap_removed_mismatched_emails": lambda person, prompt: np.mean(
            [writing[person][p] - prompt_mean[p] for p in others(prompt)], axis=0),
        "no_information": lambda person, prompt: np.zeros(3),
    }
    scores = {name: accuracy(center) for name, center in centers.items()}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(people), size=(resamples, len(people)))
    report = {"accuracy": {name: float(values.mean()) for name, values in scores.items()},
              "differences": {}}
    for first, second in (("matched_email", "mean_of_three"), ("matched_email", "mismatched_emails"),
                          ("gap_removed_matched_email", "gap_removed_mismatched_emails"),
                          ("gap_removed_matched_email", "no_information")):
        gap = scores[first] - scores[second]
        means = gap[draws].mean(axis=1)
        report["differences"][f"{first}_minus_{second}"] = {
            "mean": float(gap.mean()),
            "interval": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}
    return report


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, nargs="+",
                        default=[here / "study_data", here / "study_data_llm_rater"])
    parser.add_argument("--output", type=Path, default=here / "results" / "writing_checks.json")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=329)
    args = parser.parse_args(argv)

    report = {"note": "Exploratory. Added after the primary results were seen."}
    for folder in args.data:
        sides, scenario, writing, chosen = read(folder)
        people = sorted(writing)
        report[folder.name] = {
            "prompt_means_on_draft_scale": {
                prompt: dict(zip(FEATURES, np.mean([writing[p][prompt] for p in people], axis=0).tolist()))
                for prompt in PROMPTS},
            "reliability": reliability(writing),
            "context_match": context_match(sides, scenario, writing, chosen, args.bootstrap, args.seed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
