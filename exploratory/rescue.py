"""Exploratory search for any link between how people write and what they choose.

NOT PRESPECIFIED. This was written after the primary analysis came back null,
to look for signal the proposal's model could have missed. Nothing here
replaces the primary comparison, and every test below is reported whether or
not it finds anything.

The family of seven tests was fixed before any of them was run on the real
choices, with one exception stated plainly: the three correlations of test 1
had already been looked at (-0.12, 0.00, +0.18).

  1 match3      People who write longer, more formal or warmer emails than
                other participants favor such drafts more than other
                participants do on the same pair. Mean of three correlations.
  2 cross3      Any writing feature against any preference lean (3 x 3).
                Largest absolute correlation.
  3 style       Same as 1 with style features computed from the text itself
                (contractions, greeting, pronouns and so on). No raters.
  4 embedding   People choose the draft whose sentence embedding is closer to
                their own emails, compared with other participants.
  5 context     Same as 1, pairing each draft situation with the email the
                person wrote in the same context (student, workplace,
                personal).
  6 map_before  A prior center predicted from writing by a ridge map learned
                on the other participants' learning choices, against the
                population center, on test pairs before any own choices.
  7 map_after   The same after the person's 12 learning choices.

Tests 1 to 5 compare each person with the group on each pair, so anything that
makes everyone prefer one draft cancels, and they use only differences between
participants' writing, so a shared gap such as everyone writing short emails
cancels too. Their p values come from shuffling which participant's writing
goes with which participant's choices, within survey form. Tests 6 and 7 use a
sign flip test on the 20 paired differences. All p values are one sided in the
direction that would support the hypothesis, except test 2, which has no
direction. The seven are corrected together with Holm's method.

    python exploratory/rescue.py --check      # planted and null signal checks
    python exploratory/rescue.py              # the real data
"""

import argparse
import copy
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "materials"))

from build_drafts_csv import parse, word_count  # noqa: E402
from writing_preferences.core import design, fit_map, log_loss, posterior  # noqa: E402
from writing_preferences.data import load  # noqa: E402
from writing_preferences.priors import pooled_center  # noqa: E402

FEATURES = ("length", "formality", "warmth")
STYLE = ("log_words", "log_sentence_length", "word_length", "contractions", "exclamations",
         "questions", "first_person", "second_person", "politeness", "greeting", "closing",
         "hedges", "intensifiers", "lowercase_starts", "well_wishes")

CONTRACTION = re.compile(r"^(?:[a-z]+n't|[a-z]+'(?:re|ve|ll|d|m)|(?:it|that|there|here|what|let|he|she|"
                         r"who|how|where)'s)$")
FIRST = {"i", "i'm", "i've", "i'll", "i'd", "me", "my", "mine", "myself"}
SECOND = {"you", "your", "yours", "you're", "you've", "you'll", "you'd", "yourself"}
POLITE = re.compile(r"^(?:please|thanks?|thankful|appreciat\w*|grateful|sorry|apolog\w*|kindly)$")
HEDGES = {"just", "maybe", "perhaps", "might", "could", "would", "possibly", "possible",
          "wondering", "hoping"}
INTENSIFIERS = {"so", "very", "really", "truly", "extremely", "super", "much", "absolutely",
                "deeply", "totally", "incredibly", "definitely"}
WISHES = re.compile(r"hope (?:you|this|all|your|that)|looking forward|take care|"
                    r"have a (?:great|good|nice|wonderful|lovely)|happy birthday|congrat|"
                    r"can't wait|miss you|best wishes")
FORMAL_CLOSE = re.compile(r"\b(?:sincerely|respectfully|regards|yours)\b")
CASUAL_CLOSE = re.compile(r"\b(?:best|thanks|thank you|cheers|warmly|take care|talk soon|love|see you)\b")


def _greeting(lower):
    start = lower.lstrip()
    if re.match(r"dear\b", start):
        return 3.0
    if re.match(r"(?:hi|hello|greetings|good (?:morning|afternoon|evening))\b", start):
        return 2.0
    if re.match(r"(?:hey|heya|hiya|yo|sup)\b", start):
        return 1.0
    return 0.0


def _closing(lower):
    lines = [line.strip() for line in lower.splitlines() if line.strip()]
    tail = " ".join(lines[-3:]) if len(lines) > 3 else lower[-70:]
    if FORMAL_CLOSE.search(tail):
        return 2.0
    if CASUAL_CLOSE.search(tail):
        return 1.0
    return 0.0


def counts(text):
    """Raw tallies for one text. Rates are formed after pooling a person's emails."""
    text = text.replace("’", "'").replace("‘", "'")
    lower = text.lower()
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", lower)
    starts = re.findall(r"(?:^|[.!?]\s+|\n\s*)([A-Za-z])", text)
    return {
        "words": word_count(text),
        "log_words": np.log(word_count(text)),
        "sentences": max(1, sum(1 for part in re.split(r"[.!?]+", text) if re.search(r"[A-Za-z]", part))),
        "tokens": len(tokens),
        "letters": sum(len(token.replace("'", "")) for token in tokens),
        "contractions": sum(1 for token in tokens if CONTRACTION.match(token)),
        "exclamations": text.count("!"),
        "questions": text.count("?"),
        "first_person": sum(1 for token in tokens if token in FIRST),
        "second_person": sum(1 for token in tokens if token in SECOND),
        "politeness": sum(1 for token in tokens if POLITE.match(token)),
        "hedges": sum(1 for token in tokens if token in HEDGES),
        "intensifiers": sum(1 for token in tokens if token in INTENSIFIERS),
        "well_wishes": len(WISHES.findall(lower)),
        "starts": len(starts),
        "lowercase_starts": sum(1 for letter in starts if letter.islower()),
        "greeting": _greeting(lower),
        "closing": _closing(lower),
    }


def style_vector(texts):
    """Style features of one writer from one or more texts, in the order of STYLE."""
    tallies = [counts(text) for text in texts]
    total = lambda key: sum(tally[key] for tally in tallies)
    average = lambda key: float(np.mean([tally[key] for tally in tallies]))
    rate = lambda key: 100 * total(key) / total("words")
    return np.array([
        average("log_words"),
        np.log(total("words") / total("sentences")),
        total("letters") / total("tokens"),
        rate("contractions"), rate("exclamations"), rate("questions"),
        rate("first_person"), rate("second_person"), rate("politeness"),
        average("greeting"), average("closing"),
        rate("hedges"), rate("intensifiers"),
        total("lowercase_starts") / max(1, total("starts")),
        rate("well_wishes"),
    ])


class Study:
    """Everything the tests need, aligned to the analysis tables."""

    def __init__(self, folder=ROOT / "study_data", drafts=ROOT / "materials" / "drafts.md",
                 situations=ROOT / "materials" / "situations.md", embeddings=None):
        self.folder = folder
        self.ds = ds = load(folder)
        if np.isnan(ds.labels).any():
            raise ValueError("These tests assume every participant answered every pair")
        people = list(ds.participants)
        text = {(row["pair_id"], row["side"]): row["text"] for row in parse(drafts)}
        self.draft_text = {side: [text[(pair, side)] for pair in ds.pair_ids] for side in "AB"}

        with open(Path(folder) / "writing.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.prompts = sorted({row["scenario"] for row in rows})
        self.email = {(row["participant"], row["scenario"]): row for row in rows}
        missing = [(p, s) for p in people for s in self.prompts if (p, s) not in self.email]
        if missing:
            raise ValueError(f"Missing emails: {missing}")

        with open(Path(folder) / "choices.csv", newline="") as handle:
            form = {row["participant"]: row["form"] for row in csv.DictReader(handle)}
        self.form = np.array([form[person] for person in people])

        context = dict(re.findall(r"^\| ([LTW]\d+) \| (\w+) \|", Path(situations).read_text(), re.M))
        self.pair_context = np.array([context[scenario] for scenario in ds.scenario])
        self.prompt_context = {prompt: context[prompt] for prompt in self.prompts}

        # Style features from the text itself.
        style = {side: np.array([style_vector([t]) for t in self.draft_text[side]]) for side in "AB"}
        self.style_writing = np.array([style_vector([self.email[(p, s)]["text"] for s in self.prompts])
                                       for p in people])
        both = np.concatenate([style["A"], style["B"]])
        self.style_draft_sd = both.std(axis=0)
        self.style_a, self.style_b = style["A"], style["B"]

        # The three proposal features of each single email, for the context test.
        raw = lambda row: [np.log(float(row["word_count"])),
                           (float(row["formality_r1"]) + float(row["formality_r2"])) / 2,
                           (float(row["warmth_r1"]) + float(row["warmth_r2"])) / 2]
        self.email_features = {prompt: np.array([raw(self.email[(p, prompt)]) for p in people])
                               for prompt in self.prompts}

        self.embedding = None
        if embeddings is not None and Path(embeddings).exists():
            saved = np.load(embeddings)
            drafts_at = {key: k for k, key in enumerate(saved["draft_keys"])}
            emails_at = {key: k for k, key in enumerate(saved["email_keys"])}
            a = saved["drafts"][[drafts_at[f"{pair}|A"] for pair in ds.pair_ids]]
            b = saved["drafts"][[drafts_at[f"{pair}|B"] for pair in ds.pair_ids]]
            centered = []
            for prompt in self.prompts:
                vectors = saved["emails"][[emails_at[f"{p}|{prompt}"] for p in people]]
                centered.append(vectors - vectors.mean(axis=0))    # removes the prompt's topic
            self.embedding = {"difference": a - b, "writing": np.mean(centered, axis=0)}


def permutations(groups, count, rng):
    """Shuffles of participants that keep each one inside their own survey form."""
    order = np.tile(np.arange(len(groups)), (count, 1))
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        order[:, members] = rng.permuted(np.tile(members, (count, 1)), axis=1)
    return order


def zscore(values):
    return (values - values.mean(axis=0)) / values.std(axis=0)


def residual_choices(labels):
    """Each answer minus the share of all participants who chose A on that pair."""
    return labels - labels.mean(axis=0)


def tail(observed, shuffled):
    if not np.isfinite(observed):
        raise ValueError("A test statistic is not a number; a feature probably has no variation")
    return float((1 + np.sum(shuffled >= observed - 1e-12)) / (1 + len(shuffled)))


def match_test(residual, difference, writing, order, names):
    """Mean over features of corr(person's writing level, person's lean toward that feature)."""
    lean = np.einsum("ij,jk->ik", residual, difference)
    keep = (lean.std(axis=0) > 1e-12) & (writing.std(axis=0) > 1e-12)
    lean, level = zscore(lean[:, keep]), zscore(writing[:, keep])
    n = len(level)
    r = np.einsum("ik,ik->k", level, lean) / n
    shuffled = np.einsum("pik,ik->pk", level[order], lean) / n
    return {
        "statistic": float(r.mean()),
        "p": tail(r.mean(), shuffled.mean(axis=1)),
        "features": {name: {"r": float(value), "p_uncorrected": tail(value, shuffled[:, k]),
                            "p_corrected_within_test": tail(value, shuffled.max(axis=1))}
                     for k, (name, value) in enumerate(zip(np.array(names)[keep], r))},
        "dropped_for_no_variation": [str(name) for name in np.array(names)[~keep]],
    }


def match_interval(labels, difference, writing, rng, resamples=4000):
    """Participant bootstrap interval for the statistic of match_test."""
    n = len(labels)
    draws = []
    for _ in range(resamples):
        index = rng.integers(0, n, size=n)
        lean = np.einsum("ij,jk->ik", residual_choices(labels[index]), difference)
        level = writing[index]
        keep = (lean.std(axis=0) > 1e-12) & (level.std(axis=0) > 1e-12)
        if keep.any():
            draws.append(np.mean(np.einsum("ik,ik->k", zscore(level[:, keep]), zscore(lean[:, keep])) / n))
    low, high = np.percentile(draws, [2.5, 97.5])
    return [float(low), float(high)]


def cross_test(residual, difference, writing, order):
    """Largest absolute correlation between any writing feature and any lean."""
    lean = zscore(np.einsum("ij,jk->ik", residual, difference))
    level = zscore(writing)
    n = len(level)
    r = np.einsum("ik,il->kl", level, lean) / n
    shuffled = np.abs(np.einsum("pik,il->pkl", level[order], lean) / n).max(axis=(1, 2))
    return {"statistic": float(np.abs(r).max()), "p": tail(np.abs(r).max(), shuffled),
            "correlations_writing_rows_lean_columns": r.tolist()}


def similarity_test(residual, difference, writing, order):
    """Sum over people and pairs of residual choice times (own writing . draft difference)."""
    lean = np.einsum("ij,jk->ik", residual, difference)
    pairing = np.einsum("ak,ik->ai", writing, lean)     # writer a's vector with chooser i's lean
    observed = np.trace(pairing)
    columns = np.arange(pairing.shape[1])
    shuffled = pairing[order, columns].sum(axis=1)
    return {"statistic": float(observed), "p": tail(observed, shuffled),
            "z_against_shuffles": float((observed - shuffled.mean()) / shuffled.std())}


def context_test(study, residual, order, pairs=None):
    """Test 1 with each pair matched to the email written in the same context."""
    ds = study.ds
    difference = ds.a - ds.b
    use = np.ones(len(ds.pair_ids), dtype=bool) if pairs is None else pairs
    levels, leans, names = [], [], []
    for prompt in study.prompts:
        same = use & (study.pair_context == study.prompt_context[prompt])
        if not same.any():
            continue
        levels.append(study.email_features[prompt])
        leans.append(np.einsum("ij,jk->ik", residual[:, same], difference[same]))
        names += [f"{study.prompt_context[prompt].lower()}_{feature}" for feature in FEATURES]
    level, lean = np.concatenate(levels, axis=1), np.concatenate(leans, axis=1)
    keep = (lean.std(axis=0) > 1e-12) & (level.std(axis=0) > 1e-12)    # as in match_test
    level, lean = zscore(level[:, keep]), zscore(lean[:, keep])
    n = len(level)
    r = np.einsum("ik,ik->k", level, lean) / n
    shuffled = np.einsum("pik,ik->pk", level[order], lean) / n
    return {"statistic": float(r.mean()), "p": tail(r.mean(), shuffled.mean(axis=1)),
            "features": {name: float(value) for name, value in zip(np.array(names)[keep], r)},
            "dropped_for_no_variation": [str(name) for name in np.array(names)[~keep]]}


def learned_map(ds, order=15, lambdas=(1000.0, 100.0, 30.0, 10.0, 3.0, 1.0)):
    """Test log loss with a prior center predicted from writing by a learned ridge map.

    For each evaluated person the map is fitted on the other participants only:
    their ideal points come from their 12 learning choices, and the ridge
    strength is chosen by leave one out error among them (ties to more
    shrinkage). With a zero map the center is exactly the population center.
    Columns: population before, map before, population after, map after.
    """
    n = len(ds.participants)
    learn, test = ds.learn, ds.test
    loss = np.full((n, 4), np.nan)
    strength = np.zeros(n)
    for i in range(n):
        others = np.ones(n)
        others[i] = 0
        index = np.flatnonzero(others)
        center = pooled_center(ds, others, 1.0)
        theta = np.array([fit_map(ds.a[learn], ds.b[learn], ds.labels[j, learn], center, 1.0, 1.0)
                          for j in index])
        mean, sd = ds.writing[index].mean(axis=0), ds.writing[index].std(axis=0)
        x = (ds.writing[index] - mean) / sd
        y = theta - theta.mean(axis=0)
        best = None
        for penalty in lambdas:
            inverse = np.linalg.inv(np.einsum("ij,ik->jk", x, x) + penalty * np.eye(x.shape[1]))
            coefficients = np.einsum("jk,ik,il->jl", inverse, x, y)
            leverage = np.einsum("ij,jk,ik->i", x, inverse, x)
            left_out = (y - np.einsum("ij,jl->il", x, coefficients)) / (1 - leverage)[:, None]
            score = float(np.mean(left_out ** 2))
            if best is None or score < best[0] - 1e-12:
                best = (score, penalty, coefficients)
        strength[i] = best[1]
        predicted = center + np.einsum("j,jl->l", (ds.writing[i] - mean) / sd, best[2])
        answers = ds.labels[i]
        column = 0
        for used in (np.zeros_like(learn), learn):
            for start in (center, predicted):
                fitted = posterior(ds.a[used], ds.b[used], answers[used], start, 1.0, 1.0, order)
                loss[i, column] = log_loss(fitted.predict(ds.a[test], ds.b[test]), answers[test])
                column += 1
    return loss, strength


def sign_flip(differences, rng, count=200000):
    """One sided: is the mean difference below zero more than sign flips would give?"""
    flips = rng.choice([-1.0, 1.0], size=(count, len(differences)))
    shuffled = np.einsum("pi,i->p", flips, differences) / len(differences)
    return tail(-differences.mean(), -shuffled)


def holm(p_values):
    names = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (len(names) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def run(study, labels=None, shuffles=20000, seed=329, order=15, with_map=True):
    ds = study.ds
    if labels is not None:
        ds = copy.deepcopy(ds)
        ds.labels[:] = labels
    rng = np.random.default_rng(seed)
    shuffle = permutations(study.form, shuffles, rng)
    residual = residual_choices(ds.labels)
    proposal = ds.a - ds.b
    style = (study.style_a - study.style_b) / np.where(study.style_draft_sd > 0, study.style_draft_sd, 1)
    report = {}
    for label, pairs in (("all", np.ones(len(ds.pair_ids), dtype=bool)), ("learning", ds.learn),
                         ("test", ds.test)):
        part = residual[:, pairs]
        tests = {
            "1_match3": match_test(part, proposal[pairs], ds.writing, shuffle, FEATURES),
            "2_cross3": cross_test(part, proposal[pairs], ds.writing, shuffle),
            "3_style": match_test(part, style[pairs], study.style_writing, shuffle, STYLE),
            "5_context": context_test(study, residual, shuffle, pairs),
        }
        if study.embedding is not None:
            tests["4_embedding"] = similarity_test(part, study.embedding["difference"][pairs],
                                                   study.embedding["writing"], shuffle)
        report[label] = tests
    if with_map:
        loss, strength = learned_map(ds, order)
        for name, (new, old) in (("6_map_before", (1, 0)), ("7_map_after", (3, 2))):
            difference = loss[:, new] - loss[:, old]
            draws = rng.integers(0, len(difference), size=(10000, len(difference)))
            low, high = np.percentile(difference[draws].mean(axis=1), [2.5, 97.5])
            report["all"][name] = {
                "statistic": float(difference.mean()), "p": sign_flip(difference, rng),
                "interval": [float(low), float(high)],
                "log_loss": {"population": float(loss[:, old].mean()), "learned_map": float(loss[:, new].mean())},
                "participants_predicted_better": int((difference < 0).sum()),
                "ridge_strengths_chosen": sorted(set(strength.tolist())),
            }
    # A separate generator, so adding this interval leaves every other number as it was.
    report["all"]["1_match3"]["interval"] = match_interval(ds.labels, proposal, ds.writing,
                                                           np.random.default_rng(seed + 1))
    report["data"] = {"folder": Path(study.folder).name, "participants": len(ds.participants),
                      "synthetic": bool(ds.info["synthetic"])}
    family = {name: test["p"] for name, test in report["all"].items()}
    report["holm_adjusted_p"] = holm(family)
    report["family_size"] = len(family)
    return report


def check(study, simulations=300, shuffles=2000, seed=1):
    """Do the tests stay quiet with no link, and speak up when one is planted?"""
    ds = study.ds
    rng = np.random.default_rng(seed)
    n, pairs = ds.labels.shape
    difference, offset = design(ds.a, ds.b)
    relative = ds.writing - ds.writing.mean(axis=0)
    population = np.array([0.3, -0.2, 0.3])
    shuffle = permutations(study.form, shuffles, rng)
    proposal = ds.a - ds.b
    style = (study.style_a - study.style_b) / np.where(study.style_draft_sd > 0, study.style_draft_sd, 1)

    def linear_score(writing, draft_difference):
        score = np.einsum("ik,jk->ij", zscore(writing), draft_difference)
        return score / score.std()

    generators = {
        "no link": lambda: population + 0.8 * rng.normal(size=(n, 3)),
        "preference equals relative writing": lambda: population + relative + 0.5 * rng.normal(size=(n, 3)),
        "half of that": lambda: population + 0.5 * relative + 0.7 * rng.normal(size=(n, 3)),
    }
    print(f"{simulations} simulated studies each; share with p < 0.05. Every study also has a "
          "shared per pair quality effect.")
    for name, draw in generators.items():
        hits = {"1_match3": 0, "2_cross3": 0}
        for _ in range(simulations):
            theta = draw()
            logits = np.einsum("jk,ik->ij", difference, theta) + offset + rng.normal(size=pairs)
            labels = (rng.random((n, pairs)) < 1 / (1 + np.exp(-logits))).astype(float)
            residual = residual_choices(labels)
            hits["1_match3"] += match_test(residual, proposal, ds.writing, shuffle, FEATURES)["p"] < 0.05
            hits["2_cross3"] += cross_test(residual, proposal, ds.writing, shuffle)["p"] < 0.05
        print(f"  ideal point model, {name:36s} match3 {hits['1_match3'] / simulations:.2f}   "
              f"cross3 {hits['2_cross3'] / simulations:.2f}")

    scores = {"3_style": linear_score(study.style_writing[:, study.style_writing.std(axis=0) > 0],
                                      style[:, study.style_writing.std(axis=0) > 0])}
    if study.embedding is not None:
        scores["4_embedding"] = linear_score(study.embedding["writing"], study.embedding["difference"])
    for name, score in scores.items():
        for strength in (0.0, 0.5, 1.0):
            hits = 0
            for _ in range(simulations):
                logits = strength * score + rng.normal(size=pairs)
                labels = (rng.random((n, pairs)) < 1 / (1 + np.exp(-logits))).astype(float)
                residual = residual_choices(labels)
                if name == "3_style":
                    hits += match_test(residual, style, study.style_writing, shuffle, STYLE)["p"] < 0.05
                else:
                    hits += similarity_test(residual, study.embedding["difference"],
                                            study.embedding["writing"], shuffle)["p"] < 0.05
            print(f"  {name}, planted pull toward own style of strength {strength:.1f}:  {hits / simulations:.2f}")

    print("Learned map on simulated studies (mean test log loss change, negative is better):")
    for name in ("no link", "preference equals relative writing"):
        before, after = [], []
        for _ in range(12):
            theta = generators[name]()
            logits = np.einsum("jk,ik->ij", difference, theta) + offset
            fake = copy.deepcopy(ds)
            fake.labels[:] = (rng.random((n, pairs)) < 1 / (1 + np.exp(-logits))).astype(float)
            loss, _ = learned_map(fake, order=9)
            before.append(np.mean(loss[:, 1] - loss[:, 0]))
            after.append(np.mean(loss[:, 3] - loss[:, 2]))
        print(f"  {name:36s} before {np.mean(before):+.3f}   after {np.mean(after):+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "study_data")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "results" / "embeddings.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "exploratory_rescue.json")
    parser.add_argument("--shuffles", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=329)
    parser.add_argument("--check", action="store_true", help="run the planted and null signal checks only")
    args = parser.parse_args()

    try:
        study = Study(args.data, embeddings=args.embeddings)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Cannot load {args.data}: {error}")
    if study.embedding is None:
        print("No embeddings file found, so test 4 is skipped.")
    if args.check:
        check(study)
        return
    report = run(study, shuffles=args.shuffles, seed=args.seed)
    report["note"] = "Exploratory, run after the primary analysis was seen. See exploratory/rescue.py."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")

    adjusted = report["holm_adjusted_p"]
    print(f"{'test':14s} {'statistic':>10s} {'p':>8s} {'Holm p':>8s}   learning pairs   test pairs")
    for name, test in sorted(report["all"].items()):
        split = "   ".join(f"{report[part][name]['statistic']:+10.3f} (p {report[part][name]['p']:.3f})"
                           if name in report[part] else " " * 21 for part in ("learning", "test"))
        print(f"{name:14s} {test['statistic']:+10.3f} {test['p']:8.4f} {adjusted[name]:8.4f}   {split}")
    low, high = report["all"]["1_match3"]["interval"]
    print(f"1_match3 participant bootstrap interval: [{low:+.3f}, {high:+.3f}]")
    for name in ("1_match3", "3_style"):
        print(f"\n{name} by feature (r, one sided p, p corrected within the test):")
        for feature, values in report["all"][name]["features"].items():
            print(f"  {feature:20s} {values['r']:+.2f}   {values['p_uncorrected']:.3f}   "
                  f"{values['p_corrected_within_test']:.3f}")
        if report["all"][name]["dropped_for_no_variation"]:
            print(f"  dropped: {report['all'][name]['dropped_for_no_variation']}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
