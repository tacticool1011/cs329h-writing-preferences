"""Choose the intended style of all 64 drafts.

Each draft has a target level for length (short, medium, long), formality
(1, 3, 5) and warmth (1, 3, 5), so there are 27 style combinations. A random
search picks targets that

- cover every combination, in the learning and test sets separately as far as
  their size allows,
- keep the three features uncorrelated across drafts and use each level about
  equally often,
- change one, two or three features within a pair, always by at least one
  full level, with two feature changes going in the same and in opposite
  directions,
- put the higher level on side A about half the time.

Run with a fixed seed so the design can be regenerated:

    python materials/design_pairs.py --seed 1

The printed summary and tables are what materials/design.md contains.
"""

import argparse
from itertools import product

import numpy as np

FEATURES = ("length", "formality", "warmth")
LENGTH_LABELS = ("S", "M", "L")
RATING_LABELS = ("1", "3", "5")

# Situations and how many features each of their pairs changes.
LEARNING = {"L1": 3, "L2": 3, "L3": 3, "L4": 3}
TEST = {"T1": 4, "T2": 4, "T3": 4, "T4": 4, "T5": 4}
# Pair types per set: number of features changed.
LEARNING_TYPES = [1] * 6 + [2] * 4 + [3] * 2
TEST_TYPES = [1] * 6 + [2] * 8 + [3] * 6


def random_pair(rng, kind, single=None):
    changed = [single] if kind == 1 else list(rng.choice(3, size=kind, replace=False))
    a = rng.integers(0, 3, 3)
    b = a.copy()
    for f in changed:
        a[f], b[f] = rng.choice(3, size=2, replace=False)
    return a, b


def random_pairs(rng, types):
    """Single feature pairs rotate through the three features equally."""
    singles = list(rng.permutation(np.repeat(np.arange(3), types.count(1) // 3)))
    return [random_pair(rng, kind, singles.pop() if kind == 1 else None) for kind in types]


def changed_single(a, b):
    return int(np.flatnonzero(a - b)[0])


def assign_situations(rng, types, situations):
    """Shuffle pair types so every situation has a single and a multi feature pair."""
    while True:
        order = list(rng.permutation(types))
        groups, start = [], 0
        for count in situations.values():
            groups.append(order[start:start + count])
            start += count
        if all(1 in g and any(t > 1 for t in g) for g in groups):
            return order


def score(pairs):
    drafts = np.array([d for pair in pairs for d in pair])
    combos = len({tuple(d) for d in drafts})
    possible = min(27, len(drafts))
    correlation = np.corrcoef(drafts.T)
    off_diagonal = np.abs(correlation[np.triu_indices(3, 1)]).sum()
    balance = sum(np.abs(np.bincount(drafts[:, f], minlength=3) - len(drafts) / 3).sum()
                  for f in range(3)) / len(drafts)
    a_higher, changed = 0, 0
    same, opposite = 0, 0
    for a, b in pairs:
        diff = a - b
        moved = np.flatnonzero(diff)
        a_higher += (diff[moved] > 0).sum()
        changed += len(moved)
        if len(moved) == 2:
            if np.sign(diff[moved[0]]) == np.sign(diff[moved[1]]):
                same += 1
            else:
                opposite += 1
    side = abs(a_higher / changed - 0.5)
    direction = abs(same - opposite)
    return (2.0 * (possible - combos) + 3.0 * off_diagonal + 6.0 * balance
            + 4.0 * side + 0.5 * direction)


def search(seed, iterations, restarts=8):
    """Local search: redraw one pair at a time and keep the change if the design improves."""
    rng = np.random.default_rng(seed)

    def total(learning, test):
        return score(learning) + score(test) + 0.5 * score(learning + test)

    best = None
    for _ in range(restarts):
        learning_types = [int(t) for t in assign_situations(rng, LEARNING_TYPES, LEARNING)]
        test_types = [int(t) for t in assign_situations(rng, TEST_TYPES, TEST)]
        learning = random_pairs(rng, learning_types)
        test = random_pairs(rng, test_types)
        current = total(learning, test)
        for _ in range(iterations):
            pairs, types = (learning, learning_types) if rng.random() < 0.5 else (test, test_types)
            k = int(rng.integers(len(pairs)))
            kind = types[k]
            single = changed_single(*pairs[k]) if kind == 1 else None
            old = pairs[k]
            pairs[k] = random_pair(rng, kind, single)
            candidate = total(learning, test)
            if candidate <= current:
                current = candidate
            else:
                pairs[k] = old
        if best is None or current < best[0]:
            best = (current, [p for p in learning], [p for p in test])
    return best


def label(draft):
    return (f"{LENGTH_LABELS[draft[0]]}, formality {RATING_LABELS[draft[1]]}, "
            f"warmth {RATING_LABELS[draft[2]]}")


def changes(a, b):
    moved = [FEATURES[f] for f in np.flatnonzero(a - b)]
    if len(moved) == 2:
        diff = (a - b)[np.flatnonzero(a - b)]
        moved = [" and ".join(moved) + (" together" if diff[0] * diff[1] > 0 else " opposed")]
    return ", ".join(moved).capitalize()


def summary(name, pairs):
    drafts = np.array([d for pair in pairs for d in pair])
    correlation = np.corrcoef(drafts.T)
    counts = {FEATURES[f]: np.bincount(drafts[:, f], minlength=3).tolist() for f in range(3)}
    combos = len({tuple(d) for d in drafts})
    moves = [(a - b)[np.flatnonzero(a - b)] for a, b in pairs]
    a_higher = sum(int((m > 0).sum()) for m in moves) / sum(len(m) for m in moves)
    same = sum(1 for m in moves if len(m) == 2 and m[0] * m[1] > 0)
    opposed = sum(1 for m in moves if len(m) == 2 and m[0] * m[1] < 0)
    kinds = [sum(1 for m in moves if len(m) == k) for k in (1, 2, 3)]
    lines = [f"- {name}: {kinds[0]} pairs change one feature, {kinds[1]} change two "
             f"({same} together, {opposed} opposed), {kinds[2]} change all three. "
             f"Side A has the higher level in {a_higher:.0%} of feature changes. "
             f"{len(drafts)} drafts cover {combos} of 27 combinations. Level counts "
             f"(low, mid, high): " + "; ".join(f"{k} {v}" for k, v in counts.items())
             + ". Feature correlations: "
             + ", ".join(f"{FEATURES[i]}/{FEATURES[j]} {correlation[i, j]:+.2f}"
                         for i, j in ((0, 1), (0, 2), (1, 2))) + "."]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4000)
    args = parser.parse_args()
    _, learning, test = search(args.seed, args.iterations)
    out = [f"Generated by `materials/design_pairs.py --seed {args.seed} "
           f"--iterations {args.iterations}`.", ""]
    out += summary("Learning", learning) + summary("Test", test) + summary("All", learning + test)
    number = 1
    for title, pairs, situations in (("Learning pairs", learning, LEARNING),
                                     ("Test pairs", test, TEST)):
        out += ["", f"## {title}", "", "| Pair | Situation | Changes | Draft A | Draft B |",
                "|---|---|---|---|---|"]
        names = [s for s, count in situations.items() for _ in range(count)]
        for situation, (a, b) in zip(names, pairs):
            out.append(f"| {number} | {situation} | {changes(a, b)} | {label(a)} | {label(b)} |")
            number += 1
    print("\n".join(out))


if __name__ == "__main__":
    main()
