"""Sentence embeddings of every draft and participant email, computed locally.

Exploratory. Uses the all-MiniLM-L6-v2 model from the local Hugging Face cache
with network access switched off, so no participant text leaves this machine.
Needs the sentence-transformers package, which the main analysis does not.

    HF_HUB_OFFLINE=1 python exploratory/embed.py --output results/embeddings.npz
"""

import argparse
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "materials"))
from build_drafts_csv import parse  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafts", type=Path, default=ROOT / "materials" / "drafts.md")
    parser.add_argument("--writing", type=Path, default=ROOT / "study_data" / "writing.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "embeddings.npz")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("This script needs the sentence-transformers package: "
                 "pip install -r requirements-optional.txt")
    try:
        model = SentenceTransformer(args.model)
    except OSError:
        sys.exit(f"{args.model} is not in the local Hugging Face cache. Download it once by "
                 "running this command with HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 in front. "
                 "That only fetches the model; the emails are still embedded on this machine.")

    drafts = parse(args.drafts)
    with open(args.writing, newline="") as handle:
        emails = list(csv.DictReader(handle))
    encode = lambda texts: np.asarray(model.encode(texts, normalize_embeddings=True), dtype=float)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output,
             draft_keys=np.array([f"{row['pair_id']}|{row['side']}" for row in drafts]),
             drafts=encode([row["text"] for row in drafts]),
             email_keys=np.array([f"{row['participant']}|{row['scenario']}" for row in emails]),
             emails=encode([row["text"] for row in emails]),
             model=np.array(args.model))
    print(f"Embedded {len(drafts)} drafts and {len(emails)} emails into {args.output}")


if __name__ == "__main__":
    main()
