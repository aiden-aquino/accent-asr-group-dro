"""Build a per-speaker metadata table for EdAcc.

Streams only the text/label columns of both Hugging Face splits (validation
and test), so no audio is downloaded. Writes one row per speaker:

  speaker, hf_split, l1, accent, raw_accent, gender, n_utts, n_words, est_minutes

est_minutes is estimated from word counts (WORDS_PER_MINUTE), because the
audio isn't read. Exact durations can be computed later on the GPU machine.

Example:
  python src/build_metadata.py --out metadata/speakers.csv
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

DATASET = "edinburghcstr/edacc"
HF_SPLITS = ["validation", "test"]
LABEL_COLS = ["l1", "accent", "raw_accent", "gender"]
WORDS_PER_MINUTE = 150  # rough conversational speaking rate


def collect(splits):
    from datasets import load_dataset

    spk = {}
    for split in splits:
        ds = load_dataset(DATASET, split=split, streaming=True,
                          columns=["speaker", "text"] + LABEL_COLS)
        n = 0
        for ex in ds:
            n += 1
            s = ex["speaker"]
            labels = {c: (ex.get(c) or "").strip() for c in LABEL_COLS}
            if s not in spk:
                spk[s] = {"speaker": s, "hf_split": split, **labels,
                          "n_utts": 0, "n_words": 0}
            row = spk[s]
            if row["hf_split"] != split:
                print(f"warning: {s} appears in both HF splits", file=sys.stderr)
            for c in LABEL_COLS:
                if row[c] != labels[c]:
                    print(f"warning: {s} has conflicting {c}: "
                          f"{row[c]!r} vs {labels[c]!r}", file=sys.stderr)
            row["n_utts"] += 1
            row["n_words"] += len((ex.get("text") or "").split())
        print(f"{split}: {n} utterances", file=sys.stderr)
    for row in spk.values():
        row["est_minutes"] = round(row["n_words"] / WORDS_PER_MINUTE, 2)
    return sorted(spk.values(), key=lambda r: r["speaker"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="metadata/speakers.csv")
    args = ap.parse_args()

    rows = collect(HF_SPLITS)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["speaker", "hf_split"] + LABEL_COLS + ["n_utts", "n_words",
                                                      "est_minutes"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    utts = sum(r["n_utts"] for r in rows)
    hours = sum(r["est_minutes"] for r in rows) / 60
    print(f"Wrote {out}: {len(rows)} speakers, {utts} utterances, "
          f"~{hours:.1f} h (estimated)")


if __name__ == "__main__":
    main()
