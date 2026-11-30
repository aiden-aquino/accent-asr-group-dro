"""Make the speaker-level train/val/test split for EdAcc.

Reads metadata/speakers.csv (from build_metadata.py) and
metadata/label_groups.json, assigns every speaker a true-label group, and
splits speakers ~70/15/15 within each group, so that:
  - no speaker is in more than one split
  - every group has at least 1 val and 1 test speaker
  - sexes alternate within each group's val/test picks, and the starting
    sex alternates across groups, to keep val/test roughly sex-balanced
  - speakers with fewer than --min-eval-utts utterances stay in train

The result is deterministic for a given --seed. Writes metadata/split.json.

Example:
  python src/make_split.py
"""

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

VAL_FRAC = 0.15
TEST_FRAC = 0.15
SPLITS = ["train", "val", "test"]


def load_speakers(csv_path, groups_path):
    mapping = json.loads(Path(groups_path).read_text(encoding="utf-8"))
    clean, groups = mapping["clean"], mapping["groups"]
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = set()
    for r in rows:
        r["l1_clean"] = clean.get(r["l1"], r["l1"])
        r["group"] = groups.get(r["l1_clean"])
        if r["group"] is None:
            missing.add(r["l1_clean"])
        r["est_minutes"] = float(r["est_minutes"])
    if missing:
        sys.exit(f"L1 labels with no group in {groups_path}: {sorted(missing)}")
    return rows


def interleave_by_sex(speakers, rng, female_first):
    by_sex = {"female": [], "male": [], "other": []}
    for s in speakers:
        by_sex[s["gender"] if s["gender"] in ("female", "male") else "other"].append(s)
    for lst in by_sex.values():
        lst.sort(key=lambda s: s["speaker"])
        rng.shuffle(lst)
    a, b = ((by_sex["female"], by_sex["male"]) if female_first
            else (by_sex["male"], by_sex["female"]))
    out = []
    for i in range(max(len(a), len(b))):
        out += a[i:i + 1] + b[i:i + 1]
    return out + by_sex["other"]


def split(rows, seed, min_eval_utts):
    rng = random.Random(seed)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)

    assign = {}
    for i, g in enumerate(sorted(by_group)):
        order = interleave_by_sex(by_group[g], rng, female_first=(i % 2 == 0))
        # Speakers with very few utterances go to train only: a group's
        # val/test WER shouldn't rest on a handful of sentences.
        order = ([s for s in order if int(s["n_utts"]) >= min_eval_utts] +
                 [s for s in order if int(s["n_utts"]) < min_eval_utts])
        n = len(order)
        n_test = max(1, int(n * TEST_FRAC + 0.5))
        n_val = max(1, int(n * VAL_FRAC + 0.5))
        if n - n_test - n_val < 1:
            sys.exit(f"group {g!r} has too few speakers ({n}) to split")
        for j, s in enumerate(order):
            assign[s["speaker"]] = ("test" if j < n_test else
                                    "val" if j < n_test + n_val else "train")
    return assign


def print_table(rows, assign):
    stats = defaultdict(lambda: {k: [0, 0.0, 0, 0] for k in SPLITS})
    for r in rows:
        st = stats[r["group"]][assign[r["speaker"]]]
        st[0] += 1
        st[1] += r["est_minutes"] / 60
        st[2] += r["gender"] == "female"
        st[3] += r["gender"] == "male"
    head = "".join(f"{k + ' spk (h, F/M)':>24}" for k in SPLITS)
    print(f"{'group':<30}{head}")
    totals = {k: [0, 0.0, 0, 0] for k in SPLITS}
    for g in sorted(stats, key=lambda g: -sum(v[0] for v in stats[g].values())):
        cells = ""
        for k in SPLITS:
            n, h, f, m = stats[g][k]
            cells += f"{f'{n} ({h:.1f}, {f}/{m})':>24}"
            totals[k] = [a + b for a, b in zip(totals[k], stats[g][k])]
        print(f"{g:<30}{cells}")
    cells = "".join(f"{f'{n} ({h:.1f}, {f}/{m})':>24}"
                    for n, h, f, m in (totals[k] for k in SPLITS))
    print(f"{'TOTAL':<30}{cells}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speakers", default="metadata/speakers.csv")
    ap.add_argument("--groups", default="metadata/label_groups.json")
    ap.add_argument("--out", default="metadata/split.json")
    ap.add_argument("--seed", type=int, default=445)
    ap.add_argument("--min-eval-utts", type=int, default=20,
                    help="speakers with fewer utterances are kept in train")
    args = ap.parse_args()

    rows = load_speakers(args.speakers, args.groups)
    assign = split(rows, args.seed, args.min_eval_utts)

    out = {
        "seed": args.seed,
        "min_eval_utts": args.min_eval_utts,
        **{k: sorted(s for s, v in assign.items() if v == k) for k in SPLITS},
        "group": {r["speaker"]: r["group"] for r in sorted(rows, key=lambda r: r["speaker"])},
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print_table(rows, assign)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
