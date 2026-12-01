"""Speaker split and clip selection for Common Voice (deterministic, --seed).

Per group (from data/cv/metadata/speakers.csv, written by cv_metadata.py):
  1. reserve the FEW_SPK speakers with the most clips for the few-speakers
     control (so the random eval draw can't take them)
  2. test / val: random speakers among the rest with >= MIN_EVAL_CLIPS clips;
     at most TEST_CLIPS / VAL_CLIPS random clips each
  3. main train: up to MAIN_SPK random remaining speakers, at most MAIN_CLIPS
     random clips each
  4. few train: the reserved speakers, with clips capped so the group's
     training hours match main train where they can

Writes to data/cv/metadata/:
  split.json      main train + shared val/test
  split_few.json  few-speakers train + the same val/test
  split_matched.json (only if few can't reach main's hours in some group):
                  main train trimmed, group by group, to few's hours
  clips.txt       every selected clip (input to cv_extract.py clips)
Each split has train/val/test speaker lists, "group" (speaker -> group) and
"clips" (speaker -> [[file, sentence], ...]).

Example:
  python src/cv_split.py
"""

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from cv_metadata import META_IN, OUT, durations, read_tsv

FEW_SPK = 9
TEST_SPK, VAL_SPK = 20, 10
MIN_EVAL_CLIPS = 10
TEST_CLIPS, VAL_CLIPS = 30, 20
MAIN_SPK, MAIN_CLIPS = 120, 15


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=445)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(OUT / "speakers.csv", newline="", encoding="utf-8") as f:
        spk = {r["speaker"]: r for r in csv.DictReader(f)}
    clips = defaultdict(list)
    for r in read_tsv(META_IN / "validated.tsv"):
        if r["client_id"] in spk:
            clips[r["client_id"]].append((r["path"], " ".join(r["sentence"].split())))
    for s in clips:
        clips[s].sort()
    dur = durations()

    def pick(s, k):
        c = clips[s]
        return sorted(rng.sample(c, k)) if len(c) > k else list(c)

    def hours(sel):
        return sum(dur.get(p, 0.0) for cs in sel.values() for p, _ in cs) / 3600

    by_group = defaultdict(list)
    for s, r in sorted(spk.items()):
        by_group[r["group"]].append(s)

    test, val, main_tr, few_tr = {}, {}, {}, {}
    for g in sorted(by_group):
        ss = sorted(by_group[g], key=lambda s: (-len(clips[s]), s))
        reserved, rest = ss[:FEW_SPK], sorted(ss[FEW_SPK:])
        rng.shuffle(rest)
        eligible = [s for s in rest if len(clips[s]) >= MIN_EVAL_CLIPS]
        for s in eligible[:TEST_SPK]:
            test[s] = pick(s, TEST_CLIPS)
        for s in eligible[TEST_SPK:TEST_SPK + VAL_SPK]:
            val[s] = pick(s, VAL_CLIPS)
        left = [s for s in rest if s not in test and s not in val]
        for s in left[:MAIN_SPK]:
            main_tr[s] = pick(s, MAIN_CLIPS)
        # few: same number of training clips as main in this group, spread over the reserved speakers
        target = sum(len(main_tr[s]) for s in left[:MAIN_SPK])
        per = math.ceil(target / FEW_SPK)
        for s in reserved:
            few_tr[s] = pick(s, per)
        extra = sum(len(few_tr[s]) for s in reserved) - target
        for s in sorted(reserved, key=lambda s: -len(few_tr[s])):  # trim any overshoot
            if extra <= 0:
                break
            k = min(extra, len(few_tr[s]) - 1)
            few_tr[s] = sorted(rng.sample(few_tr[s], len(few_tr[s]) - k))
            extra -= k

    group = {s: spk[s]["group"] for s in spk}

    # matched: trim main train per group to few's clip count where few fell short
    matched, short = {}, []
    for g in sorted(by_group):
        m = [s for s in main_tr if group[s] == g]
        n_main = sum(len(main_tr[s]) for s in m)
        n_few = sum(len(few_tr[s]) for s in few_tr if group[s] == g)
        if n_few >= n_main:
            matched.update({s: main_tr[s] for s in m})
            continue
        short.append(g)
        pool = sorted((s, c) for s in m for c in main_tr[s])
        keep = set(rng.sample(range(len(pool)), n_few))
        for i, (s, c) in enumerate(pool):
            if i in keep:
                matched.setdefault(s, []).append(c)

    def write(name, train):
        sel = {**train, **val, **test}
        out = {"seed": args.seed, "train": sorted(train), "val": sorted(val), "test": sorted(test),
               "group": {s: group[s] for s in sorted(sel)},
               "clips": {s: [list(c) for c in cs] for s, cs in sorted(sel.items())}}
        (OUT / name).write_text(json.dumps(out) + "\n", encoding="utf-8")

    write("split.json", main_tr)
    write("split_few.json", few_tr)
    if short:
        write("split_matched.json", matched)
    every = sorted({p for d in (main_tr, few_tr, val, test) for cs in d.values() for p, _ in cs})
    (OUT / "clips.txt").write_text("\n".join(every) + "\n", encoding="utf-8")

    def row(sel, g):
        ss = [s for s in sel if group[s] == g]
        return f"{len(ss):>4} spk {sum(len(sel[s]) for s in ss):>5} clips {hours({s: sel[s] for s in ss}):>5.2f} h"

    print(f"{'group':<20}{'main train':>28}{'few train':>28}{'val':>28}{'test':>28}")
    for g in sorted(by_group, key=lambda g: -len(by_group[g])):
        print(f"{g:<20}{row(main_tr, g):>28}{row(few_tr, g):>28}{row(val, g):>28}{row(test, g):>28}")
    print(f"{'TOTAL':<20}{f'{len(main_tr)} spk {hours(main_tr):.1f} h':>28}{f'{len(few_tr)} spk {hours(few_tr):.1f} h':>28}"
          f"{f'{len(val)} spk {hours(val):.1f} h':>28}{f'{len(test)} spk {hours(test):.1f} h':>28}")
    if short:
        print(f"\nfew train fell short of main in: {', '.join(short)}; wrote split_matched.json "
              f"(main trimmed to few: {len(matched)} spk, {hours(matched):.1f} h)")
    assert not (set(test) & set(val)) and not (set(test) | set(val)) & (set(main_tr) | set(few_tr))
    print(f"wrote split.json, split_few.json{', split_matched.json' if short else ''}, clips.txt ({len(every)} clips) to {OUT}")


if __name__ == "__main__":
    main()
