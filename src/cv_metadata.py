"""Common Voice English speaker table for the 14 English-variety groups.

Reads data/cv/meta/validated.tsv and clip_durations.tsv (from cv_extract.py
meta) and writes data/cv/metadata/speakers.csv: one row per speaker whose
self-reported accent is exactly one of the 14 varieties below (speakers who
gave several accents, or none, are left out).

Common Voice may not be re-shared and speakers may not be identified, so
everything here stays in data/ (gitignored); only this code is committed.

Example:
  python src/cv_metadata.py
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META_IN = ROOT / "data" / "cv" / "meta"
OUT = ROOT / "data" / "cv" / "metadata"

# Self-reported accent label -> group name (labels as they appear in CV 27.0).
GROUPS = {
    "United States English": "United States",
    "England English": "England",
    "India and South Asia (India, Pakistan, Sri Lanka)": "India & South Asia",
    "Canadian English": "Canada",
    "Australian English": "Australia",
    "Southern African (South Africa, Zimbabwe, Namibia)": "Southern Africa",
    "Irish English": "Ireland",
    "Scottish English": "Scotland",
    "New Zealand English": "New Zealand",
    "Hong Kong English": "Hong Kong",
    "Filipino": "Philippines",
    "Malaysian English": "Malaysia",
    "Singaporean English": "Singapore",
    "Welsh English": "Wales",
}


def read_tsv(path):
    csv.field_size_limit(10 ** 9)
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)


def durations():
    return {r["clip"]: int(r["duration[ms]"]) / 1000 for r in read_tsv(META_IN / "clip_durations.tsv")}


def sex(g):
    return "female" if g.startswith("female") else "male" if g.startswith("male") else "other"


def main():
    dur = durations()
    accents, genders = defaultdict(set), defaultdict(Counter)
    n, secs = Counter(), Counter()
    for r in read_tsv(META_IN / "validated.tsv"):
        s = r["client_id"]
        n[s] += 1
        secs[s] += dur.get(r["path"], 0.0)
        if r["accents"]:
            accents[s].add(r["accents"])
        if r["gender"]:
            genders[s][sex(r["gender"])] += 1

    rows = []
    for s, a in accents.items():
        if len(a) != 1 or next(iter(a)) not in GROUPS:
            continue
        label = next(iter(a))
        g = genders[s].most_common(1)[0][0] if genders[s] else "other"
        rows.append({"speaker": s, "accent": label, "group": GROUPS[label], "gender": g,
                     "n_clips": n[s], "minutes": round(secs[s] / 60, 2)})
    rows.sort(key=lambda r: r["speaker"])

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "speakers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "label_groups.json").write_text(json.dumps({"groups": GROUPS}, indent=2) + "\n", encoding="utf-8")

    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    print(f"{'group':<22}{'spk':>6}{'>=10 clips':>12}{'F/M/other':>14}{'hours':>8}")
    for g, rs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        c = Counter(r["gender"] for r in rs)
        fmo = f"{c['female']}/{c['male']}/{c['other']}"
        print(f"{g:<22}{len(rs):>6}{sum(r['n_clips'] >= 10 for r in rs):>12}{fmo:>14}"
              f"{sum(r['minutes'] for r in rs) / 60:>8.1f}")
    print(f"\nwrote {OUT / 'speakers.csv'} ({len(rows)} speakers)")


if __name__ == "__main__":
    main()
