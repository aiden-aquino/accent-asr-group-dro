"""Figures and tables for the checkpoint report / poster.

  fig_group_wer.png   per-group WER (true groups) for each run, with 95% CIs
  fig_clusters.png    k-means clusters vs. true groups (train speakers),
                      with each cluster's F/M split
  summary.md          overall / macro / worst-group WER table (also printed)

Reads outputs/<run>_<split>.json from evaluate.py and
metadata/groups_cluster.json from cluster.py; missing inputs are skipped.

Example:
  python src/make_figures.py --runs zeroshot erm_seed0 dro_true_seed0 \
      --labels "Zero-shot" "ERM" "Group DRO (true)"
"""

import argparse
import csv
import json
from collections import Counter

import numpy as np

import edacc_data as ed

# Categorical slots 1-3 of the dataviz reference palette (validated all-pairs,
# light mode). Fixed order: a run keeps its color whichever runs are shown.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def style(plt):
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def load_runs(runs, labels, split):
    out = []
    for i, (run, label) in enumerate(zip(runs, labels)):
        p = ed.ROOT / "outputs" / f"{run}_{split}.json"
        if not p.exists():
            print(f"skip {run}: {p.relative_to(ed.ROOT)} not found")
            continue
        out.append((label, SERIES[i], json.loads(p.read_text(encoding="utf-8"))))
    return out


def fig_group_wer(plt, results, path):
    groups = sorted(results[0][2]["by_group"],
                    key=lambda g: results[0][2]["by_group"][g]["wer"])
    n = len(results)
    h = 0.8 / n
    fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(groups) + 1.2))
    y = np.arange(len(groups))
    for i, (label, color, res) in enumerate(results):
        bg = res["by_group"]
        w = np.array([100 * bg[g]["wer"] for g in groups])
        lo = np.array([100 * bg[g].get("ci95", [bg[g]["wer"]] * 2)[0] for g in groups])
        hi = np.array([100 * bg[g].get("ci95", [bg[g]["wer"]] * 2)[1] for g in groups])
        pos = y + ((n - 1) / 2 - i) * h  # first run on top, matching the legend
        ax.barh(pos, w, height=h - 0.04, color=color, label=label, zorder=2)
        ax.errorbar(w, pos, xerr=[w - lo, hi - w], fmt="none", ecolor=TEXT2,
                    elinewidth=0.8, capsize=0, zorder=3)
    spk = results[0][2]["by_group"]
    ax.set_yticks(y, [f"{g} ({spk[g]['speakers']})" for g in groups])
    ax.set_xlabel("WER (%), 95% speaker-bootstrap CI")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Word error rate by true group (test speakers in parentheses)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ed.ROOT)}")


def fig_clusters(plt, path):
    p = ed.ROOT / "metadata" / "groups_cluster.json"
    if not p.exists():
        print("skip clusters: metadata/groups_cluster.json not found (run cluster.py)")
        return
    clus = json.loads(p.read_text(encoding="utf-8"))
    split = ed.load_split()
    with open(ed.ROOT / "metadata" / "speakers.csv", newline="", encoding="utf-8") as f:
        sex = {r["speaker"]: r["gender"] for r in csv.DictReader(f)}
    train = [s for s in split["train"] if s in clus["group"]]
    groups = sorted({split["group"][s] for s in train})
    cl = sorted({clus["group"][s] for s in train}, key=lambda c: int(c[1:]))
    M = np.zeros((len(groups), len(cl)), dtype=int)
    for s in train:
        M[groups.index(split["group"][s]), cl.index(clus["group"][s])] += 1

    fig, ax = plt.subplots(figsize=(0.45 * len(cl) + 3.2, 0.38 * len(groups) + 1.6))
    bins = np.digitize(M, [1, 2, 3, 4, 6, 8, 11])
    from matplotlib.colors import ListedColormap
    ax.imshow(bins, cmap=ListedColormap(SEQ), vmin=0, vmax=len(SEQ) - 1, aspect="auto")
    for i in range(len(groups)):
        for j in range(len(cl)):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=8,
                        color="white" if bins[i, j] >= 5 else TEXT)
    fm = [Counter(sex[s] for s in train if clus["group"][s] == c) for c in cl]
    ax.set_xticks(range(len(cl)), [f"{c}\n{x['female']}F/{x['male']}M" for c, x in zip(cl, fm)],
                  fontsize=7)
    ax.set_yticks(range(len(groups)), groups)
    ax.set_xticks(np.arange(len(cl) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(groups) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"k-means clusters (k={clus['k']}) vs. true groups, train speakers\n"
                 f"ARI {clus['ari_train']:.2f}, NMI {clus['nmi_train']:.2f}",
                 loc="left")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path.relative_to(ed.ROOT)}")


def summary_table(results):
    lines = ["| Run | Overall WER | Macro WER | Worst group | Worst-group WER | Max-min gap |",
             "|---|---|---|---|---|---|"]
    for label, _, r in results:
        lines.append(f"| {label} | {100 * r['overall_wer']:.1f} | {100 * r['macro_wer']:.1f} | "
                     f"{r['worst_group']} | {100 * r['worst_group_wer']:.1f} | "
                     f"{100 * r['gap_max_min']:.1f} |")
    groups = sorted(results[0][2]["by_group"])
    lines += ["", "| Group | " + " | ".join(l for l, _, _ in results) + " |",
              "|---|" + "---|" * len(results)]
    for g in groups:
        lines.append(f"| {g} | " + " | ".join(
            f"{100 * r['by_group'][g]['wer']:.1f}" if g in r["by_group"] else "-"
            for _, _, r in results) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["zeroshot", "erm_seed0", "dro_true_seed0"])
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    labels = args.labels or args.runs
    if len(labels) != len(args.runs) or len(args.runs) > len(SERIES):
        raise SystemExit(f"give one label per run, at most {len(SERIES)} runs")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    out = ed.ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    results = load_runs(args.runs, labels, args.split)
    if results:
        fig_group_wer(plt, results, out / "fig_group_wer.png")
        table = summary_table(results)
        (out / "summary.md").write_text(table + "\n", encoding="utf-8")
        print("\n" + table)
    fig_clusters(plt, out / "fig_clusters.png")


if __name__ == "__main__":
    main()
