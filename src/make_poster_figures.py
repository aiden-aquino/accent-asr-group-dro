"""Poster versions of the key figures (36 x 24 in poster, poster/poster.tex).

Reads only figures/story_data.json (written by make_story_figures.py), so it runs
on any machine without the outputs/ folder. Each figure is sized in inches to the
poster column it goes in, so the font sizes below are the printed sizes. Writes
vector PDFs to poster/figures/.

  python src/make_poster_figures.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figures" / "story_data.json"
OUT = ROOT / "poster" / "figures"

# Poster palette (same hexes as poster.tex): purple = Group DRO, gray = ERM baselines, gold = highlight.
PURPLE, GOLD, GRAY = "#5B2A9E", "#D9A21B", "#9A958E"
INK, MUTE, GRID = "#1E1B24", "#6B6670", "#E4E0DA"
GOLD_TINT, PURPLE_TINT = "#FBF1D6", "#EEE8F6"
SEEDS = ("0", "1", "2")
SHORT = {"African & Caribbean English": "Afr. & Carib.", "British Isles English": "British Isles",
         "North American English": "N. American", "Other East & SE Asian": "E & SE Asian",
         "Other Romance": "Other Romance", "Slavic & Baltic": "Slavic & Baltic", "South Asian": "South Asian",
         "Spanish & Catalan": "Spanish & Cat.", "Vietnamese": "Vietnamese", "Other": "Other"}
HARDEST = ("South Asian", "Vietnamese")   # the two hardest EdAcc groups for ERM (test WER)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    # Lato (the poster's font) ships with MiKTeX/TeX Live; fall back to DejaVu Sans if it isn't found.
    for d in (Path.home() / "AppData/Local/Programs/MiKTeX/fonts/truetype/typoland/lato",
              Path("/usr/share/texlive/texmf-dist/fonts/truetype/typoland/lato")):
        for f in d.glob("Lato-*.ttf") if d.exists() else []:
            font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": ["Lato", "DejaVu Sans"], "font.size": 19, "text.color": INK,
        "axes.labelcolor": INK, "axes.labelsize": 19, "axes.titlesize": 21, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 14, "axes.edgecolor": GRAY, "axes.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 1.0, "xtick.color": MUTE, "ytick.color": MUTE,
        "xtick.labelsize": 17, "ytick.labelsize": 17, "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 8, "ytick.major.pad": 8, "legend.frameon": False, "legend.fontsize": 17,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "savefig.transparent": True,
        "pdf.fonttype": 42})
    return plt


def save(plt, fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def dot(ax, x, y, color, s=150):
    """Marker with a white ring, so overlapping seeds stay readable."""
    ax.scatter(x, y, s=s, color=color, edgecolor="white", linewidth=2, zorder=3)


# ---------------------------------------------------------------- 1. main result (column 2)
def main_result(plt, d):
    conds = [("erm", "ERM"), ("erm_bal", "ERM\nbalanced"), ("dro_true", "DRO\ntrue"),
             ("dro_clusternosex", "DRO\nclusters"), ("dro_random", "DRO\nrandom")]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"wspace": 0.25})
    for ax, key, title in zip(axes, ("overall", "excl_sa"), ("Overall WER (%)", "Worst group WER (%)*")):
        for i, (c, _) in enumerate(conds):
            vals = [d["edacc_conditions"][c]["seeds"][s][key] for s in SEEDS]
            col = GRAY if c.startswith("erm") else PURPLE
            m = np.mean(vals)
            ax.plot([i - 0.3, i + 0.3], [m, m], color=col, linewidth=5, solid_capstyle="round", zorder=2)
            dot(ax, [i] * 3, vals, col, s=110)
            ax.text(i, max(vals) + (0.08 if key == "overall" else 0.15), f"{m:.1f}", ha="center", va="bottom",
                    fontsize=19, fontweight="bold", color=INK)
        ax.set_xlim(-0.6, len(conds) - 0.4)
        ax.set_xticks(range(len(conds)), [lab for _, lab in conds], fontsize=16)
        ax.grid(axis="x", visible=False)
        ax.set_title(title)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.1)
    save(plt, fig, "p_main_result.pdf")


# ---------------------------------------------------------------- 2. cost decomposition (column 2, half width)
def cost(plt, d):
    steps = ["erm", "erm_bal", "dro_true"]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for s in SEEDS:
        ys = [d["edacc_conditions"][c]["seeds"][s]["overall"] for c in steps]
        ax.plot(range(3), ys, color=GRAY, linewidth=1.6, alpha=0.7, zorder=1)
        dot(ax, range(3), ys, GRAY, s=70)
    means = [np.mean([d["edacc_conditions"][c]["seeds"][s]["overall"] for s in SEEDS]) for c in steps]
    ax.plot(range(3), means, color=PURPLE, linewidth=5, solid_capstyle="round", zorder=4)
    dot(ax, range(3), means, PURPLE, s=230)
    for i, m in enumerate(means):
        ax.text(i + 0.12, m - 0.1, f"{m:.1f}", ha="left", va="top", fontsize=19, fontweight="bold")
    ax.text(0.5, 24.55, f"{means[1] - means[0]:+.1f}\nbalanced batches", ha="center", va="top", fontsize=17,
            bbox=dict(boxstyle="round,pad=0.35", fc=GOLD_TINT, ec="none"))
    ax.text(1.55, 23.05, f"{means[2] - means[1]:+.1f}\nreweighting", ha="center", va="center", fontsize=17,
            bbox=dict(boxstyle="round,pad=0.35", fc=PURPLE_TINT, ec="none"))
    ax.set_xticks(range(3), ["ERM", "+ balanced\nbatches", "+ reweighting\n= Group DRO"])
    ax.set_xlim(-0.35, 2.45)
    ax.set_ylim(22.6, 24.7)
    ax.grid(axis="x", visible=False)
    ax.set_title("Overall WER (%), EdAcc")
    save(plt, fig, "p_cost.pdf")


# ---------------------------------------------------------------- 3. why the weights misaim (column 3)
def misaim(plt, d):
    from scipy.stats import spearmanr
    pg = d["weights_edacc"]["per_group"]
    G = list(pg)
    panels = [("train_spk", "train_loss", "Training speakers in group", "Training loss", "Loss follows group size"),
              ("erm_wer", "q", "Real difficulty: ERM test WER (%)", "DRO weight", "Weight ignores difficulty")]
    label = {"South Asian", "Vietnamese", "African & Caribbean English", "British Isles English",
             "North American English", "Spanish & Catalan"}
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.7), gridspec_kw={"wspace": 0.34})
    for ax, (xk, yk, xl, yl, title) in zip(axes, panels):
        xs = np.array([pg[g][xk] * (100 if xk == "erm_wer" else 1) for g in G])
        ys = np.array([pg[g][yk] for g in G])
        cols = [GOLD if g in HARDEST else PURPLE for g in G]
        dot(ax, xs, ys, cols, s=200)
        # hand-placed labels where the default (up-right, or up-left near the right edge) would collide
        place = {("train_spk", "South Asian"): (0, 16, "center"), ("train_spk", "Vietnamese"): (14, -20, "left"),
                 ("train_spk", "North American English"): (12, -6, "left"),
                 ("erm_wer", "North American English"): (-12, 8, "right"),
                 ("erm_wer", "South Asian"): (-12, 10, "right")}
        for g, x, y in zip(G, xs, ys):
            if g in label:
                right = x > xs.min() + 0.75 * (xs.max() - xs.min())
                dx, dy, ha = place.get((xk, g), (-10 if right else 10, 8, "right" if right else "left"))
                ax.annotate(SHORT[g], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=14.5,
                            color=INK if g in HARDEST else MUTE, fontweight="bold" if g in HARDEST else "normal")
        rho, _ = spearmanr(xs, ys)
        ax.set_title(f"{title}  (ρ = {rho:+.2f})", fontsize=18)
        ax.set_xlabel(xl, fontsize=17)
        ax.set_ylabel(yl, fontsize=17)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.1)
    save(plt, fig, "p_misaim.pdf")


# ---------------------------------------------------------------- 4. CV leveling down (column 3)
def cv(plt, d):
    c = d["cv"]
    G = sorted(c["many"]["erm_wer"], key=lambda g: -c["many"]["erm_wer"][g])
    many = [c["many"]["per_group_diff"][g] for g in G]
    nine = [c["nine"]["per_group_diff"][g] for g in G]
    fig, ax = plt.subplots(figsize=(10.4, 5.4))
    y = np.arange(len(G))
    ax.barh(y, many, height=0.62, color=PURPLE, label="many speakers / group", zorder=2)
    dot(ax, nine, y, GOLD, s=130)
    ax.scatter([], [], s=130, color=GOLD, edgecolor="white", linewidth=2, label="9 speakers / group")
    ax.axvline(0, color=INK, linewidth=1.5)
    ax.set_yticks(y, [f"{g}" + ("  (hardest)" if i == 0 else "") for i, g in enumerate(G)], fontsize=15.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(many), max(nine)) * 1.08)
    ax.set_xlabel("WER change under DRO (points, + = worse)", fontsize=17)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.4, columnspacing=1.5,
              borderaxespad=0.3)
    save(plt, fig, "p_cv_leveling_down.pdf")


# ---------------------------------------------------------------- 5. accent vs sex (column 3, a single bar)
def variance(plt, d):
    v = d["variance_share"]
    runs = [f"cv_erm_seed{s}" for s in SEEDS]
    acc = np.mean([100 * v[r]["accent"]["share"] for r in runs])
    both = np.mean([100 * v[r]["accent_x_sex"]["share"] for r in runs])
    sex_extra = both - acc
    rest = 100 - both
    fig, ax = plt.subplots(figsize=(10.4, 1.9))
    segs = [(acc, PURPLE, f"Accent {acc:.0f}%", "white"), (sex_extra, GOLD, f"+ sex {sex_extra:.0f}%", INK),
            (rest, "#E9E5DF", f"Everything else ({rest:.0f}%): the individual voice, mic, speaking style", INK)]
    left = 0
    for w, col, lab, tc in segs:
        ax.barh(0, w - 0.4, left=left, height=0.8, color=col)
        if w > 15:
            ax.text(left + 1.5, 0, lab, va="center", ha="left", fontsize=17.5, color=tc, fontweight="bold")
        else:
            ax.text(left + w / 2, -0.62, lab, va="top", ha="center", fontsize=16, color=INK, fontweight="bold")
        left += w
    ax.set_xlim(0, 100)
    ax.set_ylim(-1.15, 0.5)
    ax.axis("off")
    save(plt, fig, "p_accent_share.pdf")


# ---------------------------------------------------------------- 6. label-free groups (column 1)
def labelfree(plt, d):
    wc = d["whisper_clusters"]
    rows = [wc["layers"][str(l)]["raw"] for l in range(7)] + [wc["ecapa"]["raw"]]
    names = [f"L{l}" for l in range(7)] + ["ECAPA"]
    x = np.array(list(range(7)) + [7.9])
    cols = [PURPLE] * 7 + [GRAY]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 4.4), gridspec_kw={"wspace": 0.3})
    a1.bar(x, [r["ari_accent"] for r in rows], width=0.62, color=cols)
    a1.set_ylim(0, 1)
    a1.set_title("Clusters vs accent (ARI)", fontsize=18.5)
    a1.text(3.95, 0.32, "≈ 0: clusters don't\nmatch accent\n(1 = perfect)", ha="center", fontsize=16, color=INK)
    acc = [100 * r["probe_acc"] for r in rows]
    a2.bar(x, acc, width=0.62, color=cols)
    maj = 100 * rows[0]["probe_majority"]
    a2.axhline(maj, color=INK, linestyle=(0, (2, 2)), linewidth=1.6)
    best = int(np.argmax(acc))
    a2.text(x[best] + 0.5, acc[best] + 1.5, f"{acc[best]:.0f}%", ha="center", va="bottom", fontsize=18,
            fontweight="bold")
    a2.set_ylim(0, 65)
    a2.set_title("Accent probe accuracy (%)", fontsize=18.5)
    for ax in (a1, a2):
        ax.set_xticks(x, names, fontsize=13.5)
        ax.grid(axis="x", visible=False)
    fig.text(0.5, -0.05, "Whisper encoder layers L0–L6; gray = ECAPA speaker embedding; dashed = chance",
             ha="center", fontsize=14.5, color=MUTE)
    save(plt, fig, "p_label_free.pdf")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(DATA.read_text(encoding="utf-8"))
    plt = setup()
    for f in (main_result, cost, misaim, cv, variance, labelfree):
        f(plt, d)


if __name__ == "__main__":
    main()
