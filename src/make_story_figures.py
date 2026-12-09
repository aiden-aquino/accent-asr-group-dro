"""Figures and one data file for the findings write-up, checkpoint and results page.

Reads the evaluated runs in outputs/ (via analyze_dro.py helpers) and
outputs/analysis/whisper_clusters.json; writes:
  figures/story_data.json   every number the figures use (group-level only: no
                            Common Voice speaker IDs, per the CV licence)
  figures/fig*.png          one PNG per finding (see FIGS below)

  python src/make_story_figures.py        (after the runs and src/analyze_dro.py)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_dro as a  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

# reference palette (dataviz skill): first three categorical slots + neutrals
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, DARK, TEXT, GRID = "#9c9c9c", "#666666", "#191919", "#e6e6e6"
SHORT = {"African & Caribbean English": "Afr. & Carib.", "British Isles English": "British Isles",
         "North American English": "N. American", "Other East & SE Asian": "E & SE Asian",
         "Other Romance": "Other Romance", "Slavic & Baltic": "Slavic & Baltic",
         "South Asian": "South Asian", "Spanish & Catalan": "Spanish & Cat.",
         "Vietnamese": "Vietnamese", "Other": "Other"}
CONDS = [("erm", "ERM"), ("erm_bal", "ERM, balanced\nbatches"), ("dro_true", "DRO,\ntrue labels"),
         ("dro_clusternosex", "DRO,\nclusters"), ("dro_random", "DRO,\nrandom groups")]
SEEDS = (0, 1, 2)


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": TEXT, "xtick.color": DARK,
        "ytick.color": DARK, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def w(run):
    """(overall, worst, worst excl. South Asian) WER in %."""
    return list(a.three(run))


def save(fig, name):
    fig.savefig(FIG / name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("wrote", (FIG / name).relative_to(ROOT))


def collect():
    d = {"note": "WER in %. EdAcc test = 18 speakers; South Asian has 1 test speaker, so 'excl_sa' is the "
                 "worst group without it. CV test = 280 speakers (20 per group). Group-level numbers only."}
    # 1. main result, all EdAcc conditions x seeds
    d["edacc_conditions"] = {c: {"label": lab.replace("\n", " "),
                                 "seeds": {s: dict(zip(["overall", "worst", "excl_sa"], w(f"{c}_seed{s}")),
                                                   gap=100 * a.res(f"{c}_seed{s}")["gap_max_min"])
                                           for s in SEEDS}} for c, lab in CONDS}
    d["zeroshot"] = dict(zip(["overall", "worst", "excl_sa"], w("zeroshot")))
    # 2. per-seed differences vs ERM with speaker-bootstrap CIs
    d["diff_vs_erm"] = {}
    for c, _ in CONDS[1:]:
        for s in SEEDS:
            b = a.boot_diff(f"erm_seed{s}", f"{c}_seed{s}")
            d["diff_vs_erm"][f"{c}_seed{s}"] = {k: {"diff": x["diff"], "ci95": [float(v) for v in x["ci95"]]}
                                                for k, x in zip(["overall", "worst", "excl_sa"], b)}
    # 3. rescue attempts (seed 0) and every-step test
    resc = [("erm_seed0", "ERM"), ("erm_bal_seed0", "ERM, balanced batches"),
            ("dro_true_seed0", "DRO (default, eta 0.01)"), ("dro_true_eta0.001_seed0", "DRO, eta 0.001"),
            ("dro_true_eta0.1_seed0", "DRO, eta 0.1"), ("dro_true_adj5_seed0", "DRO + group adjustment"),
            ("erm_specaug_seed0", "ERM + SpecAugment"), ("dro_true_specaug_seed0", "DRO + SpecAugment"),
            ("erm_probeout_seed0", "ERM, 68 speakers (matched)"),
            ("dro_probe_seed0", "Held-out-speaker DRO, balanced"),
            ("dro_probe_nat_seed0", "Held-out-speaker DRO, natural")]
    d["rescue_seed0"] = {r: dict(zip(["overall", "worst", "excl_sa"], w(r)), label=lab) for r, lab in resc}
    d["steps_seed0"] = {k: dict(zip(["overall", "worst", "excl_sa"], w(f"dro_true_steps_seed0_step{k}")))
                        for k in range(250, 2001, 250)}
    # 4. why it misaims (EdAcc, DRO seeds 1-2) and the eta = 0.1 concentration
    summ = json.loads((ROOT / "outputs" / "analysis" / "summary.json").read_text(encoding="utf-8"))
    d["weights_edacc"] = summ["cause2b"]["edacc"]
    q01 = a.best_entry(a.log("dro_true_eta0.1_seed0"))["q"]
    d["eta01"] = {g: {"q": q01[g], "erm_wer": 100 * a.res("erm_seed0")["by_group"][g]["wer"],
                      "dro_wer": 100 * a.res("dro_true_eta0.1_seed0")["by_group"][g]["wer"]} for g in q01}
    # 5. three disjoint unseen-speaker sets disagree (held-out-speaker run)
    lg = a.log("dro_probe_seed0")
    probe = [p for p in lg["probe"] if p["step"] <= lg["best_step"]][-1]["per_group"]
    val = a.best_entry(lg)["val_per_group"]
    test = {g: 100 * a.res("erm_seed0")["by_group"][g]["wer"] for g in probe}
    d["unseen_sets"] = {g: {"probe_loss": probe[g], "val_loss": val[g], "test_wer_erm": test[g]} for g in probe}
    d["probe_weights"] = {r: a.best_entry(a.log(r))["q"] for r in ("dro_probe_seed0", "dro_probe_nat_seed0")}
    # 6. Common Voice: per-group DRO - ERM, mean of 3 seeds, many vs 9 speakers per group
    cv = {}
    for tag, name in (("", "many"), ("_few", "nine")):
        G = list(a.res(f"cv_erm{tag}_seed0")["by_group"])
        cv[name] = {"per_group_diff": {g: float(np.mean([100 * (a.res(f"cv_dro_true{tag}_seed{s}")["by_group"][g]["wer"]
                                                             - a.res(f"cv_erm{tag}_seed{s}")["by_group"][g]["wer"])
                                                       for s in SEEDS])) for g in G},
                    "erm_wer": {g: float(np.mean([100 * a.res(f"cv_erm{tag}_seed{s}")["by_group"][g]["wer"]
                                                  for s in SEEDS])) for g in G},
                    "summary_diff": {k: [100 * (a.res(f"cv_dro_true{tag}_seed{s}")[k] - a.res(f"cv_erm{tag}_seed{s}")[k])
                                         for s in SEEDS] for k in ("overall_wer", "worst_group_wer", "gap_max_min")},
                    "weights_vs_difficulty": summ["cause2b"][f"cv{tag}"]}
    d["cv"] = cv
    d["cv_zeroshot_overall"] = 100 * a.res("cv_zeroshot")["overall_wer"]
    # 7. accent vs sex share of per-speaker WER variance
    d["variance_share"] = summ["cause5_sex"]
    # 8. label-free: clusters + linear accent probe
    d["whisper_clusters"] = json.loads((ROOT / "outputs" / "analysis" / "whisper_clusters.json").read_text(encoding="utf-8"))
    d["ecapa_cluster_ari"] = {"edacc": {"raw": 0.040, "sex_removed": 0.041}, "cv": {"raw": 0.057, "sex_removed": 0.052},
                              "note": "from cluster.py logs (k = number of true groups)"}
    # 9. rejected: speaker count at matched audio
    d["speaker_count_test"] = summ["cause1b"]
    d["loss_gaps"] = summ["cause1a"]
    return d


def fig_main(plt, d):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=False)
    for ax, key, title in zip(axes, ("overall", "excl_sa"),
                              ("Overall WER", "Worst group WER (excl. 1-speaker South Asian)")):
        for i, (c, lab) in enumerate(CONDS):
            vals = [d["edacc_conditions"][c]["seeds"][s][key] for s in SEEDS]
            col = DARK if c.startswith("erm") else BLUE
            ax.plot([i - 0.28, i + 0.28], [np.mean(vals)] * 2, color=col, linewidth=2.5, solid_capstyle="round")
            ax.scatter([i] * 3, vals, s=30, color=col, zorder=3, edgecolor="white", linewidth=0.8)
            ax.text(i + 0.32, np.mean(vals), f"{np.mean(vals):.1f}", ha="left", va="center", fontsize=9)
        ax.set_xlim(-0.5, len(CONDS) - 0.2)
        ax.grid(axis="x", visible=False)
        ax.set_xticks(range(len(CONDS)), [lab for _, lab in CONDS], fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel("WER (%)")
    fig.suptitle("EdAcc: every Group DRO variant is worse than plain fine-tuning (3 seeds; dots = seeds, line = mean)",
                 fontsize=11, y=1.03)
    save(fig, "fig1_main_result.png")


def fig_diffs(plt, d):
    rows = [(c, s) for c, _ in CONDS[1:] for s in SEEDS]
    lab = dict(CONDS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, key, title in zip(axes, ("overall", "excl_sa"), ("Overall", "Worst group excl. South Asian")):
        for i, (c, s) in enumerate(rows):
            x = d["diff_vs_erm"][f"{c}_seed{s}"][key]
            col = DARK if c == "erm_bal" else BLUE
            ax.plot(x["ci95"], [i, i], color=col, linewidth=2, solid_capstyle="round")
            ax.scatter([x["diff"]], [i], s=36, color=col, zorder=3, edgecolor="white", linewidth=0.8)
        ax.axvline(0, color=TEXT, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("DRO minus ERM, same seed (points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rows)), [f"{lab[c].replace(chr(10), ' ')}, seed {s}" for c, s in rows], fontsize=8.5)
    axes[0].invert_yaxis()
    fig.suptitle("Differences from ERM with 95% intervals (resampling test speakers)", fontsize=11, y=1.01)
    save(fig, "fig2_diff_vs_erm.png")


def fig_rescue(plt, d):
    r = d["rescue_seed0"]
    order = ["dro_true_seed0", "dro_true_eta0.001_seed0", "dro_true_eta0.1_seed0", "dro_true_adj5_seed0",
             "dro_true_specaug_seed0", "dro_probe_seed0", "dro_probe_nat_seed0"]
    base = {"dro_true_specaug_seed0": "erm_specaug_seed0", "dro_probe_seed0": "erm_probeout_seed0",
            "dro_probe_nat_seed0": "erm_probeout_seed0"}
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, k in enumerate(order):
        bk = base.get(k, "erm_seed0")
        diff = r[k]["overall"] - r[bk]["overall"]
        ax.barh(i, diff, color=BLUE if diff > 0 else AQUA, height=0.55)
        ax.text(diff + (0.05 if diff >= 0 else -0.05), i, f"{diff:+.1f}", va="center",
                ha="left" if diff >= 0 else "right", fontsize=9)
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(range(len(order)), [r[k]["label"] + ("\n(vs " + r[base[k]]["label"] + ")" if k in base else "")
                                      for k in order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Overall WER minus its ERM baseline (points; + = worse)")
    ax.set_title("No fix beats ERM (seed 0)")
    ax.grid(axis="y", visible=False)
    st = d["steps_seed0"]
    ks = sorted(st, key=int)
    ax2.plot([int(k) for k in ks], [st[k]["overall"] for k in ks], color=BLUE, linewidth=2, marker="o", ms=5,
             label="DRO, overall")
    ax2.plot([int(k) for k in ks], [st[k]["excl_sa"] for k in ks], color=ORANGE, linewidth=2, marker="o", ms=5,
             label="DRO, worst excl. SA")
    e = r["erm_seed0"]
    ax2.axhline(e["overall"], color=BLUE, linestyle="--", linewidth=1.2)
    ax2.axhline(e["excl_sa"], color=ORANGE, linestyle="--", linewidth=1.2)
    ax2.text(250, e["overall"] + 0.2, "ERM overall", ha="left", va="bottom", fontsize=8.5, color=DARK)
    ax2.text(250, e["excl_sa"] - 0.2, "ERM worst excl. SA", ha="left", va="top", fontsize=8.5, color=DARK)
    ax2.set_xlabel("Training step (checkpoint scored on test)")
    ax2.set_ylabel("WER (%)")
    ax2.set_title("No stopping point beats ERM")
    ax2.legend(frameon=False, fontsize=8.5, loc="center right")
    save(fig, "fig3_rescue_attempts.png")


def fig_decomp(plt, d):
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    steps = ["erm", "erm_bal", "dro_true"]
    for s, col in zip(SEEDS, (BLUE, ORANGE, AQUA)):
        ys = [d["edacc_conditions"][c]["seeds"][s]["overall"] for c in steps]
        ax.plot(range(3), ys, color=col, linewidth=2, marker="o", ms=7, label=f"seed {s}")
    ax.set_xticks(range(3), ["ERM", "+ group-balanced\nbatches", "+ DRO reweighting\n(= Group DRO)"])
    ax.set_ylabel("Overall WER (%)")
    ax.set_title("Where Group DRO's cost comes from (EdAcc)")
    ax.legend(frameon=False, fontsize=9)
    ax.text(0.5, 24.35, "balanced batches:\n+0.6, +0.7, +0.6", ha="center", fontsize=8.5, color=DARK)
    ax.text(1.55, 24.35, "reweighting:\n+1.0, -0.1, +0.1", ha="center", fontsize=8.5, color=DARK)
    ax.set_ylim(22.8, 24.75)
    save(fig, "fig4_cost_decomposition.png")


def fig_misaim(plt, d):
    from scipy.stats import spearmanr
    pg = d["weights_edacc"]["per_group"]
    G = list(pg)
    panels = [("train_spk", "train_loss", "Training speakers in group", "Training loss (DRO's signal)"),
              ("train_loss", "q", "Training loss", "DRO weight q"),
              ("erm_wer", "q", "Real difficulty: ERM test WER (%)", "DRO weight q")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, (xk, yk, xl, yl) in zip(axes, panels):
        xs = [pg[g][xk] * (100 if xk == "erm_wer" else 1) for g in G]
        ys = [pg[g][yk] for g in G]
        ax.scatter(xs, ys, s=46, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
        for g, x, y in zip(G, xs, ys):
            if g in ("Other East & SE Asian", "Other Romance", "Slavic & Baltic") and xk != "erm_wer":
                continue  # crowded middle of the cloud: unlabelled, listed in story_data.json
            col = ORANGE if g in ("South Asian", "Vietnamese") else DARK
            ax.annotate(SHORT[g], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.5, color=col)
        rho, p = spearmanr(xs, ys)
        ax.set_title(f"Spearman {rho:+.2f} (p = {p:.3f})" if p >= 0.001 else f"Spearman {rho:+.2f} (p < 0.001)",
                     fontsize=10)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    fig.suptitle("Why DRO aims at the wrong groups (EdAcc, DRO seeds 1-2): its signal tracks group size, "
                 "not difficulty. Hardest groups in orange.", fontsize=11, y=1.04)
    save(fig, "fig5_why_it_misaims.png")


def fig_eta(plt, d):
    e = d["eta01"]
    G = sorted(e, key=lambda g: -e[g]["erm_wer"])
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for i, g in enumerate(G):
        ax.plot([e[g]["erm_wer"], e[g]["dro_wer"]], [i, i], color=GRAY, linewidth=2, zorder=1)
        ax.scatter([e[g]["erm_wer"]], [i], s=40, color=DARK, zorder=3, edgecolor="white")
        ax.scatter([e[g]["dro_wer"]], [i], s=40, color=BLUE, zorder=3, edgecolor="white")
        ax.text(max(e[g]["erm_wer"], e[g]["dro_wer"]) + 0.5, i, f"q = {e[g]['q']:.2f}", va="center", fontsize=8,
                color=ORANGE if e[g]["q"] > 0.5 else DARK, fontweight="bold" if e[g]["q"] > 0.5 else "normal")
    ax.set_yticks(range(len(G)), [SHORT[g] for g in G])
    ax.invert_yaxis()
    ax.set_xlabel("Test WER (%)")
    ax.scatter([], [], color=DARK, label="ERM")
    ax.scatter([], [], color=BLUE, label="DRO, eta = 0.1")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_title("Strong DRO (eta = 0.1) puts 85% of its weight on one group;\nthat group, and every other, gets worse (seed 0)")
    save(fig, "fig6_strong_dro.png")


def fig_unseen(plt, d):
    u = d["unseen_sets"]
    G = list(u)
    cols = [("probe_loss", "Probe speakers\n(loss)"), ("val_loss", "Val speakers\n(loss)"),
            ("test_wer_erm", "Test speakers\n(ERM WER)")]
    ranks = np.array([[sorted([u[h][k] for h in G], reverse=True).index(u[g][k]) + 1 for k, _ in cols] for g in G])
    order = np.argsort(ranks[:, 2])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(ranks[order], cmap="Blues_r", vmin=1, vmax=14, aspect="auto")
    for i, gi in enumerate(order):
        for j in range(3):
            ax.text(j, i, ranks[gi, j], ha="center", va="center", fontsize=9,
                    color="white" if ranks[gi, j] <= 4 else TEXT)
    ax.set_xticks(range(3), [c for _, c in cols], fontsize=8.5)
    ax.set_yticks(range(len(G)), [SHORT[G[i]] for i in order])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Rank of each group's difficulty (1 = hardest)\nin three disjoint sets of unseen speakers")
    save(fig, "fig7_unseen_sets_disagree.png")


def fig_cv(plt, d):
    cv = d["cv"]
    G = sorted(cv["many"]["erm_wer"], key=lambda g: -cv["many"]["erm_wer"][g])
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    y = np.arange(len(G))
    ax.barh(y - 0.2, [cv["many"]["per_group_diff"][g] for g in G], height=0.38, color=BLUE, label="many speakers / group")
    ax.barh(y + 0.2, [cv["nine"]["per_group_diff"][g] for g in G], height=0.38, color=ORANGE, label="9 speakers / group")
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(y, [f"{g} ({cv['many']['erm_wer'][g]:.1f})" for g in G], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("DRO minus ERM, WER points, mean of 3 seeds (+ = worse)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax.set_title("Common Voice: all 14 groups get worse under DRO\n(groups hardest first; ERM WER in brackets)")
    save(fig, "fig8_cv_leveling_down.png")


def fig_variance(plt, d):
    v = d["variance_share"]
    runs = [f"cv_erm_seed{s}" for s in SEEDS]
    keys = [("accent", "Accent group"), ("sex", "Sex"), ("accent_x_sex", "Accent and sex")]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for i, (k, lab) in enumerate(keys):
        sh = [100 * v[r][k]["share"] for r in runs]
        ch = np.mean([100 * v[r][k]["chance"] for r in runs])
        ax.bar(i, np.mean(sh), width=0.55, color=BLUE)
        ax.plot([i - 0.3, i + 0.3], [ch, ch], color=TEXT, linestyle=":", linewidth=1.5)
        ax.text(i, np.mean(sh) + 0.6, f"{np.mean(sh):.0f}%", ha="center", fontsize=9.5)
    ax.plot([], [], color=TEXT, linestyle=":", label="chance (shuffled labels)")
    ax.set_xticks(range(3), [lab for _, lab in keys])
    ax.set_ylabel("% of between-speaker WER variance")
    ax.set_ylim(0, 30)
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("What explains who Whisper struggles with?\nCommon Voice, 262-280 test speakers, 3 seeds")
    save(fig, "fig9_accent_vs_sex.png")


def fig_labelfree(plt, d):
    wc = d["whisper_clusters"]
    names = [f"Whisper L{l}" for l in range(7)] + ["ECAPA"]
    rows = [wc["layers"][str(l)] for l in range(7)] + [wc["ecapa"]]
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title, yl in ((ax1, "ari_accent", "Clusters don't match accent", "ARI vs accent groups (0 = chance)"),
                               (ax2, "probe_acc", "...but accent is decodable with labels", "Linear-probe accuracy, 36 unseen speakers")):
        ax.bar(x - 0.2, [r["raw"][key] for r in rows], width=0.38, color=BLUE, label="embedding as is")
        ax.bar(x + 0.2, [r["sex_removed"][key] for r in rows], width=0.38, color=ORANGE, label="sex direction removed")
        ax.set_xticks(x, names, rotation=30, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.grid(axis="x", visible=False)
    maj = rows[0]["raw"]["probe_majority"]
    ax2.axhline(maj, color=TEXT, linestyle=":", linewidth=1.5)
    ax2.text(-0.45, maj + 0.01, "always guess the largest group", ha="left", va="bottom", fontsize=8)
    ax1.set_ylim(0, 0.2)
    ax2.set_ylim(0, 0.7)
    ax1.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Label-free groups (EdAcc, 122 speakers): accent is present but a minor direction", fontsize=11, y=1.03)
    save(fig, "fig10_label_free.png")


def fig_speakers(plt, d):
    t = d["speaker_count_test"]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for i, (k, lab) in enumerate((("spk3", "3 speakers / group\n(all their audio)"),
                                  ("cap60", "all speakers,\n60 utts each"))):
        vals = [t[f"{k}_seed{s}"][0] for s in (0, 1)]
        ax.bar(i, np.mean(vals), width=0.5, color=BLUE, alpha=0.3)
        ax.scatter([i, i], vals, s=36, color=BLUE, zorder=3, edgecolor="white")
        ax.text(i + 0.3, np.mean(vals), f"mean {np.mean(vals):+.2f}", ha="left", va="center", fontsize=9)
    ax.axhline(0, color=TEXT, linewidth=1)
    ax.set_xticks(range(2), ["3 speakers / group\n(all their audio)", "all speakers,\n60 utts each"])
    ax.set_ylabel("DRO minus ERM, overall WER (points)")
    ax.set_title("Same audio, few vs many voices:\nDRO's cost doesn't change (2 seeds)")
    ax.set_ylim(0, 1.3)
    ax.set_xlim(-0.5, 1.9)
    ax.grid(axis="x", visible=False)
    save(fig, "fig11_speaker_count_test.png")


FIGS = [fig_main, fig_diffs, fig_rescue, fig_decomp, fig_misaim, fig_eta, fig_unseen, fig_cv, fig_variance,
        fig_labelfree, fig_speakers]


def load_json():
    """story_data.json as collect() returns it (JSON turned the seed keys into strings)."""
    d = json.loads((FIG / "story_data.json").read_text(encoding="utf-8"))
    for c in d["edacc_conditions"].values():
        c["seeds"] = {int(s): v for s, v in c["seeds"].items()}
    return d


def main():
    # --from-json: redraw from figures/story_data.json (no outputs/ needed, e.g. on a laptop without the runs)
    # --dpi N:     resolution of the PNGs (default 150; 300 for the printed poster)
    from_json = "--from-json" in sys.argv
    if "--dpi" in sys.argv:
        import matplotlib
        matplotlib.rcParams["savefig.dpi"] = int(sys.argv[sys.argv.index("--dpi") + 1])
    FIG.mkdir(exist_ok=True)
    if from_json:
        d = load_json()
    else:
        d = collect()
        (FIG / "story_data.json").write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")
        print("wrote figures/story_data.json")
    plt = plt_setup()
    for f in FIGS:
        f(plt, d)


if __name__ == "__main__":
    main()
