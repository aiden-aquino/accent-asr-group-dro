"""Evidence for why Group DRO fails on EdAcc. Each section tests one candidate
cause; sections whose runs don't exist yet are skipped, so rerun as results land.

  seeds    ERM vs DRO (true / clusters / random) vs balanced ERM, mean +- sd over
           seeds, and a speaker-bootstrap CI for DRO - ERM
  cause 2  wrong groups: DRO's q at the selected step vs. ERM's test WER per group
  cause 4  loss vs WER: per-group change in val loss vs. change in test WER
  cause 5  accent vs speaker: share of per-speaker WER variance between groups
  cause 1  memorization: train-vs-val loss gap per group; speaker count at
           matched audio (3 speakers/group vs all speakers capped at 60 utts)
  cause 3  checkpoint choice: test WER of DRO at every saved step vs. ERM

Reads outputs/<run>_test.json, outputs/<run>_test_utts.jsonl and
checkpoints/<run>/train_log.json; writes outputs/analysis/summary.json.

Example:
  python src/analyze_dro.py
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT, CK = ROOT / "outputs", ROOT / "checkpoints"
SINGLE = "South Asian"  # the one-speaker test group: also report the worst group without it
summary = {}


def have(run):
    return (OUT / f"{run}_test.json").exists()


def res(run):
    return json.loads((OUT / f"{run}_test.json").read_text(encoding="utf-8"))


def log(run):
    p = CK / run / "train_log.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def best_entry(lg):
    return next(h for h in lg["history"] if h["step"] == lg["best_step"])


def spk_counts(run):
    """speaker -> [errors, words] from the per-utterance file."""
    d = defaultdict(lambda: [0, 0])
    for line in (OUT / f"{run}_test_utts.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        d[r["speaker"]][0] += r["errors"]
        d[r["speaker"]][1] += r["words"]
    return d


def group_of():
    return json.loads((ROOT / "metadata" / "split.json").read_text(encoding="utf-8"))["group"]


def metrics_from(spk, groups, speakers):
    """overall, worst group, worst group excluding SINGLE, from speaker counts."""
    g = defaultdict(lambda: [0, 0])
    for s in speakers:
        e, w = spk[s]
        g[groups[s]][0] += e
        g[groups[s]][1] += w
    wer = {k: e / w for k, (e, w) in g.items()}
    tot = sum(spk[s][0] for s in speakers) / sum(spk[s][1] for s in speakers)
    return tot, max(wer.values()), max(v for k, v in wer.items() if k != SINGLE)


def boot_diff(run_a, run_b, n=2000, seed=0):
    """95% CI of (b - a) for overall / worst / worst-excl, resampling test speakers within groups."""
    groups = group_of()
    a, b = spk_counts(run_a), spk_counts(run_b)
    by_g = defaultdict(list)
    for s in a:
        by_g[groups[s]].append(s)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        sample = [s for g, ss in by_g.items() for s in rng.choice(ss, len(ss), replace=True)]
        ma, mb = metrics_from(a, groups, sample), metrics_from(b, groups, sample)
        diffs.append([100 * (y - x) for x, y in zip(ma, mb)])
    diffs = np.array(diffs)
    point = [100 * (y - x) for x, y in zip(metrics_from(a, groups, list(a)), metrics_from(b, groups, list(b)))]
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return [{"diff": round(p, 2), "ci95": [round(l, 2), round(h, 2)]} for p, l, h in zip(point, lo, hi)]


def three(run):
    r = res(run)
    ex = max(100 * v["wer"] for g, v in r["by_group"].items() if g != SINGLE)
    return 100 * r["overall_wer"], 100 * r["worst_group_wer"], ex


def ms(v):
    return f"{st.mean(v):5.1f} +- {st.stdev(v):3.1f}" if len(v) > 1 else f"{v[0]:5.1f}       "


def section_seeds():
    print("\n== ERM vs Group DRO on EdAcc (test WER %, mean +- sd over seeds) ==")
    print(f"{'condition':<22}{'n':>3}{'overall':>16}{'worst':>16}{'worst excl SA':>16}")
    out = {}
    for lab, base in [("ERM", "erm"), ("ERM balanced", "erm_bal"), ("DRO true", "dro_true"),
                      ("DRO clusters", "dro_clusternosex"), ("DRO random", "dro_random")]:
        runs = [f"{base}_seed{s}" for s in range(3) if have(f"{base}_seed{s}")]
        if not runs:
            continue
        m = list(zip(*[three(r) for r in runs]))
        out[lab] = {"runs": runs, "overall": m[0], "worst": m[1], "worst_excl": m[2]}
        print(f"{lab:<22}{len(runs):>3}{ms(m[0]):>16}{ms(m[1]):>16}{ms(m[2]):>16}")
    print("\nDRO - ERM per seed, speaker-bootstrap 95% CI (positive = DRO worse):")
    cis = {}
    for base in ["erm_bal", "dro_true", "dro_clusternosex", "dro_random"]:
        for s in range(3):
            a, b = f"erm_seed{s}", f"{base}_seed{s}"
            if have(a) and have(b):
                d = boot_diff(a, b)
                cis[b] = d
                print(f"  {b:<24}" + "".join(f"  {k} {x['diff']:+5.1f} [{x['ci95'][0]:+.1f},{x['ci95'][1]:+.1f}]"
                                             for k, x in zip(["overall", "worst", "excl"], d)))
    summary["seeds"], summary["boot"] = out, cis


def section_wrong_groups():
    from scipy.stats import spearmanr
    print("\n== Cause 2: does DRO protect the groups that are actually hard? ==")
    erm = [res(f"erm_seed{s}") for s in range(3) if have(f"erm_seed{s}")]
    hard = {g: st.mean(100 * r["by_group"][g]["wer"] for r in erm) for g in erm[0]["by_group"]}
    rows = {}
    for s in range(3):
        lg = log(f"dro_true_seed{s}")
        if not lg or not have(f"dro_true_seed{s}"):
            continue
        q = best_entry(lg)["q"]
        gs = sorted(q)
        rho, p = spearmanr([q[g] for g in gs], [hard[g] for g in gs])
        rows[s] = {"rho": rho, "p": p, "q": q}
        top = sorted(q, key=lambda g: -q[g])[:3]
        print(f"  seed {s}: Spearman(q, ERM test WER) = {rho:+.2f} (p={p:.2f}); top q: "
              + ", ".join(f"{g} {q[g]:.2f}" for g in top))
    print("  ERM test WER by group (mean over seeds): "
          + ", ".join(f"{g} {v:.1f}" for g, v in sorted(hard.items(), key=lambda kv: -kv[1])))
    summary["cause2"] = {"erm_wer": hard, "per_seed": rows}


def section_loss_vs_wer():
    print("\n== Cause 4: does lower val loss come with lower WER? (DRO true - ERM, per group) ==")
    rows = {}
    for s in range(3):
        le, ld = log(f"erm_seed{s}"), log(f"dro_true_seed{s}")
        if not (le and ld and have(f"erm_seed{s}") and have(f"dro_true_seed{s}")):
            continue
        ve, vd = best_entry(le)["val_per_group"], best_entry(ld)["val_per_group"]
        we, wd = res(f"erm_seed{s}")["by_group"], res(f"dro_true_seed{s}")["by_group"]
        r = {g: {"dval": vd[g] - ve[g], "dwer": 100 * (wd[g]["wer"] - we[g]["wer"])} for g in ve}
        rows[s] = r
        lower_loss_higher_wer = [g for g, x in r.items() if x["dval"] < 0 and x["dwer"] > 0]
        print(f"  seed {s}: groups with lower val loss under DRO: {sum(x['dval'] < 0 for x in r.values())}/10; "
              f"of those, WER got worse in {len(lower_loss_higher_wer)}: {', '.join(lower_loss_higher_wer) or '-'}")
    summary["cause4"] = rows


def section_variance():
    print("\n== Cause 5: is accent group the main source of difficulty? (ERM test, per speaker) ==")
    groups = group_of()
    out = {}
    for s in range(3):
        if not have(f"erm_seed{s}"):
            continue
        spk = spk_counts(f"erm_seed{s}")
        wer = {k: e / w for k, (e, w) in spk.items()}
        vals = np.array(list(wer.values()))
        grand = vals.mean()
        by_g = defaultdict(list)
        for k, v in wer.items():
            by_g[groups[k]].append(v)
        ss_tot = ((vals - grand) ** 2).sum()
        ss_between = sum(len(v) * (np.mean(v) - grand) ** 2 for v in by_g.values())
        out[s] = {"eta2": ss_between / ss_tot, "n_speakers": len(vals), "n_groups": len(by_g)}
        print(f"  seed {s}: share of per-speaker WER variance between groups = {ss_between / ss_tot:.2f} "
              f"({len(vals)} speakers, {len(by_g)} groups; chance level with this many groups is ~{(len(by_g) - 1) / (len(vals) - 1):.2f})")
    # Common Voice has 20 test speakers per group, enough to measure this properly
    cv_split = ROOT / "data" / "cv" / "metadata" / "split.json"
    for run in ["cv_erm_seed0", "cv_erm_seed1"]:
        if not (have(run) and cv_split.exists()):
            continue
        cg = json.loads(cv_split.read_text(encoding="utf-8"))["group"]
        spk = spk_counts(run)
        wer = {k: e / w for k, (e, w) in spk.items() if w > 0}
        vals = np.array(list(wer.values()))
        by_g = defaultdict(list)
        for k, v in wer.items():
            by_g[cg[k]].append(v)
        ss_tot = ((vals - vals.mean()) ** 2).sum()
        ss_b = sum(len(v) * (np.mean(v) - vals.mean()) ** 2 for v in by_g.values())
        # permutation baseline: shuffle group labels across speakers
        rng = np.random.default_rng(0)
        labels = [cg[k] for k in wer]
        perm = []
        for _ in range(1000):
            sh = rng.permutation(labels)
            pg = defaultdict(list)
            for lab, v in zip(sh, vals):
                pg[lab].append(v)
            perm.append(sum(len(v) * (np.mean(v) - vals.mean()) ** 2 for v in pg.values()) / ss_tot)
        p = (np.sum(np.array(perm) >= ss_b / ss_tot) + 1) / 1001
        out[run] = {"eta2": ss_b / ss_tot, "chance_mean": float(np.mean(perm)), "p": float(p),
                    "n_speakers": len(vals)}
        print(f"  {run}: between-group share {ss_b / ss_tot:.2f} vs. shuffled-label chance "
              f"{np.mean(perm):.2f} (p={p:.3f}, {len(vals)} speakers, {len(by_g)} groups)")
    summary["cause5"] = out


def _share(wer, label, n_perm=1000, seed=0):
    """Between-label share of per-speaker WER variance, with a shuffled-label baseline."""
    keys = [k for k in wer if label.get(k)]
    vals = np.array([wer[k] for k in keys])
    labs = [label[k] for k in keys]
    tot = ((vals - vals.mean()) ** 2).sum()

    def between(ls):
        by = defaultdict(list)
        for lab, v in zip(ls, vals):
            by[lab].append(v)
        return sum(len(v) * (np.mean(v) - vals.mean()) ** 2 for v in by.values()) / tot

    obs = between(labs)
    rng = np.random.default_rng(seed)
    perm = np.array([between(rng.permutation(labs)) for _ in range(n_perm)])
    return {"share": float(obs), "chance": float(perm.mean()), "p": float((np.sum(perm >= obs) + 1) / (n_perm + 1)),
            "n_speakers": len(keys), "n_levels": len(set(labs))}


def section_sex():
    """Does sex explain more of who Whisper struggles with than accent does?"""
    import csv
    print("\n== Cause 5b: accent vs. sex as sources of per-speaker difficulty (ERM test) ==")
    out = {}
    sets = [("edacc", ROOT / "metadata" / "speakers.csv", "speaker", "gender", None,
             [f"erm_seed{s}" for s in range(3)]),
            ("cv", ROOT / "data" / "cv" / "metadata" / "speakers.csv", "speaker", "gender", "group",
             ["cv_erm_seed0", "cv_erm_seed1", "cv_erm_seed2"])]
    for name, path, kcol, scol, gcol, runs in sets:
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        sex = {r[kcol]: r[scol] for r in rows if r[scol] in ("male", "female")}
        acc = group_of() if gcol is None else {r[kcol]: r[gcol] for r in rows}
        both = {k: f"{acc[k]}|{sex[k]}" for k in sex if k in acc}
        for run in runs:
            if not have(run):
                continue
            wer = {k: e / w for k, (e, w) in spk_counts(run).items() if w > 0}
            r = {"accent": _share(wer, acc), "sex": _share(wer, sex), "accent_x_sex": _share(wer, both)}
            out[run] = r
            print(f"  {run}: " + "; ".join(f"{k} {v['share']:.2f} (chance {v['chance']:.2f}, p={v['p']:.3f}, "
                                            f"{v['n_speakers']} spk)" for k, v in r.items()))
    summary["cause5_sex"] = out


def section_weights():
    """What do DRO's group weights follow: real difficulty, or training-group size?"""
    import csv
    from collections import Counter
    from scipy.stats import spearmanr
    print("\n== Cause 2b: what DRO's weights track (weights and training loss at the selected step) ==")
    out = {}

    def corr(x, y):
        r = spearmanr(x, y)
        return {"rho": float(r.statistic), "p": float(r.pvalue)}

    # EdAcc: unequal group sizes
    sp = json.loads((ROOT / "metadata" / "split.json").read_text(encoding="utf-8"))
    utt = {r["speaker"]: int(r["n_utts"]) for r in csv.DictReader(open(ROOT / "metadata" / "speakers.csv", encoding="utf-8"))}
    nspk = Counter(sp["group"][s] for s in sp["train"])
    nutt = Counter()
    for s in sp["train"]:
        nutt[sp["group"][s]] += utt.get(s, 0)
    runs = [f"dro_true_seed{s}" for s in range(3) if log(f"dro_true_seed{s}")
            and "train_per_group" in best_entry(log(f"dro_true_seed{s}"))]
    erm = [f"erm_seed{s}" for s in range(3) if have(f"erm_seed{s}")]
    if runs and erm:
        G = sorted(nspk)
        hard = {g: np.mean([res(r)["by_group"][g]["wer"] for r in erm]) for g in G}
        bs = [best_entry(log(r)) for r in runs]
        q = {g: np.mean([b["q"][g] for b in bs]) for g in G}
        tl = {g: np.mean([b["train_per_group"][g] for b in bs]) for g in G}
        vl = {g: np.mean([b["val_per_group"][g] for b in bs]) for g in G}
        print(f"  EdAcc ({', '.join(runs)}; difficulty = ERM test WER over {len(erm)} seeds)")
        print(f"  {'group':<28} train spk  utts  ERM WER  DRO q  train loss  val loss")
        for g in sorted(G, key=lambda g: -hard[g]):
            print(f"  {g:<28} {nspk[g]:>9} {nutt[g]:>5} {100 * hard[g]:>8.1f} {q[g]:>6.3f} {tl[g]:>11.3f} {vl[g]:>9.3f}")
        c = {"train_spk~train_loss": corr([nspk[g] for g in G], [tl[g] for g in G]),
             "train_utts~train_loss": corr([nutt[g] for g in G], [tl[g] for g in G]),
             "train_loss~q": corr([tl[g] for g in G], [q[g] for g in G]),
             "train_spk~q": corr([nspk[g] for g in G], [q[g] for g in G]),
             "difficulty~q": corr([hard[g] for g in G], [q[g] for g in G]),
             "val_loss~q": corr([vl[g] for g in G], [q[g] for g in G])}
        for k, v in c.items():
            print(f"    Spearman {k:<22} {v['rho']:+.2f} (p={v['p']:.4f})")
        out["edacc"] = {"runs": runs, "per_group": {g: {"train_spk": nspk[g], "train_utts": nutt[g], "erm_wer": hard[g],
                                                        "q": q[g], "train_loss": tl[g], "val_loss": vl[g]} for g in G},
                        "corr": c}
    # Common Voice: many speakers (up to 120/group) vs. exactly 9/group at matched audio
    for tag, label in [("", "many speakers"), ("_few", "9 speakers/group")]:
        rows = {}
        for s in range(3):
            r, e = f"cv_dro_true{tag}_seed{s}", f"cv_erm{tag}_seed{s}"
            if not (log(r) and have(e)):
                continue
            q = best_entry(log(r))["q"]
            G = sorted(q)
            rows[s] = {"top_q": sorted(q.items(), key=lambda kv: -kv[1])[:3],
                       "difficulty~q": corr([res(e)["by_group"][g]["wer"] for g in G], [q[g] for g in G])}
            c = rows[s]["difficulty~q"]
            print(f"  CV {label:<17} seed {s}: Spearman(difficulty, q) {c['rho']:+.2f} (p={c['p']:.3f}); top q: "
                  + ", ".join(f"{g} {v:.3f}" for g, v in rows[s]["top_q"]))
        out[f"cv{tag}"] = rows
    summary["cause2b"] = out


def section_memorization():
    print("\n== Cause 1a: train-vs-val loss gap per group (val - train; larger = fits training speakers more) ==")
    print("  (train loss is averaged over the steps since the previous eval, so the first eval (step 250)")
    print("   still includes the high starting loss: runs are compared at the same steps, 500 and 1000)")
    out = {}
    for run in ["dro_true_seed1", "dro_true_seed2", "erm_bal_seed0", "erm_bal_seed1", "erm_bal_seed2",
                "erm_spk3_seed0", "dro_true_spk3_seed0", "erm_cap60_seed0", "dro_true_cap60_seed0",
                "erm_spk3_seed1", "dro_true_spk3_seed1", "erm_cap60_seed1", "dro_true_cap60_seed1",
                "erm_specaug_seed0", "dro_true_specaug_seed0", "erm_frozen_seed0", "dro_true_frozen_seed0"]:
        lg = log(run)
        if not lg or "train_per_group" not in lg["history"][0]:
            continue
        r, parts = {"best_step": lg["best_step"]}, [f"best step {lg['best_step']:>4}"]
        for step in (500, 1000):
            h = next((h for h in lg["history"] if h["step"] == step), None)
            if not h:
                continue
            gap = {g: h["val_per_group"][g] - h["train_per_group"][g] for g in h["val_per_group"]
                   if h["train_count_per_group"].get(g, 0) > 0}
            r[f"gap_{step}"], r[f"mean_gap_{step}"] = gap, st.mean(gap.values())
            top = sorted(gap.items(), key=lambda kv: -kv[1])[:2]
            parts.append(f"@{step} {st.mean(gap.values()):+.3f} (" + ", ".join(f"{g} {v:+.2f}" for g, v in top) + ")")
        out[run] = r
        print(f"  {run:<24} " + "; ".join(parts))
    summary["cause1a"] = out

    print("\n== Cause 1b: speaker count at matched audio (DRO true - ERM, positive = DRO worse) ==")
    rows = {}
    for setting in ["spk3", "cap60"]:
        for s in range(2):
            a, b = f"erm_{setting}_seed{s}", f"dro_true_{setting}_seed{s}"
            if have(a) and have(b):
                d = [y - x for x, y in zip(three(a), three(b))]
                rows[f"{setting}_seed{s}"] = d
                print(f"  {setting:<6} seed {s}: overall {d[0]:+.1f}  worst {d[1]:+.1f}  worst excl SA {d[2]:+.1f}")
    summary["cause1b"] = rows


def section_steps():
    print("\n== Cause 3: DRO test WER at every saved step vs ERM ==")
    runs = sorted((p.name.replace("_test.json", "") for p in OUT.glob("dro_true_steps_seed0_step*_test.json")),
                  key=lambda n: int(n.rsplit("step", 1)[1]))
    if not runs:
        return
    erm = [three(f"erm_seed{s}") for s in range(3) if have(f"erm_seed{s}")]
    best_erm = [min(x) for x in zip(*erm)]
    print(f"  best ERM seed: overall {best_erm[0]:.1f} worst {best_erm[1]:.1f} excl SA {best_erm[2]:.1f}")
    rows = {}
    for r in runs:
        m = three(r)
        rows[r] = m
        print(f"  {r.rsplit('_', 1)[1]:<9} overall {m[0]:5.1f}  worst {m[1]:5.1f}  excl SA {m[2]:5.1f}")
    summary["cause3"] = {"erm_best": best_erm, "steps": rows}


def main():
    section_seeds()
    section_wrong_groups()
    section_loss_vs_wer()
    section_variance()
    section_sex()
    section_weights()
    section_memorization()
    section_steps()
    (OUT / "analysis").mkdir(parents=True, exist_ok=True)
    (OUT / "analysis" / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print("\nwrote outputs/analysis/summary.json")


if __name__ == "__main__":
    main()
