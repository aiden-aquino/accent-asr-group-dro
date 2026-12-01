"""Discover speaker clusters (condition 3) and random groups (condition 4).

1. Embed: ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb) on up to
   --utts-per-speaker utterances per speaker; L2-normalize each, average per
   speaker, re-normalize. Cached in outputs/ecapa_speaker_embeddings.npz.
2. Cluster: k-means fit on TRAIN speakers only (no labels used); val/test
   speakers are assigned to the nearest centroid, so early stopping can use
   cluster groups too.
3. Report ARI/NMI of clusters vs. true groups (and vs. sex, since speaker
   embeddings strongly encode sex) for k = --k and a sweep of k.
4. Write metadata/groups_cluster.json (k = --k) and metadata/groups_random.json
   (true group labels shuffled among speakers within each split, so group
   sizes match the true groups but carry no accent information).

Examples:
  python src/cluster.py                         # GPU machine, full data
  python src/cluster.py --streaming --max-rows 1500 --utts-per-speaker 3   # CPU smoke test
"""

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np

import edacc_data as ed

ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
SWEEP = [4, 6, 8, 10, 12, 15, 20]
MIN_SECONDS = 1.0


def embed_speakers(speakers, streaming, utts_per_speaker, max_rows, seed):
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy

    dev = ed.device()
    model = EncoderClassifier.from_hparams(
        source=ECAPA, savedir=str(ed.ROOT / "checkpoints" / "ecapa"),
        run_opts={"device": dev}, local_strategy=LocalStrategy.COPY)
    items = ed.Utterances(speakers, streaming=streaming,
                               max_utts_per_speaker=utts_per_speaker,
                               max_rows=max_rows, seed=seed)
    print(f"embedding {len(items)} utterances on {dev}")
    sums, counts = {}, Counter()
    with torch.no_grad():
        for i in range(len(items)):
            ex = items[i]
            if len(ex["audio"]) < MIN_SECONDS * ed.TARGET_SR:
                continue
            wav = torch.from_numpy(ex["audio"]).unsqueeze(0).to(dev)
            e = model.encode_batch(wav).squeeze().cpu().numpy()
            e /= np.linalg.norm(e)
            s = ex["speaker"]
            sums[s] = sums.get(s, 0) + e
            counts[s] += 1
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(items)}")
    spk = sorted(sums)
    emb = np.stack([sums[s] / np.linalg.norm(sums[s]) for s in spk])
    return spk, emb, [counts[s] for s in spk]


def sexes():
    with open(ed.META / "speakers.csv", newline="", encoding="utf-8") as f:
        return {r["speaker"]: r["gender"] for r in csv.DictReader(f)}


def fit_kmeans(emb, k, seed):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit(emb)


def remove_top_split(emb, tr, seed):
    """Label-free sex removal: k-means k=2 on train speakers, then project the
    direction between the two centroids out of every embedding and re-normalize.
    Returns the new embeddings and the k=2 train labels (to check against sex)."""
    km2 = fit_kmeans(emb[tr], 2, seed)
    d = km2.cluster_centers_[1] - km2.cluster_centers_[0]
    d /= np.linalg.norm(d)
    out = emb - np.outer(emb @ d, d)
    return out / np.linalg.norm(out, axis=1, keepdims=True), km2.labels_


def scores(labels, truth):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return adjusted_rand_score(truth, labels), normalized_mutual_info_score(truth, labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, help="clusters to write (default = number of true groups)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--utts-per-speaker", type=int, default=30)
    ap.add_argument("--streaming", action="store_true")
    ap.add_argument("--max-rows", type=int, help="stop streaming after this many rows per HF split (smoke tests)")
    ap.add_argument("--reuse-embeddings", action="store_true",
                    help="load outputs/ecapa_speaker_embeddings.npz instead of re-embedding")
    ap.add_argument("--remove-sex", action="store_true",
                    help="project out the k=2 (sex) direction before clustering (no labels used); "
                         "writes groups_cluster_nosex.json instead of groups_cluster.json")
    ed.add_dataset_args(ap)
    args = ap.parse_args()
    ed.use(args.dataset, args.split_file)
    ed.keep_awake()

    split = ed.load_split()
    true = {s: split["group"][s] for k in ("train", "val", "test") for s in split[k]}
    args.k = args.k or len(set(true.values()))
    sex = sexes()
    role = {s: k for k in ("train", "val", "test") for s in split[k]}
    cache = ed.ROOT / "outputs" / f"{ed.OUT_TAG}ecapa_speaker_embeddings.npz"

    if args.reuse_embeddings:
        z = np.load(cache, allow_pickle=False)
        spk, emb = list(z["speakers"]), z["emb"]
    else:
        spk, emb, n = embed_speakers(sorted(true), args.streaming, args.utts_per_speaker,
                                     args.max_rows, args.seed)
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, speakers=np.array(spk), emb=emb, n_utts=np.array(n))
        print(f"saved {cache.relative_to(ed.ROOT)} ({len(spk)} speakers)")

    tr = [i for i, s in enumerate(spk) if role[s] == "train"]
    if len(tr) < args.k:
        raise SystemExit(f"only {len(tr)} train speakers embedded; need >= k={args.k}")
    tr_true = [true[spk[i]] for i in tr]
    tr_sex = [sex[spk[i]] for i in tr]
    known = [j for j, x in enumerate(tr_sex) if x in ("female", "male")]

    def sex_scores(labels):
        """ARI/NMI vs. sex over train speakers with a reported sex only."""
        return scores([labels[j] for j in known], [tr_sex[j] for j in known])

    if args.remove_sex:
        emb, lab2 = remove_top_split(emb, tr, args.seed)
        a2, _ = sex_scores(lab2)
        print(f"\nremoved the k=2 centroid direction (k=2 split vs. sex: ARI {a2:.3f})")

    print(f"\nk-means on {len(tr)} train speakers (ARI/NMI on train speakers)")
    print(f"{'k':>4}{'ARI grp':>10}{'NMI grp':>10}{'ARI sex':>10}{'NMI sex':>10}")
    sweep = {}
    for k in [k for k in sorted(set(SWEEP + [args.k])) if k <= len(tr)]:
        lab = fit_kmeans(emb[tr], k, args.seed).labels_
        a, m = scores(lab, tr_true)
        a_s, m_s = sex_scores(lab)
        sweep[k] = {"ari_group": a, "nmi_group": m, "ari_sex": a_s, "nmi_sex": m_s}
        print(f"{k:>4}{a:>10.3f}{m:>10.3f}{a_s:>10.3f}{m_s:>10.3f}")

    km = fit_kmeans(emb[tr], args.k, args.seed)
    assign = {s: f"c{int(c)}" for s, c in zip(spk, km.predict(emb))}
    a, m = scores([assign[spk[i]] for i in tr], tr_true)

    # Contingency table for the chosen k: which true groups / sexes land in each cluster.
    table = defaultdict(Counter)
    for i in tr:
        table[assign[spk[i]]][true[spk[i]]] += 1
    print(f"\nk={args.k} clusters (train speakers): ARI {a:.3f}, NMI {m:.3f}")
    for c in sorted(table, key=lambda c: int(c[1:])):
        members = [spk[i] for i in tr if assign[spk[i]] == c]
        fm = Counter(sex[s] for s in members)
        top = ", ".join(f"{g} {n}" for g, n in table[c].most_common(3))
        print(f"  {c:<4}{len(members):>3} spk  F/M {fm['female']}/{fm['male']}  | {top}")

    missing = sorted(set(true) - set(assign))
    if missing:
        print(f"\nwarning: {len(missing)} speakers were not embedded (smoke test?); "
              "they get no cluster and train.py will refuse to run with these groups")

    meta = ed.META
    out_name = "groups_cluster_nosex.json" if args.remove_sex else "groups_cluster.json"
    (meta / out_name).write_text(json.dumps({
        "k": args.k, "seed": args.seed, "embedding": ECAPA,
        "utts_per_speaker": args.utts_per_speaker, "sex_removed": args.remove_sex,
        "ari_train": a, "nmi_train": m, "sweep": sweep,
        "group": dict(sorted(assign.items()))}, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    rand = {}
    for k in ("train", "val", "test"):
        ss = sorted(split[k])
        labels = [true[s] for s in ss]
        rng.shuffle(labels)
        rand.update(zip(ss, labels))
    rand = {s: f"r{sorted(set(true.values())).index(g)}" for s, g in rand.items()}
    (meta / "groups_random.json").write_text(json.dumps({
        "seed": args.seed, "note": "true group sizes, labels shuffled within each split",
        "group": dict(sorted(rand.items()))}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {meta / out_name} and {meta / 'groups_random.json'}")


if __name__ == "__main__":
    main()
