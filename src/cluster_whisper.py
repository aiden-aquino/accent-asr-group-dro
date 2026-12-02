"""Does Whisper's own encoder separate accents better than a speaker-ID embedding?

Label-free groups (condition 3) used ECAPA-TDNN speaker embeddings, which cluster by
sex and voice rather than accent (ARI vs. accent ~0.04). This script asks whether
the representation Whisper itself uses does better, with two tests per layer:

1. Clustering (label-free, as in cluster.py): k-means on train speakers, k = number of
   true groups; ARI/NMI vs. accent group and vs. sex; optionally after the same
   label-free sex removal (k=2 centroid direction projected out).
2. Linear probe (uses labels, diagnostic only): logistic regression from speaker
   embedding to accent group, fit on train speakers, accuracy on val+test speakers,
   vs. the majority-class rate. Tells whether accent is present at all, even if it is
   not the dominant direction that k-means picks up. Run for ECAPA too, if cached.

Speaker embedding = mean over utterances of the time-averaged hidden state (over the
frames that cover real audio, not Whisper's 30 s padding) of each encoder layer.
Embeddings are cached in outputs/{tag}whisper_speaker_embeddings.npz. Nothing in
metadata/ is written: this is analysis, not a new grouping for training.

  python src/cluster_whisper.py                    # EdAcc, base Whisper
  python src/cluster_whisper.py --checkpoint checkpoints/erm_seed0   # fine-tuned encoder
  python src/cluster_whisper.py --reuse-embeddings # re-analyse the cache only
"""

import argparse
import json
from collections import Counter

import numpy as np

import edacc_data as ed
from cluster import fit_kmeans, remove_top_split, scores, sexes

BASE_MODEL = "openai/whisper-base"
FRAMES_PER_SECOND = 50  # Whisper encoder output rate


def embed_speakers(speakers, checkpoint, utts_per_speaker, seed, batch_size=16):
    import torch
    from transformers import WhisperFeatureExtractor, WhisperModel

    dev = ed.device()
    fe = WhisperFeatureExtractor.from_pretrained(BASE_MODEL)
    enc = WhisperModel.from_pretrained(checkpoint or BASE_MODEL).encoder.to(dev).eval()
    items = ed.Utterances(speakers, max_utts_per_speaker=utts_per_speaker, seed=seed)
    print(f"embedding {len(items)} utterances with {checkpoint or BASE_MODEL} on {dev}")
    sums, counts = {}, Counter()
    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            batch = [items[i] for i in range(start, min(start + batch_size, len(items)))]
            feats = fe([b["audio"] for b in batch], sampling_rate=ed.TARGET_SR,
                       return_tensors="pt").input_features.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                hs = enc(feats, output_hidden_states=True).hidden_states  # (layers+1) x B x 1500 x d
            hs = torch.stack(hs, 1).float()  # B x L x 1500 x d
            for j, b in enumerate(batch):
                n = max(1, min(hs.shape[2], int(np.ceil(len(b["audio"]) / ed.TARGET_SR * FRAMES_PER_SECOND))))
                e = hs[j, :, :n].mean(1).cpu().numpy()  # L x d
                e /= np.linalg.norm(e, axis=1, keepdims=True)
                s = b["speaker"]
                sums[s] = sums.get(s, 0) + e
                counts[s] += 1
            if (start // batch_size) % 20 == 0:
                print(f"  {start + len(batch)}/{len(items)}")
    spk = sorted(sums)
    emb = np.stack([sums[s] / np.linalg.norm(sums[s], axis=1, keepdims=True) for s in spk])  # S x L x d
    return spk, emb, [counts[s] for s in spk]


def probe(emb, tr, ev, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(emb[tr])
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(emb[tr]), [y[i] for i in tr])
    acc = float(np.mean(clf.predict(sc.transform(emb[ev])) == np.array([y[i] for i in ev])))
    maj = Counter(y[i] for i in tr).most_common(1)[0][0]
    return acc, float(np.mean([y[i] == maj for i in ev]))


def analyse(name, emb, spk, role, true, sex, k, seed):
    tr = [i for i, s in enumerate(spk) if role[s] == "train"]
    ev = [i for i, s in enumerate(spk) if role[s] in ("val", "test")]
    y = [true[s] for s in spk]
    known = [i for i in tr if sex.get(spk[i]) in ("female", "male")]
    row = {}
    for tag, e in [("raw", emb), ("sex_removed", remove_top_split(emb, tr, seed)[0])]:
        lab = dict(zip(tr, fit_kmeans(e[tr], k, seed).labels_))
        a_g, n_g = scores([lab[i] for i in tr], [y[i] for i in tr])
        a_s, n_s = scores([lab[i] for i in known], [sex[spk[i]] for i in known])
        acc, maj = probe(e, tr, ev, y)
        row[tag] = {"ari_accent": a_g, "nmi_accent": n_g, "ari_sex": a_s, "nmi_sex": n_s,
                    "probe_acc": acc, "probe_majority": maj}
        print(f"  {name:<16}{tag:<12} ARI accent {a_g:6.3f}  ARI sex {a_s:6.3f}  "
              f"probe {acc:5.2f} (majority {maj:.2f})")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="fine-tuned model directory (default: base Whisper)")
    ap.add_argument("--utts-per-speaker", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-embeddings", action="store_true")
    ed.add_dataset_args(ap)
    args = ap.parse_args()
    ed.use(args.dataset, args.split_file)
    ed.keep_awake()

    split = ed.load_split()
    true = {s: split["group"][s] for r in ("train", "val", "test") for s in split[r]}
    role = {s: r for r in ("train", "val", "test") for s in split[r]}
    sex = sexes()
    k = len(set(true.values()))
    tag = "ft_" if args.checkpoint else ""
    cache = ed.ROOT / "outputs" / f"{ed.OUT_TAG}{tag}whisper_speaker_embeddings.npz"

    if args.reuse_embeddings:
        z = np.load(cache, allow_pickle=False)
        spk, emb = list(z["speakers"]), z["emb"]
    else:
        spk, emb, n = embed_speakers(sorted(true), args.checkpoint, args.utts_per_speaker, args.seed)
        np.savez(cache, speakers=np.array(spk), emb=emb, n_utts=np.array(n))
        print(f"saved {cache.relative_to(ed.ROOT)} ({len(spk)} speakers, {emb.shape[1]} layers)")

    print(f"\n{len(spk)} speakers, k = {k}; ARI on train speakers, probe accuracy on val+test speakers")
    out = {"model": args.checkpoint or BASE_MODEL, "k": k, "layers": {}}
    for layer in range(emb.shape[1]):
        out["layers"][layer] = analyse(f"whisper L{layer}", emb[:, layer], spk, role, true, sex, k, args.seed)
    ecapa = ed.ROOT / "outputs" / f"{ed.OUT_TAG}ecapa_speaker_embeddings.npz"
    if ecapa.exists():
        z = np.load(ecapa, allow_pickle=False)
        idx = {s: i for i, s in enumerate(z["speakers"])}
        common = [s for s in spk if s in idx]
        out["ecapa"] = analyse("ecapa", z["emb"][[idx[s] for s in common]], common, role, true, sex, k, args.seed)
    dest = ed.ROOT / "outputs" / "analysis" / f"{ed.OUT_TAG}{tag}whisper_clusters.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {dest.relative_to(ed.ROOT)}")


if __name__ == "__main__":
    main()
