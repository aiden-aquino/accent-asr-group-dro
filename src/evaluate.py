"""Evaluate Whisper on held-out EdAcc speakers: per-group and per-L1 WER.

Groups are always the TRUE groups (metadata/split.json), whatever grouping a
model was trained with, so all four conditions are scored the same way.

WER for a group = total word errors / total reference words over all of that
group's utterances (after Whisper's English text normalizer on both sides).
95% CIs come from a speaker bootstrap: resample the group's speakers with
replacement, because utterances from one speaker are not independent.

Examples:
  python src/evaluate.py --zero-shot --split test
  python src/evaluate.py --checkpoint checkpoints/erm_seed0 --split test
  python src/evaluate.py --zero-shot --split val --streaming --max-utts 20   # CPU smoke test
Writes outputs/<name>_<split>.json (summary) and outputs/<name>_<split>_utts.jsonl.
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import edacc_data as ed

BASE_MODEL = "openai/whisper-base"


def word_errors(ref, hyp):
    """(errors, reference word count) for normalized strings."""
    import jiwer
    n_ref = len(ref.split())
    if not hyp.split():
        return n_ref, n_ref
    out = jiwer.process_words(ref, hyp)
    return out.substitutions + out.deletions + out.insertions, n_ref


# Whisper's standard safeguard against repetition loops ("okay okay okay ..."):
# if a decoded output compresses too well, re-decode it at the next temperature.
# HF measures compression on tokens, where 1.35 corresponds to Whisper's 2.4.
FALLBACK = dict(temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=1.35)


def transcribe(model, processor, items, batch_size, dev, log_every=200, fallback=True):
    import torch
    model.eval()
    dtype = next(model.parameters()).dtype
    hyps = []
    t0 = time.time()
    for start in range(0, len(items), batch_size):
        batch = [items[i] for i in range(start, min(start + batch_size, len(items)))]
        feats = processor.feature_extractor(
            [b["audio"] for b in batch], sampling_rate=ed.TARGET_SR,
            return_tensors="pt", return_attention_mask=True)
        with torch.no_grad():
            out = model.generate(feats.input_features.to(dev, dtype),
                                 attention_mask=feats.attention_mask.to(dev),
                                 language="en", task="transcribe",
                                 max_new_tokens=200, **(FALLBACK if fallback else {}))
        hyps += processor.batch_decode(out, skip_special_tokens=True)
        done = len(hyps)
        if done % log_every < batch_size or done == len(items):
            print(f"  transcribed {done}/{len(items)} ({time.time() - t0:.0f}s)")
    return hyps


def l1_map():
    groups = json.loads((ed.META / "label_groups.json").read_text(encoding="utf-8"))
    with open(ed.META / "speakers.csv", newline="", encoding="utf-8") as f:
        return {r["speaker"]: groups["clean"].get(r["l1"], r["l1"])
                for r in csv.DictReader(f)}


def summarize(records, label_of, n_boot, seed, with_ci=True):
    """records: list of {speaker, errors, words}. label_of: speaker -> label."""
    rng = np.random.default_rng(seed)
    per_spk = defaultdict(lambda: [0, 0])
    for r in records:
        per_spk[r["speaker"]][0] += r["errors"]
        per_spk[r["speaker"]][1] += r["words"]
    by_label = defaultdict(list)
    for s, (e, w) in per_spk.items():
        by_label[label_of[s]].append((e, w))

    out = {}
    for lab, rows in sorted(by_label.items()):
        arr = np.array(rows, dtype=float)
        wer = arr[:, 0].sum() / max(arr[:, 1].sum(), 1)
        res = {"wer": wer, "speakers": len(rows), "words": int(arr[:, 1].sum())}
        if with_ci and len(rows) > 1:
            idx = rng.integers(0, len(rows), size=(n_boot, len(rows)))
            boot = arr[idx, 0].sum(1) / np.maximum(arr[idx, 1].sum(1), 1)
            res["ci95"] = [float(np.percentile(boot, 2.5)),
                           float(np.percentile(boot, 97.5))]
        out[lab] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zero-shot", action="store_true", help=f"evaluate {BASE_MODEL} as is")
    src.add_argument("--checkpoint", help="folder saved by train.py")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--name", help="output name (default: zeroshot or checkpoint folder name)")
    ap.add_argument("--streaming", action="store_true", help="stream from HF (CPU smoke tests)")
    ap.add_argument("--max-utts", type=int)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fallback", action="store_true",
                    help="plain greedy decoding, without Whisper's temperature fallback")
    ed.add_dataset_args(ap)
    args = ap.parse_args()
    ed.use(args.dataset, args.split_file)
    ed.keep_awake()

    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dev = ed.device()
    path = BASE_MODEL if args.zero_shot else args.checkpoint
    name = args.name or (ed.OUT_TAG + "zeroshot" if args.zero_shot else Path(args.checkpoint).name)
    processor = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path).to(dev)
    if dev == "cuda":
        model = model.half()

    split = ed.load_split()
    items = ed.Utterances(split[args.split], streaming=args.streaming,
                          max_utts=args.max_utts)
    print(f"{name}: {len(items)} {args.split} utterances on {dev}")
    torch.manual_seed(args.seed)  # fallback re-decodes by sampling
    hyps = transcribe(model, processor, items, args.batch_size, dev,
                      fallback=not args.no_fallback)

    # Always the base model's normalizer: checkpoints saved by train.py lack
    # normalizer.json (spelling map), and every run should score the same way.
    from transformers import WhisperTokenizer
    norm = WhisperTokenizer.from_pretrained(BASE_MODEL).normalize
    records = []
    for spk, ref, hyp in zip(items.speakers(), items.texts(), hyps):
        ref_n, hyp_n = norm(ref), norm(hyp)
        if not ref_n.split():
            continue  # nothing left to score (e.g. only fillers)
        e, w = word_errors(ref_n, hyp_n)
        records.append({"speaker": spk, "ref": ref_n, "hyp": hyp_n,
                        "errors": e, "words": w})

    groups = split["group"]
    l1s = l1_map() if ed.DATASET == "edacc" else groups  # CV groups are the labels themselves
    by_group = summarize(records, groups, args.n_boot, args.seed)
    by_l1 = summarize(records, l1s, args.n_boot, args.seed, with_ci=False)
    total_e = sum(r["errors"] for r in records)
    total_w = sum(r["words"] for r in records)
    worst = max(by_group, key=lambda g: by_group[g]["wer"])
    summary = {
        "name": name, "split": args.split, "utterances": len(records),
        "overall_wer": total_e / max(total_w, 1),
        "macro_wer": float(np.mean([v["wer"] for v in by_group.values()])),
        "worst_group": worst, "worst_group_wer": by_group[worst]["wer"],
        "gap_max_min": by_group[worst]["wer"] - min(v["wer"] for v in by_group.values()),
        "decoding": "greedy" if args.no_fallback else "greedy + temperature fallback",
        # runaway outputs (e.g. repetition loops): errors > max(2 x ref words, 10)
        "runaway_utts": sum(r["errors"] > max(2 * r["words"], 10) for r in records),
        "by_group": by_group, "by_l1": by_l1,
    }

    out_dir = ed.ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{name}_{args.split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / f"{name}_{args.split}_utts.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'group':<30}{'spk':>5}{'words':>8}{'WER':>8}   95% CI")
    for g, v in sorted(by_group.items(), key=lambda kv: -kv[1]["wer"]):
        ci = "  [{:.1f}, {:.1f}]".format(*[100 * c for c in v["ci95"]]) if "ci95" in v else ""
        print(f"{g:<30}{v['speakers']:>5}{v['words']:>8}{100 * v['wer']:>8.1f}{ci}")
    print(f"\noverall {100 * summary['overall_wer']:.1f}  |  macro {100 * summary['macro_wer']:.1f}"
          f"  |  worst {worst} {100 * summary['worst_group_wer']:.1f}"
          f"  |  gap {100 * summary['gap_max_min']:.1f}  |  runaway utts {summary['runaway_utts']}")
    print(f"wrote outputs/{name}_{args.split}.json")


if __name__ == "__main__":
    main()
