"""Fine-tune Whisper-base on EdAcc train speakers with ERM or Group DRO.

  --method erm   minimize the average per-utterance loss
  --method dro   online Group DRO (Sagawa et al. 2020, Algorithm 1): keep a
                 weight q_g per group; after each batch, q_g *= exp(eta * loss_g)
                 and renormalize; train on sum_g q_g * loss_g. Optional group
                 adjustment C / sqrt(n_g) (--dro-adj), off by default.
                 Batches are drawn group-balanced (each example weighted
                 1/n_g, so every group is equally likely, as in Algorithm 1's
                 uniform group sampling). With --dro-sampling natural (the
                 behaviour before 2026-12-01), q_g only grows on batches that
                 contain group g, so small groups (rarely in a batch of 16)
                 lose weight regardless of their loss and q tracks group size.

  --dro-signal probe   (added 2026-12-02) held-out-speaker DRO: --probe-speakers
                 train speakers per group are held out of training, and every
                 --probe-every steps the weights are updated from each group's
                 loss on those unseen speakers instead of the batch's training
                 loss (which, with few speakers per group, tracks group size
                 rather than difficulty). Batches still balanced unless
                 --dro-sampling natural.

  --groups true|cluster|random   which grouping DRO uses (true = split.json,
                 cluster/random = metadata/groups_<kind>.json from cluster.py)

Early stopping (our main regularizer, per Sagawa): every --eval-every steps,
compute teacher-forced loss on the val speakers, grouped the same way as
training; keep the checkpoint with the best --select metric (worst-group
val loss for DRO, average val loss for ERM by default); stop after
--patience evaluations without improvement.

Examples (GPU machine):
  python src/train.py --method erm --seed 0
  python src/train.py --method dro --groups true --seed 0
CPU smoke test:
  python src/train.py --method dro --streaming --max-utts 16 --val-max-utts 8 --max-steps 4 --eval-every 2 --batch-size 4
"""

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

import edacc_data as ed

BASE_MODEL = "openai/whisper-base"
MAX_LABEL_TOKENS = 448


class Collator:
    def __init__(self, processor, group_index):
        self.fe = processor.feature_extractor
        self.tok = processor.tokenizer
        self.group_index = group_index
        self.start_id = self.tok.convert_tokens_to_ids("<|startoftranscript|>")

    def __call__(self, batch):
        import torch
        feats = self.fe([b["audio"] for b in batch], sampling_rate=ed.TARGET_SR,
                        return_tensors="pt").input_features
        ids = [self.tok(b["text"]).input_ids[:MAX_LABEL_TOKENS] for b in batch]
        width = max(len(x) for x in ids)
        labels = torch.full((len(ids), width), -100, dtype=torch.long)
        for i, x in enumerate(ids):
            labels[i, :len(x)] = torch.tensor(x)
        # The model prepends <|startoftranscript|> itself when shifting labels.
        if (labels[:, 0] == self.start_id).all():
            labels = labels[:, 1:]
        groups = torch.tensor([self.group_index[b["group"]] for b in batch])
        return feats, labels, groups


class Grouped:
    """Wrap EdAccUtterances and attach each item's group label."""

    def __init__(self, items, group_of):
        self.items, self.group_of = items, group_of
        self.spk = items.speakers()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ex = dict(self.items[i])
        ex["group"] = self.group_of[ex["speaker"]]
        return ex

    def group_counts(self):
        return Counter(self.group_of[s] for s in self.spk)


def per_example_loss(model, feats, labels):
    import torch.nn.functional as F
    logits = model(input_features=feats, labels=labels).logits
    tok = F.cross_entropy(logits.float().transpose(1, 2), labels,
                          ignore_index=-100, reduction="none")
    mask = (labels != -100).float()
    return (tok * mask).sum(1) / mask.sum(1).clamp(min=1)


def group_means(losses, groups, n_groups):
    import torch
    sums = torch.zeros(n_groups, device=losses.device).index_add(0, groups, losses)
    counts = torch.zeros(n_groups, device=losses.device).index_add(
        0, groups, torch.ones_like(losses))
    return sums / counts.clamp(min=1), counts


def evaluate_loss(model, loader, n_groups, dev, amp):
    import torch
    model.eval()
    sums = torch.zeros(n_groups, device=dev)
    counts = torch.zeros(n_groups, device=dev)
    with torch.no_grad():
        for feats, labels, groups in loader:
            feats, labels, groups = feats.to(dev), labels.to(dev), groups.to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                losses = per_example_loss(model, feats, labels)
            sums.index_add_(0, groups, losses.float())
            counts.index_add_(0, groups, torch.ones_like(losses, dtype=torch.float))
    model.train()
    per_group = (sums / counts.clamp(min=1)).tolist()
    present = counts > 0
    return {"avg": float(sums.sum() / counts.sum()),
            "worst": float((sums / counts.clamp(min=1))[present].max()),
            "per_group": per_group}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["erm", "dro"], required=True)
    ap.add_argument("--groups", choices=["true", "cluster", "random"], default="true")
    ap.add_argument("--groups-file", help="override metadata/groups_<kind>.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", help="run name (default: <method>_<groups>_seed<seed>)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--select", choices=["avg", "worst"],
                    help="early-stopping metric (default: worst for dro, avg for erm)")
    ap.add_argument("--eta", type=float, default=0.01, help="Group DRO step size")
    ap.add_argument("--dro-adj", type=float, default=0.0, help="group adjustment C")
    ap.add_argument("--dro-sampling", choices=["balanced", "natural"], default="balanced",
                    help="DRO batch sampling: group-balanced (default) or natural frequencies "
                         "(the pre-2026-12-01 behaviour, biased toward large groups)")
    ap.add_argument("--balanced", action="store_true",
                    help="ERM with group-balanced batches (DRO's sampling without DRO's weights)")
    ap.add_argument("--save-every-eval", action="store_true",
                    help="also save a checkpoint at every eval, as checkpoints/<name>/step<k>")
    ap.add_argument("--train-speakers-per-group", type=int,
                    help="train on only N speakers per group (random, fixed by --subset-seed)")
    ap.add_argument("--train-utts-per-speaker", type=int,
                    help="train on at most M utterances per speaker (random, fixed by --subset-seed)")
    ap.add_argument("--subset-seed", type=int, default=445,
                    help="seed for the speaker/utterance subset, kept fixed across training seeds")
    ap.add_argument("--spec-augment", action="store_true",
                    help="SpecAugment time/frequency masking during training (anti-memorization)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="train only the decoder; the encoder (where voice detail lives) stays fixed")
    ap.add_argument("--probe-speakers", type=int, default=0,
                    help="hold out N train speakers per group (1 for groups with <6 speakers) as a "
                         "probe set, removed from training; the same speakers for every run "
                         "(--subset-seed). Use with ERM too, for a matched baseline")
    ap.add_argument("--dro-signal", choices=["train", "probe"], default="train",
                    help="what DRO's weights follow: each batch's training loss (Algorithm 1), or "
                         "every --probe-every steps, each group's loss on its held-out probe speakers")
    ap.add_argument("--probe-every", type=int, default=100)
    ap.add_argument("--probe-utts-per-speaker", type=int, default=20)
    ap.add_argument("--probe-eta", type=float,
                    help="step size per probe update (default eta * probe-every, so the weights can "
                         "move about as far as with per-batch updates)")
    ap.add_argument("--val-max-utts-per-speaker", type=int, default=40)
    ap.add_argument("--streaming", action="store_true")
    ap.add_argument("--max-utts", type=int, help="cap on train utterances (smoke tests)")
    ap.add_argument("--val-max-utts", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ed.add_dataset_args(ap)
    args = ap.parse_args()
    ed.use(args.dataset, args.split_file)
    ed.keep_awake()
    select = args.select or ("worst" if args.method == "dro" else "avg")
    name = args.name or ed.OUT_TAG + (f"{args.method}_seed{args.seed}" if args.method == "erm"
                                      else f"{args.method}_{args.groups}_seed{args.seed}")

    import torch
    from torch.utils.data import DataLoader
    from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                              get_linear_schedule_with_warmup)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = ed.device()
    amp = dev == "cuda"

    split = ed.load_split()
    group_of = ed.load_groups(args.groups, split, args.groups_file)
    group_names = sorted({group_of[s] for s in split["train"]})
    group_index = {g: i for i, g in enumerate(group_names)}
    G = len(group_names)
    missing = [s for s in split["train"] + split["val"] if group_of.get(s) not in group_index]
    if missing:
        raise SystemExit(f"{len(missing)} train/val speakers have no usable group, e.g. {missing[:3]}")

    train_speakers = list(split["train"])
    if args.train_speakers_per_group:
        rng = random.Random(args.subset_seed)
        by_g = {}
        for s in sorted(train_speakers):
            by_g.setdefault(group_of[s], []).append(s)
        train_speakers = []
        for g in sorted(by_g):
            ss = by_g[g][:]
            rng.shuffle(ss)
            train_speakers += ss[:args.train_speakers_per_group]
        print(f"subset: {args.train_speakers_per_group} train speakers per group "
              f"({len(train_speakers)} total)")

    probe_speakers = []
    if args.probe_speakers:
        rng = random.Random(args.subset_seed + 1)
        by_g = {}
        for s in sorted(train_speakers):
            by_g.setdefault(group_of[s], []).append(s)
        for g in sorted(by_g):
            ss = by_g[g][:]
            rng.shuffle(ss)
            probe_speakers += ss[:args.probe_speakers if len(ss) >= 6 else 1]
        train_speakers = [s for s in train_speakers if s not in set(probe_speakers)]
        print(f"probe: {len(probe_speakers)} train speakers held out "
              f"({len(train_speakers)} left for training)")
    if args.dro_signal == "probe" and not (args.method == "dro" and probe_speakers):
        raise SystemExit("--dro-signal probe needs --method dro and --probe-speakers > 0")

    print(f"[{name}] loading data ({'streaming' if args.streaming else 'local'}) on {dev}")
    train = Grouped(ed.Utterances(train_speakers, streaming=args.streaming,
                                  max_utts=args.max_utts,
                                  max_utts_per_speaker=args.train_utts_per_speaker,
                                  seed=args.subset_seed if args.train_utts_per_speaker else args.seed),
                    group_of)
    val = Grouped(ed.Utterances(split["val"], streaming=args.streaming,
                                max_utts=args.val_max_utts, seed=args.seed,
                                max_utts_per_speaker=args.val_max_utts_per_speaker),
                  group_of)
    n_g = train.group_counts()
    print(f"train {len(train)} utts, val {len(val)} utts, {G} groups")
    for g in group_names:
        print(f"  {g:<32}{n_g.get(g, 0):>6} train utts")

    processor = WhisperProcessor.from_pretrained(BASE_MODEL)
    processor.tokenizer.set_prefix_tokens(language="english", task="transcribe",
                                          predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(dev)
    model.generation_config.language = "en"
    model.generation_config.task = "transcribe"
    model.config.forced_decoder_ids = None
    if args.spec_augment:
        # Whisper's built-in SpecAugment; only active in train mode
        model.config.apply_spec_augment = True
        model.config.mask_time_prob, model.config.mask_time_length = 0.05, 10
        model.config.mask_feature_prob, model.config.mask_feature_length = 0.05, 10
        print("SpecAugment on (time 0.05x10, feature 0.05x10)")
    if args.freeze_encoder:
        model.freeze_encoder()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"encoder frozen: {n_train / 1e6:.1f}M trainable parameters")
    model.train()

    collate = Collator(processor, group_index)
    gen = torch.Generator().manual_seed(args.seed)
    workers = 0 if args.streaming else args.workers
    sampler = None
    if (args.method == "dro" and args.dro_sampling == "balanced") or (args.method == "erm" and args.balanced):
        from torch.utils.data import WeightedRandomSampler
        w = [1.0 / n_g[train.group_of[s]] for s in train.spk]
        sampler = WeightedRandomSampler(w, num_samples=len(train), replacement=True, generator=gen)
        print(f"{args.method.upper()}: group-balanced sampling over {G} groups")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler,
                              collate_fn=collate, num_workers=workers, generator=gen,
                              drop_last=len(train) > args.batch_size,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=workers)

    probe_batches, probe_eta = [], None
    if args.dro_signal == "probe":
        # Precompute probe features once (CPU, fp16): re-extracting them every update
        # would cost more than the probe forward pass itself.
        probe = Grouped(ed.Utterances(probe_speakers, streaming=args.streaming,
                                      max_utts_per_speaker=args.probe_utts_per_speaker,
                                      seed=args.subset_seed), group_of)
        idx = list(range(len(probe)))
        for i in range(0, len(idx), args.batch_size):
            f, l, g = collate([probe[j] for j in idx[i:i + args.batch_size]])
            probe_batches.append((f.half(), l, g))
        probe_eta = args.probe_eta if args.probe_eta is not None else args.eta * args.probe_every
        pc = probe.group_counts()
        print(f"probe signal: {len(probe)} utts from {len(probe_speakers)} speakers, update every "
              f"{args.probe_every} steps, eta {probe_eta:g}; per group: "
              + ", ".join(f"{g} {pc.get(g, 0)}" for g in group_names))
        if any(pc.get(g, 0) == 0 for g in group_names):
            raise SystemExit("some group has no probe utterances")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, min(args.warmup, args.max_steps // 10 or 1),
                                            args.max_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    q = torch.ones(G, device=dev) / G
    adj = torch.tensor([args.dro_adj / math.sqrt(max(n_g.get(g, 1), 1)) for g in group_names],
                       device=dev)

    out_dir = ed.ROOT / "checkpoints" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"args": vars(args), "select": select, "groups": group_names, "history": []}
    best, bad_evals, step, t0 = float("inf"), 0, 0, time.time()
    running = []
    oom_skips = 0
    if dev == "cuda":
        # On Windows, a process that outgrows GPU memory silently spills into system RAM
        # and slows to a near halt (two runs froze this way on 12/1-12/2). Cap it so an
        # oversized batch raises OutOfMemoryError instead (handled below).
        torch.cuda.set_per_process_memory_fraction(0.9)
    tr_sum = torch.zeros(G, device=dev)  # per-group training loss since the last eval
    tr_cnt = torch.zeros(G, device=dev)

    done = False
    while not done:
        for feats, labels, groups in train_loader:
            feats, labels, groups = feats.to(dev), labels.to(dev), groups.to(dev)
            try:
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    losses = per_example_loss(model, feats, labels)
                if args.method == "dro":
                    g_loss, counts = group_means(losses, groups, G)
                    present = counts > 0
                    with torch.no_grad():
                        if args.dro_signal == "train":
                            q_new = q * torch.exp(args.eta * (g_loss + adj) * present)
                            q_new = q_new / q_new.sum()
                        else:
                            q_new = q  # updated from the probe speakers below
                    loss = (q_new * g_loss * present).sum()
                else:
                    loss = losses.mean()
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
            except torch.OutOfMemoryError:
                # batch too large for the memory cap: drop it (q untouched) rather than
                # let Windows spill GPU memory into system RAM and crawl for hours
                del feats, labels, groups
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                oom_skips += 1
                print(f"  out of memory: skipped a batch (total skipped {oom_skips})")
                continue
            if args.method == "dro":
                q = q_new
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running.append(float(losses.detach().mean()))
            with torch.no_grad():
                tr_sum.index_add_(0, groups, losses.detach().float())
                tr_cnt.index_add_(0, groups, torch.ones_like(losses, dtype=torch.float))

            if probe_batches and step % args.probe_every == 0:
                p = evaluate_loss(model, [(f.float(), l, g) for f, l, g in probe_batches], G, dev, amp)
                with torch.no_grad():
                    q = q * torch.exp(probe_eta * (torch.tensor(p["per_group"], device=dev) + adj))
                    q = q / q.sum()
                log.setdefault("probe", []).append({"step": step, "per_group": dict(zip(group_names, p["per_group"])),
                                                    "q": dict(zip(group_names, q.tolist()))})

            if step % 50 == 0 or step == args.max_steps:
                print(f"step {step} loss {np.mean(running):.3f} ({time.time() - t0:.0f}s)")
                running = []

            if step % args.eval_every == 0 or step == args.max_steps:
                v = evaluate_loss(model, val_loader, G, dev, amp)
                entry = {"step": step, "val_avg": v["avg"], "val_worst": v["worst"],
                         "val_per_group": dict(zip(group_names, v["per_group"])),
                         "q": dict(zip(group_names, q.tolist())),
                         "train_per_group": dict(zip(group_names, (tr_sum / tr_cnt.clamp(min=1)).tolist())),
                         "train_count_per_group": dict(zip(group_names, tr_cnt.tolist()))}
                tr_sum.zero_()
                tr_cnt.zero_()
                log["history"].append(entry)
                if args.save_every_eval:
                    model.save_pretrained(out_dir / f"step{step}")
                    processor.save_pretrained(out_dir / f"step{step}")
                metric = v[select]
                improved = metric < best
                print(f"  eval step {step}: val avg {v['avg']:.3f} worst {v['worst']:.3f}"
                      f"{'  * best' if improved else ''}")
                if args.method == "dro":
                    top = sorted(entry["q"].items(), key=lambda kv: -kv[1])[:3]
                    print("  q top:", ", ".join(f"{g} {w:.3f}" for g, w in top))
                if improved:
                    best, bad_evals = metric, 0
                    log["best_step"] = step
                    model.save_pretrained(out_dir)
                    processor.save_pretrained(out_dir)
                else:
                    bad_evals += 1
                log["oom_skips"] = oom_skips
                (out_dir / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
                if dev == "cuda":
                    torch.cuda.empty_cache()  # release eval/save buffers before training resumes
                if bad_evals >= args.patience:
                    print(f"early stop: no improvement in {args.patience} evals")
                    done = True
            if done or step >= args.max_steps:
                done = True
                break

    print(f"best step {log.get('best_step')} ({select} val loss {best:.3f}); saved to {out_dir}")


if __name__ == "__main__":
    main()
