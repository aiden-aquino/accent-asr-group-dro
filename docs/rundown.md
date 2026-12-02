# Project rundown: what happened, what broke, what we found

For Aiden and Josh, to get on the same page before the 12/3 checkpoint. Covers 11/29 to the morning of 12/2.
**Status:** all experiments complete (12/2 13:35). Items marked *pending* fill in then.

---

## 1. The project in one paragraph

We fine-tune Whisper-base so it serves accent groups more equally. The method is **Group DRO** (Sagawa et al., 2020): during training it keeps a weight per group and pushes weight toward whichever group currently has the highest training loss; batches are drawn group-balanced. Our original twist was to make it **label-free**: replace accent labels with speaker clusters (k-means on ECAPA speaker embeddings). Four conditions: (1) ERM, plain fine-tuning; (2) Group DRO + true accent groups; (3) Group DRO + clusters; (4) Group DRO + random groups. The metric is word error rate (WER) per accent group on held-out speakers, especially the **worst group** and the **gap** between the worst and best groups.

**Working research question (new):** *When does Group DRO close accent gaps in fine-tuned Whisper, and why doesn't it here?* Working title: *Why Group DRO Doesn't Close Accent Gaps in Whisper (and What Label-Free Groups Reveal).*

## 2. What happened, in order

| When | What |
|---|---|
| 11/29 | GL66 set up (CUDA PyTorch, EdAcc downloaded). Zero-shot baseline. ECAPA clustering: clusters split by **sex**, not accent. Added label-free sex removal; clusters still didn't match accents. |
| 11/30 AM | 12 EdAcc runs (4 conditions × 3 seeds). All Group DRO variants looked worse than ERM. Found **repetition loops** inflating DRO's WER; switched every evaluation to Whisper's temperature fallback. |
| 11/30 | Tried group adjustment (C = 10, 20): no help (but see bug 1). Added **Common Voice** (CV) English for many speakers per group. |
| 11/30 night | 6 CV runs. Laptop **slept at 2:20 AM** and froze one run. |
| 12/1 AM | Found the **Group DRO sampling bug** (bug 1). Every Group DRO result up to then was invalid. Fixed; reran. |
| 12/1 midday | Fixed DRO, seed 0: clearly worse than ERM on EdAcc; within noise on CV. Decided to **explain the EdAcc failure** first. |
| 12/1 15:52 | **Laptop crashed** (WHEA hardware error) with two training jobs on the GPU at once, after hours on Balanced fans. From then on: one strictly sequential queue, fans on max. |
| 12/1 16:09 → 12/2 00:52 | Overnight diagnosis queue: DRO seeds 1–2, speaker-count test, balanced ERM, every-step test, step-size sweep, SpecAugment (section 6). |
| 12/2 00:52 | C drive briefly ~1 GB free; the DRO + SpecAugment run froze (bug 10). Not noticed until 07:29. |
| 12/2 07:30 → | Restarted as `run_day.ps1`: scored the frozen run's saved checkpoint, group adjustment C = 5, then clusters/random seeds 1–2, CV seed 2, Whisper-encoder clustering. |

## 3. Bugs and problems

| # | Problem | Effect | Fix | Status |
|---|---|---|---|---|
| 1 | **Group DRO sampling bug.** The weight update `q_g ← q_g·exp(η·loss_g)` ran only on batches containing group g. With batch size 16 and 10–14 groups, big groups are in almost every batch and small ones in ~25–50%, so weight drifted to the **biggest** groups regardless of difficulty, and the group adjustment (also gated) did nothing. | **All Group DRO results before 12/1 ~10:00 are invalid** (EdAcc 11/30, CV overnight, both adjustment experiments). | DRO now draws **group-balanced batches**, matching Algorithm 1's uniform group sampling. ⚠ Josh: check whether Sagawa's released code does the same. Old results kept in `outputs/dro_natural_sampling/`. | Fixed, all rerun |
| 2 | **Repetition loops.** Greedy decoding made a few clips repeat a word up to the 200-token cap. DRO models looped 2–3× more. | Inflated DRO WER by several points. | Whisper's standard **temperature fallback** for every model. Greedy results kept in `outputs/greedy/`. | Fixed |
| 3 | **Normalizer crash** (checkpoints lacked Whisper's normalizer file). | First eval failed. | Always use the base model's normalizer. | Fixed |
| 4 | **Curly apostrophes (CV).** | 2 false errors per contraction. Caught before any real CV run. | `cv_text()` straightens apostrophes. | Fixed |
| 5 | **Dataset-switch name clash** (`DATASET`). | EdAcc data failed to load in one run. | Renamed `HF_DATASET`. | Fixed |
| 6 | **Laptop slept overnight.** | ~4.5 h lost. | `keep_awake()` while running. | Fixed |
| 7 | **PowerShell alias clash** (`R`). | Queue didn't start. | Renamed `New-Run`. | Fixed |
| 8 | **EdAcc audio is 32 kHz.** | Would have garbled training. | Resample to 16 kHz. | Fixed early |
| 9 | **Two GPU jobs at once → WHEA crash** (a waiter I wrote started a second job). | Laptop crashed 12/1 15:52; no results lost. | One sequential queue; every queue checks no other training job is alive; fans on max; heat/hardware-error watch. | Fixed |
| 10 | **Run froze overnight** right after saving a checkpoint, as the C drive hit ~1 GB free (Windows page file grew). | ~6.5 h of queue time lost; DRO + SpecAugment scored from its step-1500 checkpoint instead of finishing. | Freed 2.2 GB (deleted the already-scored step checkpoints); watch now alarms on low disk and on no training progress for 15 min. `train.py` also caps GPU memory at 90%, skips an out-of-memory batch, and empties the cache after each eval. | Fixed |
| 11 | **Misread stall (morning of 12/2).** Run logs are written through a buffered pipe and can go quiet for minutes while training continues. I killed a healthy group-adjustment run once (~20 min lost). | No results affected. | Progress is now read from `checkpoints/<run>/train_log.json`, rewritten every eval. | Fixed |

## 4. Design decisions and why

- **EdAcc as the main dataset:** conversational English, mostly non-native speakers, 10 broad first-language (L1) groups so each has ≥1 test speaker. Only 5–14 training speakers per group, which turned out to be central.
- **Each condition early-stops on its own grouping** (DRO on worst-group val loss, ERM on average val loss), so the cluster condition never sees accent labels.
- **Sex removal for clusters:** label-free (k = 2 centroid direction projected out).
- **Common Voice** for many speakers per group (14 English varieties, 20 test speakers each), plus a **few-speakers control** (exactly 9 speakers per group, same total audio). Its groups are English *varieties*, not L1s; say so on the poster.
- **Fallback decoding for all evaluations** (bug 2).
- **12/1: focus on explaining the EdAcc failure**, then CV seed 2 if time allows (now running).
- **Dropped:** frozen-encoder runs (they tested a memorization hypothesis that was rejected, section 6).

## 5. Results

### EdAcc (test WER %, 18 held-out speakers)
| Condition | Seeds | Overall | Worst group | Worst excl. South Asian* | Gap |
|---|---|---|---|---|---|
| Zero-shot | – | 28.7 | 46.4 | 38.1 | 29.3 |
| ERM | 3 | 23.1 ± 0.1 | 36.7 ± 0.7 | 29.8 ± 0.4 | 24.1 ± 1.2 |
| ERM, group-balanced batches | 3 | 23.7 ± 0.2 | 36.5 ± 2.0 | 31.1 ± 0.6 | 23.3 ± 1.3 |
| **Group DRO, true labels** | 3 | **24.1 ± 0.4** | **38.8 ± 1.2** | **31.2 ± 0.5** | 25.0 ± 0.9 |
| Group DRO, clusters (sex removed) | 3 | 24.2 ± 0.6 | 39.9 ± 2.1 | 31.2 ± 1.6 | 26.6 ± 2.5 |
| Group DRO, random groups | 3 | 23.9 ± 0.2 | 37.2 ± 1.8 | 31.0 ± 0.5 | 24.3 ± 1.8 |

**Which groups DRO uses doesn't matter:** true accent labels, label-free clusters and random groups (true group sizes, shuffled labels) all land at ~24.0 overall and ~31 worst-excl-SA, the same as balanced ERM. Random − true per seed: −0.9, +0.3, 0.0; clusters − true: +0.2, +0.5, −0.2. Every DRO variant is worse than ERM overall on every seed (intervals above 0).

*The worst group is always South Asian, which has **one** test speaker, so we also report the worst group without it.

DRO-true − ERM per seed, overall (95% interval from resampling test speakers): **+1.6 [1.2, 1.9], +0.6 [0.4, 0.8], +0.7 [0.2, 0.9]**: worse on every seed. Worst excl. SA: +2.4, +0.7, +1.2. In plain terms: ~340 more wrong words out of 34,106, giving back about a sixth of what fine-tuning gained over zero-shot.

**Rescue attempts (seed 0; ERM 22.9 / 36.0 / 29.4):**
| Variant | Overall | Worst | Excl. SA |
|---|---|---|---|
| DRO, step size η = 0.001 (weights stay ≈ equal) | 24.3 | 40.3 | 31.5 |
| DRO, η = 0.01 (default) | 24.5 | 39.0 | 31.7 |
| DRO, η = 0.1 (85% of weight on African & Caribbean) | 26.6 | 43.4 | 34.7 |
| DRO + group adjustment C = 5 | 24.5 | 40.8 | 32.0 |
| DRO + SpecAugment (step-1500 checkpoint, bug 10) | 24.4 | 40.6 | 31.5 |
| ERM + SpecAugment (baseline for the row above) | 23.1 | 37.5 | 30.1 |
| DRO at every saved step 250–2000 (best possible, picked on test) | 23.6–24.4 | 35.7–40.8 | 30.4–31.5 |

None beats ERM.

**Held-out-speaker DRO (our modification, seed 0):** 18 training speakers (2 per group, 1 in the two smallest) held out as a probe set; DRO's weights follow each group's loss on those unseen speakers instead of training loss. Compared with ERM trained on the same 68 speakers:
| Variant | Overall | Worst | Excl. SA |
|---|---|---|---|
| ERM, same 68 speakers (matched baseline) | 23.6 | 38.0 | 30.7 |
| Held-out-speaker DRO, balanced batches | 24.5 (+0.9 [0.5, 1.3]) | 37.2 | 32.9 (+2.3) |
| Held-out-speaker DRO, natural batches | 23.9 (+0.3 [−0.1, +0.6], n.s.) | 36.7 | 31.5 (+0.8) |

Natural batches remove most of the cost (−0.65 vs balanced, matching the balanced-sampling cost above) but the reweighting still adds nothing. The weights still miss the hardest group (South Asian q ≈ 0.04; African & Caribbean 0.42, which got *worse*). Three disjoint sets of unseen speakers (probe, val, test) disagree on which groups are hardest (Spearman 0.37, 0.38, 0.62): with 1–3 speakers per group, any sample ranks groups by its individuals, not by accent.

### Common Voice (test WER %, 280 held-out speakers, 20 per group)
| Condition | Seeds | Overall | Worst group (Hong Kong) | Gap |
|---|---|---|---|---|
| Zero-shot | – | 12.7 | 20.4 | 13.6 |
| ERM | 0, 1, 2 | 12.8 / 12.6 / 12.7 | 20.8 / 19.9 / 20.2 | 12.2 / 12.1 / 11.6 |
| Group DRO, true | 0, 1, 2 | 13.3 / 13.4 / 13.2 | 20.3 / 21.0 / 20.3 | 11.4 / 11.7 / 11.5 |
| Group DRO, clusters | 0 | 13.3 | 20.6 | 11.7 |
| Group DRO, random | 0 | 13.3 | 20.8 | 12.1 |
| ERM, 9 spk/group | 0, 1, 2 | 13.1 / 13.4 / 13.2 | 19.8 / 20.6 / 20.4 | 11.4 / 11.7 / 11.9 |
| Group DRO, 9 spk/group | 0, 1, 2 | 13.8 / 13.8 / 13.6 | 20.6 / 20.8 / 21.1 | 11.7 / 11.7 / 12.2 |

Fine-tuning barely changes CV (Whisper is near its ceiling on clean read speech). DRO − ERM, mean of 3 seeds (overall / worst / gap): many speakers +0.6 / +0.2 / −0.5; 9 speakers per group +0.5 / +0.6 / +0.2. **Averaged over seeds, all 14 groups are worse under DRO in both settings.** The small gap narrowing with many speakers is leveling down: easy groups get worse slightly more (New Zealand +1.0) than the hardest (Hong Kong +0.2); no group improves.

### Clustering (label-free groups)
| | ARI vs. accent groups | ARI vs. sex |
|---|---|---|
| EdAcc, ECAPA, k = 10 | 0.040 | 0.162 |
| EdAcc, sex removed | 0.041 | 0.023 |
| CV, ECAPA, k = 14 | 0.057 | 0.064 |
| CV, sex removed | 0.052 | 0.019 |
| EdAcc, Whisper-base encoder, best layer (L3, sex removed) | 0.079 | 0.143 |
| EdAcc, Whisper-base encoder, other layers | 0.006–0.042 | 0.05–0.22 |

(ARI 0 = chance, 1 = perfect.) Removing sex works on ECAPA (sex ARI → ~0.02) but accent stays at chance. Whisper's own encoder does no better at clustering.

**Is accent in there at all?** A linear classifier trained on train speakers' embeddings to predict accent group, tested on the 36 val + test speakers (10 groups; always guessing the largest group scores 0.17):
| Embedding | Accent accuracy |
|---|---|
| ECAPA | 0.42 |
| Whisper layers 0–2 | 0.19–0.39 |
| **Whisper layers 3–4** | **0.56** |
| Whisper layers 5–6 | 0.44–0.53 |

Accent *is* present and decodable, best in Whisper's middle layers, but it is a minor direction next to voice and sex, so unsupervised clustering can't find it. (36 test speakers: 0.56 = 20 correct.)

## 6. Why does Group DRO fail on EdAcc?

Each candidate cause made a prediction we tested.

| # | Cause | Test | Result | Verdict |
|---|---|---|---|---|
| A | **Noise** | 3 seeds, speaker-bootstrap intervals | Worse on every seed, intervals above 0 | **Ruled out** |
| B | **Lower loss, but not fewer errors** | Val loss per group, DRO vs. ERM | DRO's val loss is *higher* in 9, 9, 10 of 10 groups | **Ruled out**: it fails on its own objective for new speakers |
| C | **Bad checkpoint choice** | Test WER at every saved step | No step beats ERM, even picked with hindsight | **Ruled out** |
| D | **Bad tuning** | η = 0.001, 0.1; group adjustment; SpecAugment | Smaller η no better; larger η much worse; adjustment and SpecAugment no change | **Ruled out** |
| E | **Group-balanced sampling over-trains small groups** | Balanced ERM: DRO's batches without its weights, 3 seeds | Costs **+0.6 overall on every seed** (intervals above 0) and nearly all of DRO's worst-excl-SA cost. Same val–train loss gap as DRO; largest gaps always in the two smallest groups (Vietnamese, South Asian) | **Supported: the main identified cost** |
| F | **Reweighting aims at the wrong groups** | What DRO's weights track (`analyze_dro.py` cause 2b) | EdAcc: training loss tracks the group's number of training speakers (Spearman **+0.97**, p < 0.0001; utterances +0.90); weights track training loss (+0.73) but not real difficulty (+0.25, n.s.). Hardest group (South Asian) gets q ≈ 0.05; Vietnamese has low training loss (0.48) but the highest val loss (1.04). CV: with exactly 9 speakers per group (equal sizes) DRO misaims too (+0.29/+0.36/+0.41, n.s.; Southern Africa, 8th hardest, gets 0.19–0.21 every seed); with many speakers the weights stay near equal (max ≈0.10 vs 0.07) and follow difficulty only loosely (+0.51/+0.53/+0.08) | **Supported** |
| G | **Upweighting doesn't transfer to new speakers of that group** | η = 0.1 concentrates 85% of weight on one group | That group (African & Caribbean) got *worse*: 29.4 → 34.7; every group got worse | **Supported** (2 test speakers in that group, so direction more than size) |
| H | **Accent explains little of who Whisper struggles with** | Share of per-speaker WER variance (CV, 280 speakers) | Accent **18%** (chance 5%); sex **3%**; accent + sex 22% | **Supported** |
| K | **True accent labels carry information DRO can use** | DRO with true labels vs. label-free clusters vs. random groups, 3 seeds each | All three ≈ 24.0 overall, ≈ 31 excl. SA, same as balanced ERM | **Rejected**: the grouping doesn't matter; the cost is the balanced sampling |
| L | **The misaiming is fixable with a better signal** | Held-out-speaker DRO: weights from unseen speakers' loss | No gain over matched ERM; still ignores South Asian; probe/val/test speaker sets disagree on group difficulty | **Rejected**: at 1–3 speakers per group no sample identifies the hard accents |
| I | **Memorizes few distinct voices** | 3 speakers/group vs. all speakers capped at 60 utterances, same audio, 2 seeds | DRO's penalty the same either way (+0.65 vs. +0.6 overall) | **Rejected** |
| J | **Sex is the real driver** | As H | 3% vs. 18% on CV. EdAcc shows the reverse direction (women higher WER) but with 18 speakers; treat as small-sample | **Rejected** (for WER) |

**The story in one paragraph (draft for the poster):** Group DRO assumes that accent groups drive recognition errors, that training loss identifies the hardest group, and that upweighting a group helps its new members. In accented speech with a strong pretrained model, none holds. Its group-balanced sampling over-trains small groups, which is the main measurable cost (+0.6 points on every seed). Its reweighting is steered by training loss, which with few speakers per group tracks group size, not difficulty, so it ignores the hardest groups. Even concentrated on one group it helps no new speaker. And where DRO aims correctly (Common Voice, many speakers), accent explains only 18% of between-speaker differences, so there is little for it to fix. Every standard fix (step size, group adjustment, augmentation, stopping point) leaves it behind plain fine-tuning.

## 7. What we can say

**Claims the evidence supports:**
1. Whisper-base has large, persistent accent gaps: ~29 points between EdAcc L1 groups zero-shot; ~14 between CV English varieties.
2. On EdAcc, Group DRO with true labels is reliably worse than plain fine-tuning: +1.0 overall, +2.1 worst group (+1.4 excl. the one-speaker group), 3 seeds, and no step size, group adjustment, augmentation or stopping point fixes it.
3. Most of the cost comes from group-balanced sampling; the reweighting buys nothing and, when strong, hurts every group including the one it favours. True accent labels do no better than label-free clusters or random groups (3 seeds each).
4. With few speakers per group, DRO's training-loss signal tracks group size or individual speakers, not difficulty, so it targets the wrong groups (EdAcc; CV with 9 speakers per group). With many speakers its weights barely differentiate and follow difficulty only loosely; either way, no group improves (CV: all 14 groups worse, 3 seeds). A narrower gap there is leveling down, not a fairness gain.
5. Accent explains ~18% of per-speaker difficulty (CV); sex ~3%. Neither ECAPA nor Whisper's own encoder clusters by accent (ARI ≤ 0.08), although accent is linearly decodable from both (up to 56% accuracy on 10 groups from Whisper's middle layers vs. 17% chance): present, but a minor direction next to voice and sex.
6. Methods note: online Group DRO with many groups and small batches needs group-balanced sampling, or its weights track group size (bug 1).

**Claims to avoid:**
- "Group DRO helps with many speakers" or "narrows the gap": the gap narrows only because every group gets worse (3 seeds).
- "DRO memorizes individual voices": tested and rejected.
- "Group DRO doesn't work" in general: only *for this setup* (Whisper-base, small fine-tuning sets, one learning rate, early stopping).
- Effect sizes carrying over between datasets: the mechanism replicates across conversational non-native speech (EdAcc) and read English varieties (CV); the numbers are dataset-specific.
- Anything based on the pre-12/1 Group DRO results.
- ⚠ Any statement about what Sagawa et al. found (e.g. that Group DRO needs strong regularization to generalize): verify against the paper first.

## 8. Limitations
- EdAcc: 18 test speakers, 1–3 per group; the worst group is one person. Correlations across 10 groups rest on 10 points.
- Seeds: 3 for the main EdAcc comparison; most rescue attempts are seed 0 only; CV seeds share one speaker split.
- CV groups are English varieties, not L1s; Whisper is near its ceiling there.
- Whisper-base only; one learning rate.
- DRO + SpecAugment was scored from an unfinished run (bug 10).

## 9. Improvement ideas (your call)
- **Weakly supervised groups:** a few accent labels + Whisper middle-layer features (accent is decodable there) could give better label-free-ish groups; untested.
- **Bigger Whisper zero-shot audit** (small/medium, <1 h): does scale shrink accent gaps?
- **Per-speaker figure:** which test speakers DRO hurt vs. their group's training-speaker count (free).
- **New CV splits** with different speakers (~2 h each) to make CV seeds independent.

## 10. Who does what
**Aiden:** review this and the Wednesday results; decide final claims and title; checkpoint report numbers/figures; README "how we used AI" update (Claude ran and helped analyze the experiments, and introduced bugs 1, 5, 9 and 11).
**Josh:** bibliography summaries (in your own words: course honor code); draft the report's question/setup sections; check whether Sagawa et al.'s released code samples groups uniformly; reread Sagawa's section on regularization and small groups (⚠ claims above); start the poster layout; get added as a GitHub collaborator.

## 11. Where things are
- Code: branch `dro-fix-and-common-voice` on GitHub (not yet merged into `main`; latest scripts not yet pushed).
- Decisions and the running log: `docs/project_context.md`.
- Results: `outputs/<run>_test.json` (per-group WER) and `outputs/<run>_test_utts.jsonl` (every transcript). Analysis: `python src/analyze_dro.py` → `outputs/analysis/summary.json` (sections: seeds, cause 2/2b weights, cause 4 loss vs. WER, cause 5/5b accent vs. sex, cause 1a/1b gaps and speaker count, cause 3 steps).
- Queues: `run_master.ps1` (12/1 night), `run_day.ps1` (12/2), `run_cv.ps1` (CV). Logs in `logs/`.
- Whisper-encoder clustering and accent probe: `src/cluster_whisper.py` → `outputs/analysis/whisper_clusters.json`.
- Held-out-speaker DRO: `train.py --probe-speakers 2 --dro-signal probe`; queue `run_probe.ps1`.
- Common Voice data and splits: `data/cv/` (not in git; the licence forbids re-sharing).
