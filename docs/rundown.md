# Project rundown: what happened, what broke, what we found

For Aiden and Josh, to get on the same page before the 12/3 checkpoint. Covers 11/29 to 12/1.
**Status: draft.** Sections marked *pending* fill in when the overnight runs finish (~1 AM 12/2).

---

## 1. The project in one paragraph

We fine-tune Whisper-base so it serves accent groups more equally. The method is **Group DRO** (Sagawa et al., 2020): during training it keeps a weight per group and pushes weight toward whichever group currently has the highest loss. Our original twist was to make it **label-free**: replace accent labels with speaker clusters (k-means on ECAPA speaker embeddings). Four conditions: (1) ERM, plain fine-tuning; (2) Group DRO + true accent groups; (3) Group DRO + clusters; (4) Group DRO + random groups, as a sanity check. The metric is word error rate (WER) per accent group on held-out speakers, especially the **worst group** and the **gap** between the worst and best groups.

## 2. What happened, in order

| When | What |
|---|---|
| 11/29 | GL66 set up (CUDA PyTorch, EdAcc downloaded). Zero-shot baseline. ECAPA clustering: clusters split by **sex**, not accent. Added label-free sex removal (`cluster.py --remove-sex`); clusters still didn't match accents. |
| 11/30 AM | 12 EdAcc runs (4 conditions × 3 seeds). All Group DRO variants looked worse than ERM. Found **repetition loops** inflating DRO's WER; switched every evaluation to Whisper's temperature fallback. |
| 11/30 | Tried Sagawa's **group adjustment** (C = 10, 20): no help. Decided to add **Common Voice** (CV) English for many speakers per group. Built the CV pipeline, split, extraction. |
| 11/30 night | 6 CV runs overnight. Laptop **slept at 2:20 AM** and froze one run. |
| 12/1 AM | Found the **Group DRO sampling bug** (section 3). Every Group DRO result up to then was invalid. Fixed it; reran. |
| 12/1 | Fixed DRO, seed 0 on both datasets: on EdAcc it is clearly worse than ERM; on CV the effects are within noise. Decided to **focus on explaining the EdAcc failure** and set CV aside until after the checkpoint. |
| 12/1 evening → night | EdAcc DRO seeds 1–2, then experiments testing why DRO fails (section 6). *pending* |

## 3. Bugs and problems: what each affected, how it was fixed

| # | Problem | Effect | Fix | Status |
|---|---|---|---|---|
| 1 | **Group DRO sampling bug.** The weight update `q_g ← q_g·exp(η·loss_g)` ran only on batches containing group g. With batch size 16 and 10–14 groups, big groups are in almost every batch and small ones in ~25–50%, so weight drifted to the **biggest** groups regardless of difficulty, and the group adjustment (also gated) did nothing. | **All Group DRO results before 12/1 ~10:00 are invalid** (EdAcc 11/30, CV overnight, both adjustment experiments). Our first explanation ("a group's training loss reflects its few speakers") was really this bug and is **withdrawn**. | DRO now draws **group-balanced batches** (every group equally likely), matching Algorithm 1's uniform group sampling. ⚠ Still to check whether Sagawa's released code also does this. Old results kept in `outputs/dro_natural_sampling/` as evidence; `--dro-sampling natural` reproduces them. | Fixed, all rerun |
| 2 | **Repetition loops.** With greedy decoding, a few clips made Whisper repeat a word until the 200-token cap ("okay okay okay…", 200 errors on a 4-word clip). DRO models looped 2–3× more than ERM. | Inflated DRO WER by several points; the 87% WER for the one South Asian test speaker was this. | Whisper's standard **temperature fallback** (compression-ratio threshold) for every model. Greedy results kept in `outputs/greedy/`. | Fixed |
| 3 | **Normalizer crash.** Fine-tuned checkpoints lacked Whisper's spelling-normalizer file, so evaluation crashed. | First ERM eval failed. | Always use the base model's normalizer (also keeps scoring identical across runs). | Fixed |
| 4 | **Curly apostrophes (CV).** CV writes "don’t"; Whisper's normalizer split it into "don t" while expanding the model's "don't" to "do not". | 2 false errors per contraction on CV. Caught in the smoke test, before any real CV run. | `cv_text()` straightens apostrophes. | Fixed |
| 5 | **Dataset-switch name clash.** Adding `--dataset` reused a variable that held EdAcc's Hugging Face name. | EdAcc runs failed to load data (one fixed DRO run failed immediately). CV unaffected. | Renamed to `HF_DATASET`. | Fixed |
| 6 | **Laptop slept overnight** (Windows "System Idle", probably a brief switch to battery). | Froze one CV run; ~4.5 h lost. | Training/eval/clustering now call `keep_awake()` (Windows `SetThreadExecutionState`) while running. | Fixed |
| 7 | **Queue script alias clash.** A helper named `R` clashed with PowerShell's built-in `r` alias. | The queue didn't start; no results affected. | Renamed `New-Run`. | Fixed |
| 8 | **EdAcc audio is 32 kHz** (found in the CPU smoke tests before any training). | Would have made transcripts garbage. | Resample to 16 kHz in `edacc_data.py`. | Fixed early |

Lesson worth stating on the poster: with many groups and small batches, the textbook online Group DRO update quietly favours large groups unless batches are group-balanced.

## 4. Design decisions and why

- **EdAcc as the main dataset:** conversational English, 41 first languages, 122 speakers, no request form. 10 broad first-language (L1) groups so each has ≥1 test speaker. That still leaves only ~8–9 training speakers per group, which turned out to be the crux.
- **Each condition early-stops on its own grouping**, so the cluster condition never sees accent labels.
- **Sex removal for clusters:** ECAPA clusters split by sex; we remove the k = 2 direction without labels. It removed sex but didn't reveal accent.
- **Common Voice added 11/30** to get many speakers per group (14 English varieties, 20 test speakers each). Its groups are English *varieties*, not L1s; say so on the poster. It also has a **few-speakers control** (9 speakers per group, same total audio).
- **Fallback decoding for all evaluations** (bug 2).
- **12/1: focus on EdAcc**, because it has the clear effect; CV resumes after the checkpoint if useful.

## 5. Results

### EdAcc (test WER %, 18 held-out speakers)
| Condition | Seeds | Overall | Worst group | Worst excl. South Asian* | Gap |
|---|---|---|---|---|---|
| Zero-shot | – | 28.7 | 46.4 | 38.1 | 29.3 |
| ERM | 3 | 23.1 ± 0.1 | 36.7 ± 0.7 | 29.8 ± 0.4 | 24.1 ± 1.2 |
| Group DRO, true labels | 1 (*seeds 1–2 pending*) | 24.5 | 39.0 | 31.7 | 24.4 |
| Group DRO, clusters | 1 (*pending*) | 24.8 | 38.8 | 32.9 | 25.0 |
| Group DRO, random | 1 (*pending*) | 23.7 | 36.0 | 30.4 | 22.8 |

*The worst group is always South Asian, which has **one** test speaker, so we also report the worst group without it.

DRO − ERM (seed 0) with a 95% interval from resampling test speakers: DRO-true overall **+1.6 [+1.2, +1.9]** (reliably worse), worst excl. SA +2.4 [+0.1, +2.7]; DRO-clusters overall +1.9 [+1.1, +2.3]; DRO-random overall +0.8 [+0.5, +0.9].

### Common Voice (test WER %, 280 held-out speakers, 20 per group)
| Condition | Seeds | Overall | Worst group (Hong Kong) | Gap |
|---|---|---|---|---|
| Zero-shot | – | 12.7 | 20.4 | 13.6 |
| ERM | 0, 1 | 12.8 / 12.6 | 20.8 / 19.9 | 12.2 / 12.1 |
| Group DRO, true | 0, 1 | 13.3 / 13.4 | 20.3 / 21.0 | 11.4 / 11.7 |
| Group DRO, clusters | 0 | 13.3 | 20.6 | 11.7 |
| Group DRO, random | 0 | 13.3 | 20.8 | 12.1 |
| ERM, 9 spk/group | 0, 1 | 13.1 / 13.4 | 19.8 / 20.6 | 11.4 / 11.7 |
| Group DRO, 9 spk/group | 0, 1 | 13.8 / 13.8 | 20.6 / 20.8 | 11.7 / 11.7 |

- Fine-tuning barely changes CV (12.7 → 12.8): Whisper is near its ceiling on clean read speech.
- The accent gap is real: Hong Kong 20%, Singapore 18%, Malaysia/Philippines ~15% vs. Canada 7–9%.
- DRO's worst-group effect flips sign between seeds (within noise). It narrowed the gap slightly in both many-speaker seeds (−0.8, −0.4) and not with 9 speakers (+0.3, 0.0), and cost ~0.5 overall every time.

### Clustering (label-free groups)
| | ARI vs. accent groups | ARI vs. sex |
|---|---|---|
| EdAcc, ECAPA, k = 10 | 0.040 | 0.162 |
| EdAcc, sex removed | 0.041 | 0.023 |
| CV, ECAPA, k = 14 | 0.057 | 0.064 |
| CV, sex removed | 0.052 | 0.019 |
(ARI 0 = chance, 1 = perfect.) On CV a few clusters do match accents (one is 61/85 India & South Asia), but overall agreement is near chance.

## 6. Why does Group DRO fail on EdAcc?

Each candidate cause makes a prediction we can check.

| Cause | Prediction | Evidence so far | Verdict |
|---|---|---|---|
| **1. Memorizes the few speakers it upweights** | Upweighted groups: train loss falls while loss on new speakers doesn't. DRO hurts more with fewer speakers at the same audio. Balanced ERM (same batches, no DRO weights) also hurts. | DRO raised val loss on new speakers in 9/10 groups (seed 0). Random groups, which mix many speakers, hurt much less than true-label groups. *pending: train-vs-val gaps, 3 vs. all speakers at matched audio, balanced ERM* | *pending* (leading candidate) |
| **2. Protects the wrong groups** | DRO's weights don't line up with which groups are hard. | Top weights went to African & Caribbean (2nd hardest) and Vietnamese (3rd); South Asian (hardest, 1 test speaker) got little. Rank correlation +0.20, weak. *seeds pending* | Partly: it finds some hard groups, not all |
| **3. Bad checkpoint choice** | Val has 1–2 speakers per group, so the stopping point is noisy; some other step would beat ERM. | *pending: DRO tested at every saved step* | *pending* |
| **4. Lower loss but not fewer errors** | DRO lowers loss for hard groups without lowering WER. | Val loss went **up** in 9/10 groups under DRO (seed 0), so loss and WER agree: both worse. | **Ruled out** (seed 0) |
| **5. Accent isn't the main source of difficulty** | Speakers within a group differ more than groups differ. | CV (280 speakers): group explains **18%** of per-speaker WER variance (chance 5%, p = 0.001); 82% is within groups. EdAcc's 18 test speakers are too few to tell. | **Supported:** accent matters, but most difficulty is individual |

## 7. What we can say (draft; final wording after the overnight runs)

**Claims the evidence supports now:**
1. Whisper-base has large, persistent accent gaps: ~29 points between EdAcc L1 groups zero-shot, ~14 between CV English varieties; fine-tuning narrows EdAcc's but leaves CV's.
2. On EdAcc, Group DRO with true labels or clusters makes Whisper **worse** than plain fine-tuning (overall +1.6 points, reliably, seed 0; *confirm with seeds*).
3. Off-the-shelf speaker embeddings (ECAPA) capture sex far more than accent; label-free grouping with them doesn't recover accent groups.
4. Accent group explains only ~18% of per-speaker difficulty (CV), so group-level methods have limited leverage.
5. Methods note: online Group DRO with many groups and small batches needs group-balanced sampling, or its weights track group size.

**Claims to avoid:**
- "Group DRO helps with many speakers": CV effects are within seed noise.
- "Clusters recover X% of the true-label gain": the gain itself is ~0, so the percentage is meaningless.
- "Group DRO doesn't work": only *for this setup* (Whisper-base, ~17–25 h fine-tuning, η = 0.01, early stopping).
- Anything based on the pre-12/1 Group DRO results.

## 8. Limitations
- EdAcc: 18 test speakers, 1–3 per group; the worst group is one person.
- Few seeds (3 at most); CV effects < 1 point are below what we can detect.
- One Group DRO setting (η = 0.01, one learning rate); the bug fix came late.
- CV groups are English varieties, not L1s; Whisper is near its ceiling there.
- Whisper-base only.

## 9. Improvement ideas (not started, your call)
- **Whisper-encoder embeddings for clustering** instead of ECAPA (~1 h, no training): may capture accent better; directly tests the label-free idea.
- **Bigger Whisper zero-shot audit** (small/medium, <1 h): does scale shrink accent gaps?
- **Per-speaker figure:** which test speakers DRO hurt, vs. how many training speakers their group had (free).
- **CV after the checkpoint:** seed 2 for the core runs (~1.5 h); cluster/random seeds (~2 h).

## 10. Who does what
**Aiden:** review this and the overnight results Wednesday; decide final claims; checkpoint report numbers/figures; README "how we used AI" update (Claude ran and helped analyze the experiments and introduced bugs 1 and 5).
**Josh:** bibliography summaries (Veliche & Fung, Radford, Swain); draft the report's question/setup/bug-and-fix sections; check whether Sagawa et al.'s released code samples groups uniformly; reread Sagawa's section on regularization and small groups; start the poster layout; get added as a GitHub collaborator.

## 11. Where things are
- Code: branch `dro-fix-and-common-voice` on GitHub (not yet merged into `main`).
- Decisions and the running log: `docs/project_context.md`.
- Results: `outputs/<run>_test.json` (per-group WER) and `outputs/<run>_test_utts.jsonl` (every transcript); analysis: `python src/analyze_dro.py` → `outputs/analysis/summary.json`.
- Run queues: `run_experiments.ps1` (EdAcc), `run_cv.ps1` (CV), `run_dro_fix.ps1` (fixed-DRO reruns), `run_why.ps1` (why-it-fails experiments).
- Common Voice data and splits: `data/cv/` (not in git; the licence forbids re-sharing).
