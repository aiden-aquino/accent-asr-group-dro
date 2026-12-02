# Why Group DRO doesn't close accent gaps in Whisper: our findings

For Aiden and Josh: the full story of what we found, in the order we'd tell it on the poster, with the evidence behind each claim. Process, bugs and timeline live in [rundown.md](rundown.md); the running log is [project_context.md](project_context.md). Every number here comes from `figures/story_data.json`, produced by `python src/make_story_figures.py`; figures are in [`figures/`](../figures/).

Status: all experiments complete (12/2/2026).

---

## 1. The question

Speech recognizers serve some accents worse than others. **Group DRO** (Sagawa et al., 2020) is the standard method for "make the worst group better": during fine-tuning it keeps a weight per group, raises the weight of whichever group currently has the highest *training* loss, and draws group-balanced batches. It needs group labels; our original twist was to replace accent labels with **label-free groups** (clusters of speaker embeddings).

**Research question:** *When does Group DRO close accent gaps in fine-tuned Whisper, and why doesn't it here?*

## 2. Setup

| | |
|---|---|
| Model | Whisper-base (74M), fine-tuned, lr 1e-5, batch 16, early stopping on validation loss (worst-group for DRO, average for ERM) |
| Main dataset | **EdAcc**: conversational English, mostly non-native speakers; 10 first-language groups; 86 train / 18 val / 18 test speakers (5–14 training speakers per group; South Asian has **one** test speaker) |
| Second dataset | **Common Voice** English (read speech, 14 English varieties): many speakers per group (up to 120) and a control with exactly 9 per group at the same total audio; 280 test speakers (20 per group) |
| Conditions | ERM (plain fine-tuning); ERM with group-balanced batches; Group DRO with true accent labels; with label-free clusters (ECAPA, sex direction removed); with random groups |
| Metric | Word error rate (WER) per group on held-out speakers: overall, worst group, worst group excluding the one-speaker South Asian group, gap; 3 seeds; 95% intervals by resampling test speakers |

## 3. Result: Group DRO never helps

**EdAcc, mean of 3 seeds (Figure 1):**

| Condition | Overall | Worst (South Asian, 1 speaker) | Worst excl. South Asian | Gap |
|---|---|---|---|---|
| Zero-shot Whisper | 28.7 | 46.4 | 38.1 | 29.3 |
| ERM | **23.1** | 36.7 | **29.8** | 24.1 |
| ERM, balanced batches | 23.7 | 36.5 | 31.1 | 23.3 |
| DRO, true labels | 24.1 | 38.8 | 31.2 | 25.0 |
| DRO, clusters | 24.2 | 39.9 | 31.2 | 26.6 |
| DRO, random groups | 23.9 | 37.2 | 31.0 | 24.3 |

- Every DRO variant is **worse than ERM overall on every seed**, with every 95% interval above zero (Figure 2). DRO with true labels: +1.6 [1.2, 1.9], +0.6 [0.4, 0.8], +0.7 [0.2, 0.9].
- About +1.0 point overall ≈ 340 more wrong words out of 34,106: a sixth of what fine-tuning gained over zero-shot.
- **True labels, clusters and random groups are indistinguishable** (random − true: −0.9, +0.3, 0.0). Knowing the real accent groups gives DRO nothing.

**Common Voice, mean of 3 seeds (Figure 8):** DRO − ERM overall +0.6 (many speakers) and +0.5 (9 per group). **All 14 groups get worse** in both settings. With many speakers the gap narrows slightly (−0.5), but only because easy groups get worse a bit more (New Zealand +1.0) than the hardest (Hong Kong +0.2): **leveling down, not a fairness gain**.

## 4. It isn't the setup (Figure 3)

| Possible excuse | Test (seed 0) | Result vs ERM (overall) |
|---|---|---|
| Stopped at the wrong time | Test WER at every saved step, 250–2000 | 23.6–24.4 at every step vs ERM 22.9; even the best step picked with hindsight loses |
| Wrong step size | η = 0.001 and η = 0.1 (default 0.01) | +1.4 and **+3.7** |
| Needs the paper's small-group fix | Group adjustment C/√n, C = 5 | +1.5 |
| Needs augmentation (regularization) | SpecAugment, vs ERM + SpecAugment | +1.4 |
| Lower loss but not lower WER | Val loss per group, DRO vs ERM, 3 seeds | DRO's val loss is **higher** in 9, 9, 10 of 10 groups: it fails its own objective on new speakers |

## 5. Why it fails

### 5a. Most of the cost is group-balanced sampling (Figure 4)
Group DRO gives every group equal training time, so small groups' few recordings are repeated over and over. ERM with the same balanced batches, but no reweighting, costs **+0.6, +0.7, +0.6** overall (all intervals above zero) and nearly all of DRO's worst-group-excl-SA cost (31.1 vs 31.2). The reweighting on top adds +1.0, −0.1, +0.1. This is also why true labels, clusters and random groups end up in the same place: balanced sampling is what they share. The held-out-speaker experiment (5d) confirms it independently: switching it to natural batches saved 0.65 [0.2, 1.0].

### 5b. The reweighting aims at the wrong groups (Figure 5)
DRO steers by training loss. On EdAcc:
- training loss tracks how many training speakers a group has: **Spearman +0.97** (p < 0.001; utterances +0.90): small groups are easy to fit, so they look "solved";
- DRO's weights track training loss (+0.73, p = 0.02), but **not real difficulty** (ERM test WER, +0.25, n.s.);
- the hardest group, South Asian, gets weight ≈ 0.05; Vietnamese has one of the lowest training losses (0.48) but the highest loss on new speakers (1.04); African & Caribbean (12 speakers) gets 0.31.

On Common Voice with exactly 9 speakers per group (equal sizes), DRO again fixates on one non-hard group: Southern Africa (8th hardest) gets 0.19–0.21 on every seed. With many speakers, its weights barely move from equal (max ≈ 0.10 vs 0.07) and follow difficulty only loosely (+0.51, +0.53, +0.08).

### 5c. Upweighting a group doesn't help its new speakers (Figure 6)
At η = 0.1, DRO puts **85%** of its weight on African & Caribbean English. That group's WER goes **up** (29.4 → 34.7), and so does every other group's. Pushing on a group's training speakers doesn't transfer to new speakers of that accent. (2 test speakers in that group, so the direction matters more than the size.)

### 5d. A better signal can't fix the aim at this scale (Figures 3, 7)
We built **held-out-speaker DRO**: 18 training speakers (2 per group, 1 in the smallest) are held out as a probe set, and DRO's weights follow each group's loss on those *unseen* speakers instead of training loss. Against ERM trained on the same 68 speakers (23.6 / 38.0 / 30.7):
- balanced batches: +0.9 [0.5, 1.3] overall; natural batches: +0.3 [−0.1, 0.6] (n.s.), +0.8 worst excl. SA;
- the weights still miss South Asian (≈ 0.04) and favour an easy group (British Isles, 0.22).

The reason (Figure 7): three disjoint sets of unseen speakers (probe, validation, test) **disagree on which accent groups are hardest** (Spearman 0.37, 0.38, 0.62). With 1–3 speakers per group, any sample ranks groups by its individuals, not by accent.

### 5e. Accent explains little of who Whisper struggles with (Figure 9)
On Common Voice (262–280 test speakers, 3 seeds), accent group explains **17–18%** of the variance in per-speaker WER (chance 5%), sex **3–4%**, both together 22%. The rest is individual (voice, recording, speaking style). Even perfectly aimed, accent-group reweighting targets a minor factor, and Whisper is near its ceiling on Common Voice (fine-tuning: 12.7 → 12.7).
EdAcc's 18 test speakers are too few to measure this (chance alone gives 53% with 10 groups); there, women had higher WER than men, the opposite of Common Voice, so we treat it as a small-sample effect.

### The explanation in one paragraph
Group DRO assumes that accent groups drive recognition errors, that training loss identifies the hardest group, and that upweighting a group helps its new members. With accented speech and a strong pretrained model, none of these holds. Its group-balanced sampling over-trains small groups (the main cost, +0.6 on every seed). Its reweighting follows training loss, which with few speakers per group reflects group size or individual speakers rather than accent, and no small set of unseen speakers can fix that, because accent explains only ~18% of between-speaker differences. Concentrating weight on a group hurts even that group. Where there are many speakers, the weights barely move and every group still gets slightly worse.

## 6. Label-free groups (Figure 10)

- **Clusters don't find accent.** k-means on ECAPA speaker embeddings: ARI vs accent 0.04 (EdAcc) / 0.06 (CV); clusters split by sex (ARI 0.16). Removing the sex direction without labels works (sex ARI → 0.02) but accent stays at chance. Whisper's own encoder does no better (ARI 0.01–0.08 across its 7 layers).
- **But accent is in there.** A linear classifier from speaker embedding to accent group, tested on 36 unseen speakers (always guessing the largest group = 17%): ECAPA 42%, **Whisper middle layers (3–4) 56%**. Accent is present and decodable, but it's a minor direction next to voice and sex, so unsupervised clustering picks up voice instead.
- And it wouldn't have mattered here: DRO with true labels does no better than DRO with clusters or random groups (Section 3).

## 7. Hypotheses we tested and rejected

| Hypothesis | Test | Result |
|---|---|---|
| Noise | 3 seeds, intervals | Worse every seed |
| Memorizes a few distinct voices | 3 speakers/group vs all speakers capped at 60 utterances, same audio, 2 seeds (Figure 11) | DRO's cost the same: +0.67 vs +0.59 |
| Sex is the real driver | Variance share (CV) | Sex 3–4% vs accent 17–18% |
| True labels carry information DRO can use | True vs clusters vs random, 3 seeds | Indistinguishable |
| The aim is fixable with a better signal | Held-out-speaker DRO | No gain; unseen-speaker sets disagree |
| The narrower CV gap is a fairness gain | Per-group change | All 14 groups worse |

## 8. What we can claim, and what we can't

**Supported:**
1. Whisper-base has large accent gaps (~29 points between EdAcc groups zero-shot; ~14 between CV varieties).
2. Group DRO, with true labels, clusters or random groups, is reliably worse than plain fine-tuning on EdAcc (+1.0 overall, +1.4 worst-excl-SA, 3 seeds), and no step size, group adjustment, augmentation, stopping point or held-out-speaker signal fixes it.
3. Most of the cost is group-balanced sampling; the reweighting buys nothing, and when strong it hurts every group including the one it favours.
4. With few speakers per group, DRO's training signal tracks group size and individual speakers, not accent difficulty; no small speaker sample identifies the hard accents.
5. Accent explains ~18% of between-speaker differences in WER (sex ~3%); in embeddings it is present but minor, so label-free clustering finds voice and sex.
6. A narrower gap can hide leveling down: on CV every group got worse.
7. Methods note: online Group DRO with many groups and small batches needs group-balanced sampling, or its weights follow group size (our own bug, found and fixed).

**Avoid:**
- "Group DRO doesn't work": only for this setup (Whisper-base, small fine-tuning sets, one learning rate).
- "DRO memorizes individual voices": tested and rejected.
- Carrying effect sizes across datasets: the mechanism replicates; the numbers are dataset-specific.
- ⚠ Any statement about what Sagawa et al. found (e.g. on regularization and small groups) until checked against the paper.

## 9. Limitations
- EdAcc has 18 test speakers (1–3 per group; the worst group is one person); correlations across 10 groups rest on 10 points.
- Most rescue attempts and the held-out-speaker runs are single-seed (seed 0); fine for ruling out large gains, not for small effects.
- Common Voice seeds share one speaker split; its groups are English varieties, not first languages.
- Whisper-base only; one learning rate; DRO + SpecAugment was scored from an unfinished run.

## 10. Future work
- Datasets with many speakers per accent *and* room to improve (non-native, conversational).
- Groups defined by error rather than accent, or per-speaker robustness methods.
- Weakly supervised groups: a few accent labels plus Whisper's middle-layer features, where accent is decodable.
- Larger Whisper models: do accent gaps and these dynamics change with scale?

## Figures
| File | Shows |
|---|---|
| `fig1_main_result.png` | EdAcc overall and worst-excl-SA WER, 5 conditions × 3 seeds |
| `fig2_diff_vs_erm.png` | Per-seed differences from ERM with 95% intervals |
| `fig3_rescue_attempts.png` | Every fix vs its ERM baseline; test WER at every step |
| `fig4_cost_decomposition.png` | ERM → balanced batches → DRO, per seed |
| `fig5_why_it_misaims.png` | Speakers → training loss → DRO weight; weight vs real difficulty |
| `fig6_strong_dro.png` | η = 0.1: 85% weight on one group, every group worse |
| `fig7_unseen_sets_disagree.png` | Group difficulty ranks in probe / val / test speakers |
| `fig8_cv_leveling_down.png` | Common Voice per-group change, many vs 9 speakers |
| `fig9_accent_vs_sex.png` | Share of between-speaker WER variance: accent, sex |
| `fig10_label_free.png` | Cluster ARI and linear-probe accuracy per embedding layer |
| `fig11_speaker_count_test.png` | Few vs many voices at the same audio |
