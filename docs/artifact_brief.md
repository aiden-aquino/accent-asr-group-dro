# Brief: build the results page (Claude artifact)

This file is everything a Claude session needs to build our results page from the GitHub repo alone. It replaces our old page "Group DRO on EdAcc: results (Nov 30)", which shows pre-fix, invalid Group DRO results; that page should not be reused.

## Paste this into Claude (on the other account)

> Read `docs/artifact_brief.md`, `docs/findings.md` and `figures/story_data.json` from https://github.com/aiden-aquino/accent-asr-group-dro on branch `dro-fix-and-common-voice` (raw files: `https://raw.githubusercontent.com/aiden-aquino/accent-asr-group-dro/dro-fix-and-common-voice/<path>`). Then build the results page described in the brief as a Claude artifact: an interactive, chart-driven page of our findings with the evidence behind each one. Use only numbers from `figures/story_data.json` (or the tables in the brief, which are copied from it). Follow the brief's section order, chart specs and constraints. Use your dataviz guidance for colours, hover tooltips, light/dark mode and accessibility. When done, give me the link.

## Audience and tone
- **Readers:** Aiden and Josh (CS 445 project team), possibly our instructor or classmates if we share the link. They know the project; they want the findings and the evidence at a glance.
- **Tone:** plain and exact. Short sentences, numbers with their units and seed counts. Honest about caveats. No hype ("dramatically", "groundbreaking").
- **Title:** "Why Group DRO doesn't close accent gaps in Whisper". Subtitle: "CS 445 project: Aiden Aquino and Josh Fuentes. Results as of Dec 2, 2026."

## Constraints (must follow)
1. **Numbers only from `figures/story_data.json`** (or the tables below, copied from it). Don't compute new statistics or round differently than 1 decimal for WER.
2. **No Common Voice speaker IDs, clip names or anything per-speaker for Common Voice** (licence). Group-level only; story_data.json already respects this.
3. **No statements about what other papers found** (e.g. Sagawa et al. on regularization), except the one-line method definition in Section 1. Those claims are unverified (⚠ in our docs).
4. Say "WER" = word error rate once, then use WER. Always say "excl. South Asian" when showing the worst group without it, and explain why once (one test speaker).
5. Interactive charts (hover tooltip on every mark), legend for ≥ 2 series, one y-axis per chart, a table view or visible labels for every chart, works in light and dark mode. The PNGs in `figures/` show the intended content of each chart; redraw them natively rather than embedding the images.

## Data file guide (`figures/story_data.json`)
WER values are percentages. Keys:
- `edacc_conditions.<cond>.seeds.<0|1|2>.{overall, worst, excl_sa, gap}`: cond ∈ `erm`, `erm_bal`, `dro_true`, `dro_clusternosex`, `dro_random`
- `zeroshot.{overall, worst, excl_sa}`
- `diff_vs_erm.<cond>_seed<s>.{overall, worst, excl_sa}.{diff, ci95}`: difference from ERM, same seed, 95% interval (resampling test speakers)
- `rescue_seed0.<run>.{overall, worst, excl_sa, label}` and `steps_seed0.<step>.{...}`
- `weights_edacc.per_group.<group>.{train_spk, train_utts, erm_wer (fraction), q, train_loss, val_loss}` and `weights_edacc.corr.<pair>.{rho, p}`
- `eta01.<group>.{q, erm_wer, dro_wer}`
- `unseen_sets.<group>.{probe_loss, val_loss, test_wer_erm}`
- `cv.{many, nine}.{per_group_diff, erm_wer, summary_diff.{overall_wer, worst_group_wer, gap_max_min} (per seed), weights_vs_difficulty}`
- `variance_share.<run>.{accent, sex, accent_x_sex}.{share (fraction), chance, p, n_speakers}`
- `whisper_clusters.layers.<0-6>.{raw, sex_removed}.{ari_accent, ari_sex, probe_acc, probe_majority}` and `whisper_clusters.ecapa`
- `speaker_count_test.{spk3_seed0, spk3_seed1, cap60_seed0, cap60_seed1}` = [overall, worst, excl_sa] DRO − ERM

## Page outline (in this order)

### Header: the answer up front
Three hero numbers in a row, then one sentence.
- **+1.0** "points overall WER vs plain fine-tuning (EdAcc, 3 seeds)"
- **14 / 14** "Common Voice accent groups worse under DRO"
- **18%** "of between-speaker WER differences explained by accent"
Sentence: "Group DRO made Whisper slightly worse for every accent group, on two datasets, with true labels, label-free clusters or random groups. We tested why."

### 1. The question and setup
Short text from findings.md §1–2 and a compact setup table (model, datasets, conditions, metric). One sentence defining Group DRO: "keeps a weight per group, raises the weight of the group with the highest training loss, and samples groups equally."

### 2. Result: Group DRO never helps (charts: Fig 1, Fig 2)
- **Chart A (Fig 1):** dot plot, two panels side by side: overall WER and worst-group WER excl. South Asian. x = 5 conditions (ERM, ERM balanced, DRO true labels, DRO clusters, DRO random); one dot per seed, a short line for the mean, mean labelled. ERM conditions in neutral gray, DRO in the primary colour. Optional dashed reference line for zero-shot (28.7 / 38.1) or note it in text.
- **Chart B (Fig 2):** forest plot: rows = condition × seed (12 rows), point = difference from ERM, bar = 95% interval, vertical line at 0. Toggle or two panels: overall / worst excl. SA.
- Evidence box: "All 12 overall intervals are above 0. True labels vs random groups: −0.9, +0.3, 0.0 per seed."

| Condition (mean of 3 seeds) | Overall | Worst (SA) | Excl. SA | Gap |
|---|---|---|---|---|
| Zero-shot | 28.7 | 46.4 | 38.1 | 29.3 |
| ERM | 23.1 | 36.7 | 29.8 | 24.1 |
| ERM, balanced batches | 23.7 | 36.5 | 31.1 | 23.3 |
| DRO, true labels | 24.1 | 38.8 | 31.2 | 25.0 |
| DRO, clusters | 24.2 | 39.9 | 31.2 | 26.6 |
| DRO, random groups | 23.9 | 37.2 | 31.0 | 24.3 |

### 3. It isn't the setup (chart: Fig 3)
- **Chart C:** horizontal bars, each fix's overall WER minus its own ERM baseline (seed 0): DRO default +1.6; η 0.001 +1.4; η 0.1 +3.7; group adjustment +1.5; SpecAugment +1.4 (vs ERM+SpecAugment); held-out-speaker DRO balanced +0.9 and natural +0.3 (vs ERM on the same 68 speakers). Zero line.
- **Chart D:** line chart, DRO test WER at every saved step 250–2000 (overall and worst excl. SA), with dashed ERM reference lines (22.9 and 29.4).
- Evidence box: "DRO's validation loss is higher than ERM's in 9, 9 and 10 of 10 groups (3 seeds), so it fails its own objective on new speakers."

### 4. Why, part 1: balanced sampling is the main cost (chart: Fig 4)
- **Chart E:** slope chart, 3 lines (one per seed) across ERM → ERM balanced → DRO, overall WER. Annotate step sizes: balanced batches +0.6, +0.7, +0.6; reweighting +1.0, −0.1, +0.1.
- Text: equal training time per group repeats small groups' few recordings; it's the one thing all DRO variants share, which is why labels vs clusters vs random don't matter. Natural-batch held-out-speaker DRO saved 0.65 [0.2, 1.0] vs balanced, the same size.

### 5. Why, part 2: the reweighting aims at the wrong groups (charts: Fig 5, Fig 6, Fig 7)
- **Chart F (Fig 5):** three linked scatter plots of the 10 EdAcc groups: (a) training speakers vs training loss (ρ +0.97), (b) training loss vs DRO weight q (ρ +0.73), (c) real difficulty (ERM test WER) vs q (ρ +0.25, n.s.). Highlight South Asian and Vietnamese (hardest) in a contrasting colour; hovering a group highlights it in all three panels. Show ρ and p in each panel title.
- **Chart G (Fig 6):** dumbbell per group, ERM WER → DRO η = 0.1 WER, with q labelled; African & Caribbean q = 0.85 emphasised. Message: the favoured group got worse too (29.4 → 34.7).
- **Chart H (Fig 7):** rank heatmap, 10 groups × 3 sets of unseen speakers (probe loss, val loss, test WER), 1 = hardest, single-hue sequential scale. Caption: Spearman between sets 0.37 / 0.38 / 0.62.
- Common Voice note (text or small chart from `cv.*.weights_vs_difficulty`): with 9 speakers per group, Southern Africa (8th hardest) gets 0.19–0.21 every seed; with many speakers, weights stay near equal and follow difficulty loosely (+0.51, +0.53, +0.08).

### 6. Why, part 3: accent explains little (charts: Fig 9, Fig 8)
- **Chart I (Fig 9):** three bars: share of between-speaker WER variance explained by accent (18%), sex (3%), both (22%); chance shown as a dotted marker per bar; seeds as dots. Common Voice, 262–280 test speakers.
- **Chart J (Fig 8):** horizontal grouped bars, 14 Common Voice groups (hardest first, ERM WER in label): DRO − ERM, mean of 3 seeds, for many vs 9 speakers per group. All positive. Callout: "The gap narrowed slightly with many speakers only because easy groups got worse more: leveling down."

### 7. Label-free groups (chart: Fig 10)
- **Chart K:** two panels across 8 embeddings (Whisper layers 0–6, ECAPA), two series each (as is / sex direction removed): (left) clustering ARI vs accent, all ≤ 0.08; (right) linear-probe accuracy predicting accent for 36 unseen speakers, peak 0.56 at Whisper layers 3–4, ECAPA 0.42, with a dotted line at 0.17 (always guess the largest group).
- Text: accent is present but a minor direction next to voice and sex, so unsupervised clustering can't find it; and true labels didn't help DRO anyway.

### 8. Tested and rejected
Table from findings.md §7 (hypothesis / test / result), plus **Chart L (Fig 11):** DRO − ERM overall for 3 speakers per group vs all speakers capped at 60 utterances (same audio), 2 seeds: means +0.67 vs +0.59.

### 9. What we can and can't claim; limitations; next steps
Two columns: "Supported" (findings.md §8 list) and "Avoid". Then limitations (findings.md §9) and future work (§10) as short bullets.

### Footer
"Data: EdAcc (Sanabria et al., 2023) and Mozilla Common Voice 27.0 English (CC0; no speaker-level data shown). Code and full write-up: github.com/aiden-aquino/accent-asr-group-dro (branch dro-fix-and-common-voice)."

## Design notes
- One primary colour for DRO, neutral gray for ERM baselines, a second colour only where two series need it (e.g. many vs 9 speakers; overall vs excl. SA). Don't colour by rank.
- Every section: claim as the heading (e.g. "Most of the cost is balanced sampling"), chart(s), a 2–4 line evidence box (numbers, seeds, interval, caveat).
- Keep text short; poster-style bullets over paragraphs.
- A "Caveats" chip or note wherever South Asian (1 test speaker) or single-seed results appear.
