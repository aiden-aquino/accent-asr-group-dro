# Project Context Log

A running record of decisions, status, and key takeaways for the team (and for AI assistants helping us).
Last updated: 2026-11-29.

## Deadlines (from the CS 445 course schedule)
| Date | Deadline |
|---|---|
| 10/29 | Topic proposal + preliminary bibliography ✅ |
| **11/19** | **Annotated bibliography + project plan + GitHub repo** |
| 12/03 | Project checkpoint (≤ 2-page progress report with figures) |
| *12/07* | *Internal: all 4 conditions × 3 seeds finished* |
| 12/10 | Poster draft (in-class peer review) |
| *12/13–14* | *Internal: final figures, error examples, peer-review fixes; poster sent to print* |
| 12/17 | Poster session (36"×24" landscape, QR code to this repo) |

## Assignment rules worth remembering
- Assignment page: https://w3.cs.jmu.edu/spragunr/CS445_F26/hw/poster.shtml (local PDF copy in docs/, not committed)
- **Annotated bibliography:**
  - ≥ 5 peer-reviewed papers
  - ≥ 3 that cite another paper in the list
  - ≥ 3 from the last 4 years
  - each summary covers key results, cross-references, what we didn't understand, and 1–2 sentences on how it bears on the project
  - **Using AI to generate the summary text is an honor-code violation.** AI may only help us understand the papers and check facts.
- **Project plan:** about 1 page covering Goal, Literature, Data, Methods (+ baseline), Evaluation, Compute, Timeline, Fallback.
- **Repo:** README (describe the project, how to run it, how we used AI tools) plus code that runs.
- arXiv-only papers count only if peer-reviewed or clearly seminal.

## Bibliography status
- **Citations:** [annote.bib](annote.bib) (7 papers; van Zee 2024 optional 8th, commented out).
  - Dataset papers are cited in the plan and README only, **not** in the annotated bib: **EdAcc** (Sanabria et al., 2023; ⚠ details unverified) and **L2-ARCTIC** (Zhao et al., 2018). Keep Sanabria23 out of the Overleaf bib, or `\nocite{*}` prints it as an unannotated entry.
- **Submission format:** one Overleaf `main.tex` with the project plan first, then `\newpage` and the annotated bibliography (heading renamed with `\renewcommand{\refname}{Annotated Bibliography}`), `geometry` with 1in margins. [project_plan.md](project_plan.md) is a markdown copy of the submitted plan.
- **Summaries:** written by us in Overleaf.
  - Drafted: Sagawa, Sohoni, Koenecke, Dheram.
  - To do: Veliche & Fung, Radford, Swain.
- **Study notes** (AI-generated, for understanding only): [bibliography_notes.md](bibliography_notes.md).
- **Still to verify:**
  - Sohoni page numbers
  - DOIs/pages for Veliche & Fung and Swain
  - Radford → Koenecke citation
  - full author first names in annote.bib
- **LaTeX pitfalls:**
  - `%` → `\%` (otherwise the rest of the line vanishes)
  - `&` → `\&` (otherwise compile error)
  - `---` for dashes
  - ``` ``quotes'' ``` and a straight `'` apostrophe
  - `et al.` with a period; "et al." takes a plural verb
- **Entry types:** `@InProceedings` for conference papers, `@Article` for journals (Koenecke / PNAS).

## Key takeaways from reading the papers
- **Why Group DRO needs regularization (Sagawa):**
  - big networks memorize the training set, so every group's training loss is about 0
  - Group DRO's weights have nothing to react to, so it behaves like ERM
  - early stopping or strong L2 keeps the rare groups' loss visible
  - for BERT (a transformer) only early stopping helped, so it's our primary regularizer for Whisper
- **How Group DRO finds the worst group:**
  - it needs group labels in advance
  - it keeps a weight per group and multiplies the weight up when that group's training loss is high
  - it shifts gradually and never "picks" one group
  - "worst" is judged by *training loss*, not WER
- **Sagawa did not invent Group DRO** (Hu et al. 2018; Oren et al. 2019). It made Group DRO work on large networks.
- **The paper never names the ERM worst group on Waterbirds.** The 60% is just "worst-group accuracy."
- **k-means vs. finding the gap:** k-means only groups similar voices. Finding the worst cluster is a separate step: Dheram ranked clusters by ASR confidence. In our project, Group DRO plays that role during training.
- **We adapt GEORGE; we don't use it.** See the comparison table in [bibliography_notes.md](bibliography_notes.md#george-vs-our-project).
- **Dheram's mitigation was on ZIP-code cohorts only**, never on the clusters, so discovery and mitigation were separate studies.
- **Koenecke is about race/dialect, not accents.** Its main comparison is matched on age, gender, and duration, *not* identical sentences. Only its 206-phrase cause test used identical phrases.
- **Swain:** Group DRO with true labels was *worse* than ERM for Whisper-large on EdAcc, so a negative result for our condition 2 is plausible.

## Decisions
- **Repo:** standalone public repo (separate from the CS445 coursework repo).
- **Primary dataset: EdAcc** (switched from L2-ARCTIC on 2026-11-18). **Backup: L2-ARCTIC** (controlled read-speech test of conditions 1 vs. 2).
  - Why: L2-ARCTIC leaves only 12 training speakers to cluster (~2 per cluster at k = 6). EdAcc gives ~80–90 after holding out val/test, needs no request form, and matches Swain.
  - EdAcc check (full stream of both HF splits, 2026-11-18):
    - 122 speakers, 19,137 utterances; 59 M / 62 F / 1 other
    - ~34 h estimated from word counts (published ~40 h)
    - minutes per speaker (estimated): median 12.4, min 2.7, max 69.7; 118 speakers have ≥ 5 min
    - no speaker appears in both HF splits (validation 9,848 rows, test 9,289)
    - 41 L1 labels, 17 with ≥ 3 speakers; 32 accent labels, 17 with ≥ 3 speakers
    - labels need cleanup: "Spanish" vs. "Spanish (Mexican)", typos ("Portoguese", "Ghanain"), a "Don't know" accent group
  - Size: ~7 GB (validation 3.3 GB, test 3.6 GB).
- **Split (done 2026-11-29):** [metadata/split.json](../metadata/split.json) from `src/make_split.py` (seed 445). Pools both HF splits and re-splits by speaker within each group: 86 train / 18 val / 18 test speakers (~25.1 / 4.3 / 4.8 h est.), every group has ≥ 1 val and ≥ 1 test speaker, and sexes alternate within groups. Speakers with < 20 utterances (4 speakers, 10–12 utts each) are kept in train only.
  - `data/` is gitignored, so committed metadata lives in `metadata/`.
- **True-label groups (decided 2026-11-29):** 10 broad groups by **cleaned L1** (not the self-reported accent field), in [metadata/label_groups.json](../metadata/label_groups.json):
  - British Isles English 20 · African & Caribbean English 16 · Slavic & Baltic 15 · Spanish & Catalan 14 · Other Romance 12 · Other East & SE Asian 12 · Vietnamese 10 · South Asian 9 · Other 7 · North American English 7
  - Why broad: only ~18 test speakers. With the 17+ L1s that have ≥ 3 speakers, most groups would get 0–1 test speakers, worst-group WER would be one person's WER, and DRO would upweight 2–3 people (Sagawa's memorization problem). Also gives k = 10 for k-means (~8–9 train speakers per cluster).
  - Why L1, not accent: the accent field is self-reported and inconsistent ("Don't know" ×4, "European", Korean/Urdu/Icelandic L1s say "Mainstream US English").
  - Swain et al. use 26 EdAcc groups but never say how they were formed (checked the arXiv v2 text), and they used the standard splits.
  - Caveats to report: "Other" is a mixed catch-all (Arabic, Hebrew, Maltese, German, Dutch, Icelandic); broad groups can hide a badly served sub-accent, so also show a secondary per-L1 WER figure (no CIs).
  - Edge cases: L1 "English" / accent "Indonesian English" → Other East & SE Asian; Maltese (accent "Italian") → Other; the one "demiboy" speaker counts as neither F nor M for balancing.
- **Model:** Whisper-base (74M).
- **Clustering:** ECAPA-TDNN embeddings averaged per speaker + k-means (k = number of true groups, plus a sweep); optional UMAP + silhouette-chosen k.
- **Compute:** train on the MSI GL66 (RTX 3070 laptop, 8 GB VRAM); Colab T4 as backup or a second machine. This laptop has no CUDA GPU, so it only streams data, runs stats and does quick CPU tests.
- **Conditions:**
  1. ERM
  2. Group DRO + true L1
  3. Group DRO + clusters
  4. Group DRO + random groups
- **Evaluation:** per-group WER on held-out speakers; 3 seeds; bootstrap CIs (many groups have only 1–2 test speakers).
  - Headline number: the % of the ERM → true-label improvement in worst-group WER that the clusters recover (0% = no better than ERM, 100% = matches true labels). Meaningless if condition 2 doesn't beat ERM; then compare conditions 3 and 4 with ERM directly.
- **Checkpoint framing (decided 2026-11-30; only the 12/03 checkpoint report changes for now, not the project plan or README):**
  - Research question: *When does label-free Group DRO make Whisper fairer across accents?* Can Group DRO with discovered speaker clusters reduce Whisper's accent gaps without accent labels, and how does that depend on how many speakers each accent group has?
  - Why: on EdAcc (~8–9 training speakers per group) Group DRO with true labels didn't beat ERM, even with group adjustment, because group training loss reflected individual speakers rather than accent. The core question (clusters vs. true labels) is unchanged; the "when" part uses that finding.
  - EdAcc = the few-speakers-per-group setting (complete). Common Voice = the many-speakers-per-group setting (in progress).
  - Say plainly that EdAcc groups are first languages (L2 speakers) and Common Voice groups are mostly English varieties.
  - **Controlled check within Common Voice:** run DRO-true twice with the same total audio: (a) many speakers per group, (b) only ~8–9 training speakers per group, like EdAcc. This isolates speakers-per-group from the other dataset differences (conversational vs. read speech, L1 vs. variety, recording conditions).
  - Common Voice runs: ERM, DRO-true, DRO-clusters (+ random if time), seed 0 first; the few-speakers DRO-true run (+ its ERM baseline); add seeds only if results are interesting. ~25 h training audio, like EdAcc, with many test speakers per group.
- **Fallback (updated 2026-11-30):** EdAcc is a complete, defensible result on its own (no DRO variant beats ERM, explained by the q weights; clusters capture sex, not accent). If Common Voice fails (data, time, or bugs), the poster stands on EdAcc alone with Common Voice as future work. L2-ARCTIC is no longer needed as a backup.

## Open to-dos
- [ ] Verify the EdAcc citation details (Sanabria et al., ICASSP 2023: authors, pages, DOI) for the plan/poster
- [x] Decide the true-label grouping for EdAcc (check Swain's grouping); save the label → group mapping in the repo
- [x] Build the speaker split ([metadata/split.json](../metadata/split.json))
- [x] Set up the GL66 (see Environment notes)
- [x] **Restarted 2026-11-30 07:45** (sleep on AC set to Never; ERM seed 0 test: overall 26.9, worst African & Caribbean 36.2, gap 23.0). Remaining: check `logs/queue.log` for FAILED lines, then `make_figures.py`. Original restart steps, kept for reference: The queue was stopped on 11/29: `checkpoints/erm_seed0` is trained, but it has no test results and no other run has started. When asked to "start the runs again":
  1. `powercfg /change standby-timeout-ac 0` (the laptop otherwise sleeps after 3 h idle on AC; undo with `... 180`). Lid open, charger in.
  2. `python src/evaluate.py --checkpoint checkpoints/erm_seed0 --split test` on GPU (~3 min), so the queue skips ERM seed 0.
  3. `.\run_experiments.ps1` in the background → `logs/queue.log`. Seed 0 likely done ~2–4 h later, all runs ~5–6 h (worst case ~15 h).
  4. Then check for FAILED lines and run `make_figures.py` on the seed-0 runs.
- [ ] Commit: `src/cluster.py` (`--remove-sex`), the `src/evaluate.py` normalizer fix, `run_experiments.ps1`, `metadata/groups_*.json`, `.gitignore`, the README and this file
- [ ] Common Voice: finish the download (`D:\commonvoice`), write the loader/subset/split, CPU smoke test, then the runs above
- [ ] Tell Josh about the checkpoint framing before 12/03
- [ ] Update the results dashboard and `make_figures.py` (seed averaging, 4+ runs, sex-removed clusters, DRO weights figure)
- [x] ~~Submit the L2-ARCTIC request form~~ (dropped 2026-11-30: EdAcc results now serve as the fallback)
- [ ] Check what format the poster draft should be (printed, on a laptop, or PDF) and JMU's print turnaround
- [x] Mirror the EdAcc switch in the Overleaf version of the plan
- [x] Fill in names (README, project plan)
- [ ] Add partner as a GitHub collaborator
- [ ] Finish the Veliche & Fung, Radford, Swain summaries
- [ ] Decide on van Zee as an 8th paper

## Pipeline notes (scripts written 2026-11-29, CPU smoke-tested only)
- **EdAcc audio is 32 kHz**; `edacc_data.py` resamples to 16 kHz for Whisper (without it, transcripts are garbage).
- Dropped from train/eval: 123 `IGNORE_TIME_SEGMENT_IN_SCORING` segments and clips > 30 s. Tags like `<LAUGH>` (1,668), `<DTMF>`, `<OVERLAP>` are stripped from references; WER uses Whisper's English normalizer on both sides.
- Group DRO = Sagawa's online algorithm (η = 0.01, no group adjustment by default). Early stopping on teacher-forced **val loss**: worst-group for DRO, average for ERM.
  - **Decided 2026-11-29:** early stopping uses each run's *own* grouping (true for condition 2, clusters for 3, random for 4), so conditions 3–4 never see accent labels, matching the label-free claim. Rejected alternative: true-group selection for every condition (equal yardstick, but condition 3 would then use accent labels to pick its checkpoint; Sagawa's setup assumes val group labels). Optional extra if time: one condition-3 run selected on true groups, to show how much selection with labels would help.
- Clusters are fit on train speakers only; val/test speakers go to the nearest centroid. Also report ARI vs. **sex** (speaker embeddings encode it strongly). NMI rises with k on its own, so lean on ARI.
- **First GL66 results (2026-11-29):**
  - Zero-shot Whisper-base, test (2,679 utts, 18 speakers): overall WER 30.0, macro 30.4, worst South Asian 46.4 (1 speaker), best British Isles 19.2, gap 29.3. Eval takes ~3 min.
  - Training speed: ~1.17 s/step at batch 16 (fp16), no OOM → ≤ ~80 min per run at the 4,000-step cap.
  - **ECAPA clusters split by sex, not accent.** k = 10: 8 of 10 clusters single-sex, ARI vs. L1 groups 0.040, vs. sex 0.162 (0.416 at k = 4); one cluster had 1 speaker. Best L1 ARI in the sweep was 0.129 (k = 8).
  - **Decided 2026-11-29:** condition 3 uses sex-removed clusters (`cluster.py --remove-sex` → `metadata/groups_cluster_nosex.json`). Label-free: k-means k = 2 on train speakers (matches sex at ARI 0.715), project out the centroid-difference direction, re-cluster. Result at k = 10: ARI vs. sex 0.023, but vs. L1 still 0.041, and cluster sizes are 2–29 speakers. So ECAPA carries little L1 information on EdAcc once sex is removed. Expect condition 3 to behave about like random groups; report this as a finding. Keep `groups_cluster.json` (with sex) for comparison.
  - **Repetition loops (found 2026-11-30):** with plain greedy decoding, a few test utterances make Whisper loop to the 200-token cap ("okay okay okay …"; 4 reference words → 200 errors). That inflated Group DRO's WER: seed 0 overall WER ERM 26.9 / DRO-true 34.8 / random 32.2 / clusters 30.8, with 7 / 20 / 15 / 14 runaway utts. Without those utts: 22.9 / 24.0 / 23.6 / 23.1. The single South Asian test speaker (392 words) hit 87% WER under DRO-true for the same reason.
  - **Decided 2026-11-30:** evaluate every model with Whisper's temperature fallback (`evaluate.py` default now; compression-ratio threshold 1.35 on tokens = Whisper's 2.4; `--no-fallback` for plain greedy). Greedy results are kept in `outputs/greedy/`; report the loop counts (`runaway_utts` in each results file) as a side finding: DRO loops more often than ERM.
  - **All 12 runs done 2026-11-30 13:06; re-scored with fallback by 13:42.** Test WER, mean ± sd over 3 seeds:

    | | overall | macro | worst-group | gap | loops (sum) |
    |---|---|---|---|---|---|
    | Zero-shot | 28.7 | 29.1 | 46.4 | 29.3 | 0 |
    | ERM | 23.1 ± 0.1 | 23.1 ± 0.1 | 36.7 ± 0.7 | 24.1 ± 1.2 | 2 |
    | DRO true | 24.0 ± 0.2 | 24.2 ± 0.2 | 39.0 ± 1.3 | 25.3 ± 1.2 | 2 |
    | DRO clusters (sex removed) | 23.3 ± 0.3 | 23.4 ± 0.4 | 38.3 ± 2.0 | 25.8 ± 1.5 | 0 |
    | DRO random | 23.9 ± 0.4 | 23.7 ± 0.3 | 37.0 ± 0.7 | 24.0 ± 0.6 | 1 |

    - Worst group is South Asian in every run, which is **one test speaker** (392 words), so worst-group WER is one person's WER.
    - Group DRO with true labels did **not** beat ERM on worst-group WER (39.0 vs. 36.7), matching Swain's negative result. So the planned "% of the improvement recovered" headline is meaningless; compare conditions 3 and 4 with ERM directly (as planned). No DRO condition beats ERM.
    - Greedy decoding (before the fallback) gave overall 27.0 for ERM vs. 32.0–33.5 for the DRO conditions (seeds 0–1); runs from seed 2 on were scored with the fallback only.
  - **Why DRO didn't help (train_log.json, dro_true_seed0):** q went to African & Caribbean English (0.49 at best step 750, 0.66 by step 1750) and British Isles English (0.16), the groups with high *training* loss; the groups hardest on held-out speakers got ~0.03–0.04 (Vietnamese val loss 1.11, South Asian 0.77). With ~8–9 training speakers per group, group training loss reflects individual speakers, not accent.
  - **Group adjustment tried 2026-11-30 (seed 0, true labels):** C = 10 and C = 20 (train.py adds C/√n_g, n_g = training utterances 462–2,926). Neither beat ERM: worst group ERM 36.0 / DRO 38.0 / C10 39.5 / C20 39.0; excl. South Asian 29.4 / 30.2 / 30.2 / 30.4; overall 22.9 / 24.2 / 24.1 / 23.9. q barely moved (African & Caribbean 0.42 at C10, 0.36 at C20; Vietnamese stays ~0.03). So the EdAcc negative result holds with Sagawa's fix on.
  - **Second dataset (decided 2026-11-30):** add Common Voice English 27.0 (Mozilla Data Collective, CC0; may not re-share or identify speakers). Download (88 GB .tar.gz) to `D:\commonvoice`, extract only the needed clips to `data/`. Its accent labels are English varieties (US 11,023 speakers, England 3,466, India & South Asia 3,045, Canada, Australia, Scotland, Southern Africa, NZ, Ireland, …), not L1s, so the framing there is English-variety fairness. EdAcc stays a main result.
  - Run names: `erm_seed<s>`, `dro_true_seed<s>`, `dro_clusternosex_seed<s>`, `dro_random_seed<s>`; logs in `logs/` (gitignored).
- **Common Voice pipeline (built 2026-11-30):**
  - Archive: `D:\commonvoice\1789502799671-cv-corpus-27.0-2026-09-11-en.tar.gz` (94,956,262,763 bytes = the listed 88.43 GB). `src/cv_extract.py` streams it: `meta` pass → `data/cv/meta/` (validated.tsv 1,929,854 rows and clip_durations 2,591,456, matching the datasheet), `clips` pass → `data/cv/clips/`.
  - `src/cv_metadata.py` → `data/cv/metadata/speakers.csv`: 17,666 speakers with exactly one of 14 variety labels (US 9,085 … Wales 86). Most CV speakers recorded ~10–12 clips (median ~1 min); sex skews ~3:1 male.
  - `src/cv_split.py` (seed 445): per group, 9 heaviest contributors reserved for the few-speakers control; 20 test + 10 val speakers (≥10 clips; ≤30 / ≤20 clips each); main train ≤120 speakers × ≤15 clips; few train = the 9 reserved, clips matched to main per group. Totals: main 1,470 spk / 17.2 h; few 126 spk / 17.0 h (matched, no trimming needed); val 139 spk / 3.4 h; test 280 spk / 8.8 h; 32,525 clips. (Planned 25 test + 15 val didn't fit: Wales has only 38 speakers with ≥10 clips.)
  - All CV speaker IDs, clip lists and splits stay in `data/cv/` (gitignored), because CV may not be re-shared. Only code is committed.
  - Scripts take `--dataset cv` (+ `--split-file split_few.json`); CV run names and caches get a `cv_` prefix. `edacc_data.use()` picks the dataset; `CVUtterances` reads the split's clip lists.
  - **Fix:** CV sentences use curly apostrophes, and Whisper's normalizer turned "don’t" into "don t" vs. the model's "do not" (2 false errors per contraction). `cv_text()` straightens them.
  - Sex ARI in `cluster.py` now counts only speakers with a reported sex (CV has many unreported).
  - Queue: `run_cv.ps1` (zero-shot, clustering with k = 14, then cv_erm, cv_dro_true, cv_erm_few, cv_dro_true_few, cv_dro_clusternosex, cv_dro_random; seed 0) → `logs/cv_queue.log`.
- **Common Voice results, seed 0 (overnight 2026-11-30 → 12-01).** Test WER on 280 speakers (20/group), overall / worst group (always Hong Kong) / gap:
  - zero-shot 12.7 / 20.4 / 13.6; ERM 12.8 / 20.8 / 12.2; DRO-true 12.9 / 20.8 / 12.2; DRO-clusters (sex removed) 13.2 / 20.8 / 12.1
  - few-speakers control: ERM 13.1 / 19.8 / 11.4; DRO-true 13.7 / 20.1 / 11.5
  - Fine-tuning barely changes CV (clean read speech); the ~12-point gap between varieties stays. Worst: Hong Kong, Singapore, Malaysia, Philippines; best: Canada, US.
  - **DRO gain (DRO − ERM, worst group): many speakers 0.0, few speakers −0.3.** No benefit in either setting; the difference is within noise. So "too few speakers per group" is not confirmed as why DRO fails.
  - Mechanism differs, though: with many speakers the q weights stay spread (max 13%); with few speakers they pile onto one group (Southern Africa 27.5%), like EdAcc. Either way the hardest test groups get little weight (Hong Kong 4.5%, Singapore 1.2% in the many-speakers run). The smallest training groups (Singapore 272 clips, Wales 203) get the lowest weights: Sagawa's memorized-small-group pattern.
  - CV clusters (k = 14): ARI vs. variety 0.057, mostly single-sex, but a few accent clusters (one is 61/85 India & South Asia; one is mostly Malaysia/Philippines/Hong Kong; one mostly Canada/US/Australia). With sex removed: sex ARI 0.019, variety ARI 0.052.
  - **The laptop slept at 02:20 (Windows: "System Idle") despite AC sleep = Never**, probably a brief switch to battery (DC timeout 5 min); this wasn't logged. It froze cv_dro_random_seed0 at step 250; rerun started 06:58. Fix: `edacc_data.keep_awake()` (SetThreadExecutionState) in train/evaluate/cluster blocks idle sleep while they run, on charger or battery.
- **⚠ Group DRO bug found 2026-12-01; all DRO results before this are invalid as Group DRO.** `train.py` multiplied q_g by exp(η·loss_g) only on batches containing group g. With batch 16 and 10–14 groups, large groups are in nearly every batch and small ones in ~25–50%, so q drifted toward the largest groups regardless of loss, and the group adjustment (also gated on presence) did almost nothing. This explains the "diagnoses" above better than difficulty does: EdAcc q went to the largest group (African & Caribbean, 23% of clips, 0.49) and least to the smallest (North American, 0.008); CV's smallest groups (Singapore, Wales) got 0.9% / 0.5%. **The earlier explanation ("group training loss reflects individual speakers") is withdrawn.**
  - Fix: DRO now samples batches group-balanced (`WeightedRandomSampler`, weight 1/n_g), matching Sagawa's Algorithm 1 (uniform group sampling; ⚠ check whether their released code also does this before citing). `--dro-sampling natural` reproduces the old behaviour.
  - Old DRO results and train logs moved to `outputs/dro_natural_sampling/` (keep as the bug's evidence; don't report them as Group DRO). ERM and zero-shot results are unaffected.
  - Possible reviewer question: fixed DRO sees group-balanced batches while ERM sees natural ones; a balanced-ERM (reweighted) baseline would separate balancing from DRO's weights. Optional if time.
  - Rerun queue `run_dro_fix.ps1` (started ~10:00 12/01; log `logs/dro_fix_queue.log`): DRO-true seed 0 on CV and EdAcc first, then the rest of seed 0, then CV seeds 1–2 (ERM + DRO-true, many and few), then EdAcc DRO seeds 1–2. ~21 runs, ~13 h.
- **Fixed Group DRO results (group-balanced sampling), seed 0, 2026-12-01.** Worst-group WER, ERM → DRO-true:
  - CV many speakers: 20.8 → 20.3 (−0.5); gap 12.2 → 11.4; overall 12.8 → 13.3. q now tracks difficulty (Malaysia 9.7%, India & S. Asia 8.9%, Hong Kong 7.9%; Singapore 0.9% → 7.3%).
  - CV few speakers (same hours): 19.8 → 20.6 (+0.8); gap 11.4 → 11.7; overall 13.1 → 13.8; 13 of 14 groups worse.
  - EdAcc (~8–9 spk/group): 36.0 → 39.0; excl. South Asian 29.4 → 31.7; overall 22.9 → 24.5; nearly every group worse, even though q goes to genuinely hard groups (African & Caribbean 21%, Vietnamese 15%).
  - Clusters / random (seed 0): CV worst group: true 20.3, clusters 20.6, random 20.8 (= ERM); gap 11.4 / 11.7 / 12.1, the ordering the design predicts (clusters "recover" ~56% of a 0.5-point gain, too small to quote). EdAcc: clusters 24.8 overall / 38.8 worst / 32.9 excl. SA (as bad as true labels); random 23.7 / 36.0 / 30.4 (close to ERM). Random groups mix many speakers, so balanced sampling doesn't replay a few voices: consistent with the overfitting explanation.
  - Tentative finding: **DRO helps slightly with many speakers per group and hurts with few** (overfits the few voices it upweights; Sagawa's small-group generalization warning). Single seed, effects < 1 point on CV: confirm with seeds 1–2 before claiming.
- Windows: speechbrain needs `LocalStrategy.COPY` (no symlink privilege). torchaudio has no 2.12 wheel yet; 2.11.1 works with torch 2.12 here.

## Environment notes
- Local Python: conda env `env445` (`C:\Users\aaqui\miniconda3\envs\env445\python.exe`).
- Installing `datasets` upgraded `huggingface-hub` to 2.x, which broke `transformers` 5.x. Fixed by pinning `huggingface-hub<2.0` (now in requirements.txt).
- This laptop: Intel UHD graphics only, CPU-only PyTorch (`2.12.0+cpu`), ~9 GB free disk. Stream EdAcc here; don't download it.
- **GL66 (done 2026-11-29; hostname xavierpc):** env445 is Python 3.12 with torch 2.11.0+cu130, torchaudio 2.11.0+cu130 and torchvision 0.26.0+cu130 (the newest matching torch/torchaudio pair; installed from `https://download.pytorch.org/whl/cu130`), then `requirements.txt`. EdAcc is in the default HF cache on C: (48 GB free before the download).
- **GL66 setup checklist** (training machine):
  1. `nvidia-smi` to confirm the RTX 3070 and driver; check ≥ 20 GB free disk
  2. Miniconda, `conda create -n env445 python=3.11`
  3. CUDA build of PyTorch (exact command from pytorch.org), then `pip install -r requirements.txt` (keeps `huggingface-hub<2.0`)
  4. Confirm `python -c "import torch; print(torch.cuda.get_device_name(0))"`
  5. If the SSD is short on space, put the HF cache on the external hard drive: `setx HF_HOME "E:\hf_cache"`, then open a new terminal (not the thumb drive)
  6. Download EdAcc (non-streaming) and do a short ERM test run to check speed and temperature
- Colab: browser only, nothing to install. Its disk resets each session, so re-download EdAcc and save checkpoints to Google Drive.
