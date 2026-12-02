# Checkpoint report: skeleton (for Aiden and Josh to write)

**Assignment** (course page): "a progress report of at most two pages describing what you have done so far" and "Include figures showing your preliminary results." No required sections; 5% of the grade. The poster rubric values "a clear goal, a sound evaluation, and an honest analysis of what you found", so aim for that here too.

**How to use this:** each section lists what to say, the numbers to use and a word budget. Write it in your own words in Overleaf (same setup as the plan: 1in margins). Budget: ~700–800 words + 2 figures fits 2 pages. Numbers are from [findings.md](findings.md) / `figures/story_data.json`.

---

## Title
Working title: *Why Group DRO Doesn't Close Accent Gaps in Whisper (and What Label-Free Groups Reveal)*. Names, course, date.

## 1. Goal and how it changed (~120 words)
- Original question (from the plan): can Group DRO with label-free speaker clusters make Whisper fairer across accents without accent labels?
- What changed: Group DRO with *true* labels didn't beat plain fine-tuning, so the question became: **when does Group DRO close accent gaps in fine-tuned Whisper, and why doesn't it here?** The label-free part stays as one part of the answer.
- One sentence defining Group DRO (weight per group, raised for the group with the highest training loss; group-balanced batches).

## 2. Data and setup (~130 words)
- Whisper-base, fine-tuned; early stopping on validation loss.
- EdAcc: conversational, mostly non-native; 10 first-language groups; 86 / 18 / 18 speakers (train / val / test), split by speaker; 5–14 training speakers per group; South Asian has one test speaker.
- Added Common Voice English (read speech, 14 English varieties): many speakers per group, plus a 9-speakers-per-group control at the same audio; 280 test speakers. Say plainly that CV groups are English varieties, not first languages.
- Conditions: ERM; Group DRO with true labels, label-free clusters (ECAPA, sex direction removed), random groups.
- Evaluation: WER per group on held-out speakers; overall, worst group, worst excluding the one-speaker group; 3 seeds; 95% intervals by resampling test speakers.

## 3. What we've done (~80 words or a small table)
Option: a compact table instead of prose.
| | Runs |
|---|---|
| EdAcc main comparison | 5 conditions × 3 seeds |
| Common Voice | ERM vs DRO, many and 9 speakers per group, × 3 seeds |
| Diagnostics | balanced-batch ERM (3 seeds), test WER at every step, step-size sweep, group adjustment, SpecAugment, speaker-count test, held-out-speaker DRO |
| Label-free | ECAPA and Whisper-encoder clustering + linear accent probe |

## 4. Preliminary results (~200 words + Figure 1)
- **Figure 1:** `figures/fig1_main_result.png` (or a cropped version). Draft caption: *EdAcc test WER for five conditions (dots = seeds, line = mean). Every Group DRO variant is worse than plain fine-tuning (ERM), with true labels, clusters or random groups alike.*
- Key numbers: ERM 23.1 overall vs DRO-true 24.1 (+1.0); worst excl. South Asian 29.8 vs 31.2; every DRO variant worse overall on every seed (all 95% intervals above 0); true labels ≈ clusters ≈ random.
- Common Voice: DRO worse by ~0.5–0.6 overall; all 14 groups worse; the slightly narrower gap with many speakers is leveling down.
- None of the fixes beat ERM: stopping point, step size (η 0.001 / 0.1), group adjustment, SpecAugment.

## 5. What we learned: why it fails (~200 words + Figure 2)
- **Figure 2:** `figures/fig5_why_it_misaims.png` (or `fig4_cost_decomposition.png` if space is tight). Draft caption: *Group DRO's weights follow training loss, which tracks how many training speakers a group has (ρ = 0.97), not how hard the accent is for new speakers (ρ = 0.25).*
- Points to make (one or two sentences each):
  1. Most of the cost is group-balanced sampling (+0.6 on every seed with balanced ERM).
  2. The reweighting aims at the wrong groups; the hardest group gets almost no weight; concentrating on one group (η = 0.1) makes even that group worse.
  3. A better signal doesn't help: held-out-speaker DRO (our modification) also misses; three sets of unseen speakers disagree on which accents are hardest.
  4. Accent explains ~18% of between-speaker WER differences (sex ~3%).
  5. Label-free: clusters find voice/sex, not accent, though accent is linearly decodable (56% from Whisper's middle layers vs 17% chance).
- Rejected along the way (one line): memorizing a few voices (same cost with 3 vs many speakers at equal audio).

## 6. Problems and fixes (~80 words)
Pick the 2–3 that matter for trusting the results:
- A Group DRO sampling bug (weights tracked group size) invalidated our first DRO runs; fixed with group-balanced batches and rerun.
- Repetition loops in greedy decoding inflated WER; all models now use Whisper's temperature fallback.
- EdAcc is small (18 test speakers), so we report the worst group without the one-speaker group, use 3 seeds and speaker-level intervals, and added Common Voice.

## 7. Plan to the poster (~60 words)
- 12/10 poster draft: story in four panels (question/setup → result → why → label-free + takeaway); figures from `figures/`.
- Remaining: limitations and future work; error examples (actual transcripts); README "how we used AI"; verify claims about Sagawa et al. against the paper.
- 12/17 poster session.

## 8. Notes to selves (not in the report)
- Must fit 2 pages: if over, cut section 3 to one sentence and drop the second figure's panel (a).
- Don't overclaim: "for this setup (Whisper-base, small fine-tuning sets)".
- README must describe how we used AI tools (Claude ran and analyzed the experiments, wrote the scripts, and introduced and fixed bugs; we checked results and outputs).
- Bibliography summaries stay ours (honor code); the report can cite papers, but don't paste AI wording about them.
