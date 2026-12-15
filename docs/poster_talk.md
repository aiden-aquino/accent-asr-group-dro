# Poster talk track (12/17 session)

For Aiden and Josh, to explain the poster to visitors. The numbers in [brackets] are the poster blocks. All numbers come from [findings.md](findings.md).

## 30-second version

> Speech recognizers like Whisper make many more mistakes on some accents. Before training, it gets almost half the words wrong for its hardest accent group but only 17% for its easiest [1].
> The standard fix is **Group DRO**: while training, keep checking which group is doing worst and give it more weight. It needs accent labels, so we tried replacing them with automatically found speaker clusters.
> **It didn't work, even with the real labels.** DRO was worse than normal fine-tuning on every run [3].
> Two reasons. It trains on the small groups' few recordings over and over [5], and its weights end up following group size, not which accent is actually hard [6].
> Even with more speakers or better groups it wouldn't help: accent explains under a fifth of who Whisper struggles with, so accent group is the wrong thing to reweight [8].
> The lesson: check every group. A smaller gap can just mean everyone got worse [7].

## Walkthrough (~2 minutes, left to right)

**What we did**
- **[1] Background.** Word error rate (WER) is the % of words wrong. Normal fine-tuning (ERM) optimizes the average. Group DRO upweights the worst group. Our twist, following Sohoni et al.'s GEORGE on images [ref 7]: clusters instead of accent labels.
- **[2] What we tested.** We fine-tuned Whisper-base on two datasets:
  - **EdAcc:** conversational speech, 10 first-language groups, only 5–14 training speakers per group.
  - **Common Voice:** read speech, 14 English varieties, up to 120 speakers per group.

  We compared ERM against DRO with three kinds of groups: true labels, clusters, and random groups. Everything is scored on speakers the model never heard, with 3 seeds.
- **[3] Result.** Every DRO version is worse than ERM on every seed, by about 1 WER point (~340 more wrong words). True labels = clusters = random groups.

**Why it fails**
- **[4] Not a tuning mistake.** We checked every checkpoint, added SpecAugment, and tried the paper's small-group fix, other step sizes, and weights from held-out speakers. DRO was never better.
- **[5] Balanced batches cause most of the damage.** DRO gives every group equal training time, so small groups' few recordings get replayed. Plain ERM with the same balanced batches already loses 0.6–0.7 points. That shared sampling is also why labels, clusters and random groups end up in the same place.
- **[6] The weights aim at the wrong groups.**
  - On EdAcc, training loss tracks group size (0.97 rank correlation), not real difficulty. The model fits a small group's few speakers, so the group looks solved, but not for new speakers. Example: Vietnamese has one of the lowest training losses (0.48) but the highest loss on new speakers (1.04). DRO follows training loss, so the hardest group (South Asian) gets only ~5% of the weight.
  - A better signal can't fix it: we tried aiming by held-out speakers, but with 1–3 unseen speakers per group, "hardest accent" really means "hardest person".
  - Forcing 85% of the weight onto one group made that group worse too.

**Can it be fixed?**

*Transition:* "So could we fix the aim? We tried the two obvious fixes: more speakers [7] and better groups [8]. Neither works, because accent group is the wrong unit."

- **[7] More speakers don't fix it.** On Common Voice all 14 groups get worse, both with 9 speakers per group (like EdAcc) and with up to 120 (3 seeds; +0.5 and +0.6 overall). With 120, the gap narrows only because easy groups get worse faster: **leveling down**.
- **[8] Clusters find voice, not accent.** Clusters split speakers by sex, not accent. Accent *is* in Whisper (56% probe accuracy vs. 17% guessing), but it's a weak signal. Accent explains only 17–18% of speaker-to-speaker differences in WER; the rest is individual.
- **[9] Takeaways.** DRO was reliably worse; balanced batches and size-driven weights explain why; accent group is the wrong unit; always check every group.

## Likely questions

**What is Group DRO?**
"Distributionally robust optimization." During training it keeps one weight per group and shifts weight toward whichever group currently has the highest training loss. It also samples groups equally. The goal is to improve the worst group instead of the average (Sagawa et al., 2020).

**Why not just use accent labels?**
We did, as a comparison. True labels did no better than clusters or random groups. We tried clusters because real data usually has no accent labels.

**Is the cluster idea new?**
Not by itself. Sohoni et al. (2020, "GEORGE") already clustered features and used the clusters as Group DRO groups, for images. Others have clustered speaker embeddings to study ASR fairness, but without Group DRO. Swain et al. ran Group DRO on Whisper with true accent labels. What's ours:
- applying cluster-based Group DRO to accents in speech
- the random-groups control
- mainly, the diagnosis of *why* it fails

**Was it a bug or bad tuning?**
We did find and fix a real DRO sampling bug early on. All results on the poster are after that fix. After it, we ruled out:
- stopping point
- step size
- the small-group fix
- augmentation
- held-out-speaker weights

It was also worse on every seed, so it isn't noise [4].

**Why do the clusters split by sex?**
Speaker embeddings mostly capture voice, and sex is the biggest voice difference. Removing the sex direction worked, but the clusters still didn't line up with accent. Accent is present but minor next to voice.

**What's "leveling down"?**
The gap between best and worst group shrinks because the best groups get worse, not because the worst gets better. On Common Voice every group got worse [7].

**Does this mean Group DRO doesn't work?**
Only for this setup: Whisper-base, small fine-tuning sets, one learning rate. The mechanism (weights following group size, cost of balanced batches) should carry over; the exact numbers won't.

**Is it a memorization thing (few distinct voices)?**
We tested that. With 3 speakers per group vs. all speakers (same amount of audio), DRO's cost was the same (+0.67 vs. +0.59).

**Didn't SpecAugment rule out the "small groups look solved" problem?**
SpecAugment ruled out under-regularization as the cause of DRO's extra WER (still +1.4 worse than ERM with SpecAugment). The size → training loss → weights chain is a measured correlation on EdAcc, not a memorization claim.

**Wouldn't more speakers fix the size problem?**
Common Voice tests that [7]:
- 9 speakers per group, equal sizes (so size can't matter): DRO still fixed on one group that isn't hard (Southern Africa, 8th hardest, ~20% of the weight on every seed), and all 14 groups got worse.
- Up to 120 speakers per group: the weights roughly followed difficulty but stayed near equal (max ~10% vs. 7% equal), and all 14 groups still got worse.

So more speakers improve the aim a little, not the outcome: balanced batches still cost ~0.6, and accent explains only ~18% of who struggles. Caveat: Common Voice is clean read speech near Whisper's ceiling, not "EdAcc with more speakers".

**Couldn't you set the weights from held-out speakers instead of training loss?**
We tried that on EdAcc (held-out-speaker DRO). Against ERM on the same 68 speakers: +0.9 worse with balanced batches, +0.3 with natural batches (not significant). South Asian still got ~4% of the weight. The reason: with 1–3 unseen speakers per group, three separate speaker sets disagree on which groups are hardest (rank correlations 0.37, 0.38, 0.62). We did not run it on Common Voice; that's a next step.

**What would you do next?**
- Datasets with many speakers per accent and room to improve. Whisper is already near its ceiling on Common Voice: fine-tuning gives 12.7 → 12.7 WER.
- Held-out-speaker DRO on a dataset with many speakers per accent.
- Groups defined by errors instead of accents.
- A few accent labels plus Whisper's middle layers, where accent is most decodable.
- Larger Whisper models.

## Don't say
- "Group DRO doesn't work" without saying it's this setup.
- "DRO memorizes individual voices": we tested and rejected that. Say small groups are "fit", not "memorized".
- "Held-out-speaker DRO failed on Common Voice": we didn't run it there.
- "Training loss tracks group size on Common Voice": the 0.97 is EdAcc only.
- "Common Voice's smallest groups got the lowest weights": that came from the buggy pre-fix run.
- Anything about what Sagawa et al. found beyond what the method does (not yet checked against the paper).
