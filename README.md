# Group DRO doesn't close accent gaps in Whisper, and here's why

CS 445: Machine Learning poster project, James Madison University, Fall 2026
**Team:** Aiden Aquino, Josh Fuentes

Speech recognizers like OpenAI's Whisper make many more mistakes on some accents than others. **Group DRO** (Sagawa et al., 2020) is the standard method for improving the worst-served group, but it needs every speaker's group label. Following Sohoni et al. (2020), we tried replacing accent labels with automatically found speaker clusters.

**Question:** does Group DRO close accent gaps in fine-tuned Whisper, with or without accent labels?
**Answer: no.** On two datasets and every seed, Group DRO made Whisper worse than plain fine-tuning, with true labels, clusters or random groups alike. We then diagnosed why.

- **Poster:** [poster/poster.pdf](poster/poster.pdf) (source: [poster/poster.tex](poster/poster.tex))
- **Full write-up of the findings:** [docs/findings.md](docs/findings.md)
- **Interactive results page:** [results_page/index.html](results_page/index.html) (open locally in a browser)

All results in this repository and on the poster come from our own experiments; the papers we cite provide background and methods only.

## Main findings

![EdAcc: every Group DRO variant is worse than plain fine-tuning](figures/fig1_main_result.png)

1. **Group DRO is reliably worse than plain fine-tuning (ERM).** On EdAcc it adds about +1.0 WER point overall and +1.4 on the worst group (excluding a one-speaker group), on all 3 seeds. True accent labels, clusters and random groups are indistinguishable. ([fig1](figures/fig1_main_result.png), [fig2](figures/fig2_diff_vs_erm.png))
2. **It isn't a tuning problem.** Every stopping point, other step sizes, the paper's small-group adjustment, SpecAugment, and weights from held-out speakers all fail to beat ERM. ([fig3](figures/fig3_rescue_attempts.png))
3. **Most of the cost is group-balanced sampling.** ERM with DRO's balanced batches already loses +0.6 to +0.7; the reweighting adds little on top. ([fig4](figures/fig4_cost_decomposition.png))
4. **DRO's weights follow group size, not difficulty.** On EdAcc, training loss tracks a group's number of training speakers (Spearman 0.97); with 1–3 unseen speakers per group, no sample can tell which accent is hard. ([fig5](figures/fig5_why_it_misaims.png), [fig7](figures/fig7_unseen_sets_disagree.png))
5. **More speakers don't fix it.** On Common Voice, DRO raised WER in all 14 groups both with exactly 9 speakers per group and with up to 120; the narrower gap is leveling down. ([fig8](figures/fig8_cv_leveling_down.png))
6. **Accent is a minor factor.** Clusters of speaker embeddings find sex and voice, not accent, and accent explains only 17–18% of between-speaker WER differences on Common Voice. ([fig9](figures/fig9_accent_vs_sex.png), [fig10](figures/fig10_label_free.png))

Limitations: EdAcc has only 18 test speakers; most diagnostic runs use one seed; Whisper-base only. See [docs/findings.md](docs/findings.md) §8–9 for what we can and can't claim.

## What we ran

| | |
|---|---|
| Model | Whisper-base (74M parameters), fine-tuned; learning rate 1e-5, batch 16, early stopping on validation loss |
| EdAcc | Conversational English, 122 speakers in 10 first-language groups; 86 train / 18 val / 18 test speakers (5–14 training speakers per group) |
| Common Voice | English Corpus 27.0, read speech, 14 English varieties. Two training sets with the same total audio: up to 120 speakers per group, and exactly 9 per group (like EdAcc); 280 test speakers |
| Conditions | ERM; ERM with group-balanced batches; Group DRO with true accent labels, with k-means clusters of ECAPA speaker embeddings (sex direction removed), and with random groups |
| Diagnostics | Test WER at every checkpoint; step size η = 0.001 / 0.1; group adjustment; SpecAugment; few vs many speakers at matched audio; held-out-speaker DRO; Whisper-encoder clustering and linear probes |
| Evaluation | Word error rate per true accent group on speakers never seen in training; 3 seeds; 95% intervals by resampling test speakers |

## Setup

Python 3.12 (what we used) and a CUDA GPU for training; we trained on one laptop GPU.

```bash
conda create -n env445 python=3.12      # or: python -m venv .venv
conda activate env445
pip install -r requirements.txt
```

## Data

**EdAcc** is on Hugging Face (`edinburghcstr/edacc`, about 7 GB). Scripts download it on first use; `--streaming` reads it without downloading, for quick tests. Speaker metadata and the fixed split are committed in [metadata/](metadata/):

```bash
python src/data_stats.py --max-rows 2000   # summary statistics (streams a few rows)
python src/build_metadata.py               # -> metadata/speakers.csv
python src/make_split.py                   # -> metadata/split.json
```

**Common Voice** (English, Corpus 27.0) must be downloaded from the Mozilla Common Voice site (about 88 GB). Its license doesn't allow re-sharing or identifying speakers, so only code and group-level numbers are committed; everything else stays in `data/` (gitignored).

```bash
python src/cv_extract.py meta  --archive <cv-corpus>.tar.gz --out data/cv   # metadata only
python src/cv_metadata.py                                                  # speakers in the 14 varieties
python src/cv_split.py                                                     # splits + data/cv/metadata/clips.txt
python src/cv_extract.py clips --archive <cv-corpus>.tar.gz --out data/cv --list data/cv/metadata/clips.txt
```

## Reproducing the results

**EdAcc main comparison** (per seed; `scripts/run_experiments.ps1` runs all conditions × seeds 0–2 on Windows):

```bash
python src/evaluate.py --zero-shot --split test                # zero-shot Whisper-base
python src/cluster.py                                          # ECAPA + k-means -> metadata/groups_cluster.json, groups_random.json
python src/cluster.py --reuse-embeddings --remove-sex          # -> metadata/groups_cluster_nosex.json
python src/train.py --method erm --seed 0
python src/train.py --method erm --balanced --seed 0           # ERM with group-balanced batches
python src/train.py --method dro --groups true --seed 0
python src/train.py --method dro --groups cluster --groups-file metadata/groups_cluster_nosex.json --name dro_clusternosex_seed0 --seed 0
python src/train.py --method dro --groups random --seed 0
python src/evaluate.py --checkpoint checkpoints/<run> --split test
```

**Common Voice:** the same scripts with `--dataset cv`; add `--split-file split_few.json` for the 9-speakers-per-group set. `scripts/run_cv.ps1` runs the full set.

**Diagnostics** (all `src/train.py` options; the queue scripts in [scripts/](scripts/) record exactly what we ran):

| Diagnostic | Options | Queue |
|---|---|---|
| Test WER at every checkpoint | `--save-every-eval --max-steps 2000 --patience 99` | `run_master.ps1` |
| Step size | `--eta 0.001`, `--eta 0.1` | `run_master.ps1` |
| Group adjustment | `--dro-adj 5` | `run_master.ps1` |
| SpecAugment | `--spec-augment` (ERM and DRO) | `run_master.ps1` |
| Few vs many speakers, same audio | `--train-speakers-per-group 3` vs `--train-utts-per-speaker 60` | `run_master.ps1`, `run_why.ps1` |
| Held-out-speaker DRO | `--probe-speakers 2 --dro-signal probe` (`--dro-sampling natural` for natural batches) | `run_probe.ps1` |
| Whisper-encoder clustering and probes | `src/cluster_whisper.py` | `run_probe.ps1` |

Run the queue scripts from the repository root, e.g. `.\scripts\run_cv.ps1`, with the environment activated. Results go to `outputs/` and checkpoints to `checkpoints/` (both gitignored).

**Analysis and figures:**

```bash
python src/analyze_dro.py           # -> outputs/analysis/summary.json
python src/make_story_figures.py    # -> figures/fig*.png and figures/story_data.json
```

**Poster:** compile [poster/poster.tex](poster/poster.tex) with LaTeX (tikzposter); it reads the figures from `figures/`.

## Repository layout

```
src/
  data_stats.py          dataset summary statistics
  build_metadata.py      EdAcc per-speaker table (labels, utterance/word counts)
  make_split.py          EdAcc speaker-level train/val/test split, stratified by group
  edacc_data.py          shared data loading for EdAcc and Common Voice
  cv_extract.py          pull metadata / selected clips out of the Common Voice archive
  cv_metadata.py         Common Voice speaker table for the 14 English varieties
  cv_split.py            Common Voice splits (many-speaker and 9-speaker training sets)
  train.py               Whisper-base fine-tuning: ERM, balanced ERM, Group DRO and its variants
  evaluate.py            per-group WER with speaker-bootstrap intervals
  cluster.py             ECAPA speaker embeddings, k-means, random groups, sex-direction removal
  cluster_whisper.py     clustering and linear probes on Whisper's encoder layers
  analyze_dro.py         tests of each candidate cause of DRO's failure
  make_story_figures.py  final figures and figures/story_data.json
  make_figures.py        early checkpoint-stage figures
scripts/                 PowerShell queues that ran the experiments, one job at a time
metadata/                EdAcc speaker table, label -> group mapping, split, cluster/random groups
figures/                 final figures and every number they use (story_data.json)
poster/                  poster source, PDF, verified references (refs.bib), archived v1 draft
results_page/            standalone HTML results page
docs/                    write-ups and course documents (below)
```

## Documents

- [docs/findings.md](docs/findings.md): the full findings, with the evidence behind each claim
- [docs/rundown.md](docs/rundown.md): what happened, what broke and how we fixed it
- [docs/poster_talk.md](docs/poster_talk.md): our talk track and likely questions for the poster session
- [docs/proposal.md](docs/proposal.md) and [docs/project_plan.md](docs/project_plan.md): the topic proposal and project plan
- [docs/project_context.md](docs/project_context.md): running log of decisions and status
- [docs/annote.bib](docs/annote.bib): bibliography citations (our annotations were written in Overleaf)
- [docs/bibliography_notes.md](docs/bibliography_notes.md): AI-generated study notes on the papers, used for understanding only, not our annotations

## How we used AI tools

We used Claude Code (Anthropic) throughout the project as a coding and research assistant. It wrote most of the code (data loading, training, evaluation, clustering, analysis and figure scripts), ran and monitored the experiment queues, and drafted the write-ups, the README and the poster layout. It also helped us find and cross-check paper references and produced study notes on the papers ([docs/bibliography_notes.md](docs/bibliography_notes.md)).

We chose the research question and experimental design, approved each experiment before it ran, checked the code's behaviour and the results (including a Group DRO sampling bug we found and fixed), and decided how to interpret them. Per course policy, the annotated-bibliography summaries are written entirely by us.

## References

- Ardila, R., Branson, M., Davis, K., Kohler, M., Meyer, J., Henretty, M., Morais, R., Saunders, L., Tyers, F., & Weber, G. (2020). Common Voice: A massively-multilingual speech corpus. *Proceedings of the 12th Language Resources and Evaluation Conference (LREC 2020)*, 4218–4222.
- Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification. *Proc. Interspeech 2020*, 3830–3834.
- Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D., & Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Proc. Interspeech 2019*, 2613–2617.
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., & Sutskever, I. (2023). Robust speech recognition via large-scale weak supervision. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*, PMLR 202, 28492–28518.
- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). Distributionally robust neural networks for group shifts: On the importance of regularization for worst-case generalization. *International Conference on Learning Representations (ICLR 2020)*.
- Sanabria, R., Bogoychev, N., Markl, N., Carmantini, A., Klejch, O., & Bell, P. (2023). The Edinburgh International Accents of English Corpus: Towards the democratization of English ASR. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2023)*.
- Sohoni, N., Dunnmon, J., Angus, G., Gu, A., & Ré, C. (2020). No subclass left behind: Fine-grained robustness in coarse-grained classification problems. *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*.
- Swain, M., Maji, B., Mishra, J., Schedl, M., Søgaard, A., & Jensen, J. R. (2026). Towards fair ASR for second language speakers using fairness prompted finetuning. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2026)*.
- Veliche, I.-E., & Fung, P. (2023). Improving fairness and robustness in end-to-end speech recognition through unsupervised clustering. *IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP 2023)*.
