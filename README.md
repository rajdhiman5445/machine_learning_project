# Does Noise Augmentation Improve Environmental Sound Classification under Unseen Noise?

**Research question.** Does training an environmental sound classifier with background noise
improve its ability to recognise sounds under *previously unseen* noise conditions, compared
with training on clean audio alone?

| | Experiment A: Baseline | Experiment B: Augmented |
|---|---|---|
| Training audio | Clean ESC-50 | ESC-50 + random DEMAND noise (DKITCHEN, DLIVING, OOFFICE, OMEETING) at 0/5/10 dB SNR, re-drawn every epoch |
| Model, splits, optimiser, LR, batch, epochs, initial weights | identical | identical |

Both models are evaluated on the **same** 400 ESC-50 fold-5 test clips: clean, with
**familiar** noise (the 4 augmentation environments) and with **unseen** noise
(STRAFFIC, TCAR, TBUS, NPARK), each at 0, 5 and 10 dB SNR × 3 seeded trials (72 noisy test sets).

---

## Key results (submitted run)

| Condition | Baseline acc. | Augmented acc. | Gain | Baseline macro-F1 | Augmented macro-F1 |
|-----------|--------------:|---------------:|-----:|------------------:|-------------------:|
| Clean | 49.25 % | 42.25 % | −7.00 pp | 0.463 | 0.371 |
| Familiar noise (mean of 0/5/10 dB) | 31.70 ± 7.39 % | 37.35 ± 4.37 % | **+5.65 pp** | 0.282 | 0.334 |
| Unseen noise (mean of 0/5/10 dB) | 34.99 ± 8.85 % | 34.51 ± 8.54 % | −0.48 pp | 0.319 | 0.307 |

± is the standard deviation across the 4 environments of each group. Accuracy drop from clean
to noisy: baseline 17.55 pp (familiar) / 14.26 pp (unseen); augmented 4.90 pp / 7.74 pp.

**Answer:** noise augmentation clearly improves robustness to the noise types it was trained
on (better in 10/12 familiar conditions). It does **not** improve accuracy under unseen
noise (better in 6/12 unseen conditions, mean −0.48 pp), and it costs 7 pp of clean accuracy.
It does make performance more stable: the gap between clean and noisy accuracy shrinks from
15.9 pp to 6.3 pp. See [`results/`](results/) for every table and figure, and the notebook's
Section 14 for limitations.

---

## Repository structure

```
.
├── README.md                     ← this file: overview + how to reproduce
├── REPRODUCIBILITY.md            ← reproducibility declaration, artifacts, determinism notes
├── requirements.txt              ← pip environment
├── environment.yml               ← conda environment
├── requirements-colab-lock.txt   ← exact package versions of the submitted Colab run
├── configs/
│   └── experiment.yaml           ← every hyper-parameter and seed
├── notebooks/
│   └── Environmental_Sound_Classifier_final.ipynb   ← original executed notebook (with outputs)
├── src/esc_noise/                ← importable code, ported 1:1 from the notebook
│   ├── config.py                 paths + config loading
│   ├── data.py                   metadata, fold split, log-mel features
│   ├── noise.py                  DEMAND loading, SNR mixing, augmentation, seeded eval sampler
│   ├── datasets.py               clean and on-the-fly augmented PyTorch datasets
│   ├── model.py                  BaselineCNN
│   ├── training.py               training loop, best-val-loss checkpointing
│   ├── evaluation.py             clean + repeated noisy evaluation
│   ├── analysis.py               final tables, confusion matrices, per-class analysis, plots
│   └── utils.py                  seeding, device, environment info
├── scripts/
│   ├── download_data.py          fetch ESC-50 (GitHub) + DEMAND (Zenodo)
│   ├── train.py                  --experiment baseline | augmented
│   ├── evaluate.py               clean + 72 noisy conditions
│   ├── analyze.py                Section 13 tables/figures + summary.json
│   ├── run_all.sh                whole pipeline in one command
│   ├── compute_checksums.py      SHA-256 manifest of artifacts
│   ├── export_git_log.sh         writes docs/COMMIT_LOG.md (hashes + timestamps)
│   └── extract_notebook_outputs.py  pulls figures/tables/logs out of the notebook
├── checkpoints/                  ← trained weights of the submitted run (~0.4 MB each)
├── results/notebook_run/         ← figures, tables and logs of the submitted run
├── data/                         ← datasets are downloaded here (git-ignored; see data/README.md)
└── docs/
    ├── COMMIT_LOG.md             ← commit hashes and timestamps
    └── ENVIRONMENT.md            ← hardware/software of the submitted run
```

Dataset files are **not** committed; both datasets are public and downloaded by a script
(see [`data/README.md`](data/README.md)).

---

## How to reproduce

### 1. Set up the environment

```bash
git clone <this-repository-url>
cd environmental-sound-noise-robustness
```

With pip (Python ≥ 3.10):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate esc-noise
```

To match the submitted run exactly, use `pip install -r requirements-colab-lock.txt` on
Google Colab with a T4 GPU (see [Reproducibility](REPRODUCIBILITY.md#expected-agreement)).

### 2. Download the data (about 3-4 GB of disk including extracted files)

```bash
python scripts/download_data.py
```

### 3a. Reproduce the results from the submitted checkpoints (no training)

```bash
python scripts/evaluate.py --checkpoint-dir checkpoints
python scripts/analyze.py
```

### 3b. Reproduce everything from scratch (train + evaluate; use a GPU)

```bash
bash scripts/run_all.sh
```

or step by step:

```bash
python scripts/train.py --experiment baseline
python scripts/train.py --experiment augmented
python scripts/evaluate.py --checkpoint-dir outputs/checkpoints
python scripts/analyze.py
```

All outputs go to `outputs/` (git-ignored): checkpoints, training histories, the 72-row
`repeated_noise_results.csv`, prediction pickles, the `final_*.csv` tables, `summary.json`
and the figures. Compare them with [`results/notebook_run/`](results/notebook_run/).

### 3c. Run the original notebook

Open `notebooks/Environmental_Sound_Classifier_final.ipynb` in Google Colab (GPU runtime),
then choose *Runtime → Restart session and run all*. It mounts Google Drive and stores data and
outputs under `MyDrive/Environmental_Sound_Project/`. Sections 11 and 12 are preliminary;
Section 13 has the final results.

### Running time (Colab T4)

| Step | Time recorded in the notebook |
|------|-------------|
| Clean feature extraction (2,000 clips) | 3 min 44 s |
| Train baseline (30 epochs, precomputed features) | not timed (short) |
| Train augmented (30 epochs) | not timed; the slowest training step, because every clip is reloaded and re-mixed with noise every epoch |
| Repeated noisy evaluation (72 × 400 clips) | 102.6 min. `scripts/evaluate.py` keeps all 16 channels of an environment in memory instead of 2, which is faster and gives identical audio |
| Analysis | seconds |

---

## Method summary

* **Features:** mono, 22,050 Hz, fixed 5 s, 128-band log-mel (n_fft 2048, hop 512), dB relative to clip max → 1×128×216.
* **Split:** ESC-50 folds 1-3 train (1,200), fold 4 validation (400, model selection), fold 5 test (400).
* **Model:** 3 × (Conv3×3-BN-ReLU-MaxPool) with 32/64/128 channels → global average pool → dropout 0.3 → linear(50).
* **Training:** Adam, lr 1e-3, batch 32, 30 epochs, cross-entropy; keep the epoch with the lowest validation loss. Seed 42.
* **Noise mixing:** noise scaled so 20·log10(RMS_s/RMS_n) = target SNR; rescaled with one gain if the mixture clips.
* **Augmentation:** for every training sample in every epoch, a random familiar environment (channel 1), a random 5 s segment and a random SNR ∈ {0, 5, 10} dB.
* **Evaluation:** for each environment × SNR × trial, `np.random.default_rng(42 + trial)` picks one of the 16 DEMAND channels and a segment for every test clip. Metrics are accuracy and macro-F1, plus confusion matrices and per-class F1.

## Data licences

ESC-50 (CC BY-NC 3.0) and DEMAND (CC BY-SA 3.0) are not redistributed here; see
[`data/README.md`](data/README.md) for sources and citations.
