# Reproducibility

## Declaration

All results, tables and figures in this project come from
`notebooks/Environmental_Sound_Classifier_final.ipynb`, run top to bottom in one Google Colab
session (T4 GPU). The executed notebook, with its outputs, is included unchanged. The code in `src/`
and `scripts/` is the same pipeline split into files. It uses the same settings, data splits
and seeds. The checkpoints in `checkpoints/` are the models produced by that run. Only public
datasets (ESC-50 and DEMAND) were used, and the test fold (fold 5) was never used for training
or model selection.

## Artifacts

| Artifact | Location |
|----------|----------|
| Executed notebook | `notebooks/Environmental_Sound_Classifier_final.ipynb` |
| Code | `src/esc_noise/`, `scripts/` |
| Settings (seeds, folds, hyper-parameters) | `configs/experiment.yaml` |
| Environment | `requirements.txt`, `environment.yml` |
| Data sources | `data/README.md`, `scripts/download_data.py` |
| Trained models + SHA-256 | `checkpoints/` |
| Reported results (figures, tables, logs) | `results/notebook_run/` |
| Commit hashes and timestamps | `docs/COMMIT_LOG.md` |

## Randomness

* `set_seed(42)` fixes Python, NumPy and PyTorch seeds and makes cuDNN deterministic. It is called
  before each model is built, so both models start from the same weights.
* Each noisy test set uses its own generator, `np.random.default_rng(42 + trial)`, so both models
  are tested on identical noisy audio. The notebook checks that a regenerated set is identical
  (cell 137).

## What to expect from a re-run

* **Using the provided checkpoints** (`evaluate.py` + `analyze.py`): the same numbers as in
  `results/notebook_run/`.
* **Retraining from scratch:** close to the reported numbers. GPU kernels are not fully
  deterministic and the dataset is small, so expect differences of a few percentage points.
  The conclusions stay the same.

Section 11 of the notebook is a preliminary, unseeded check and is not part of the final results.
