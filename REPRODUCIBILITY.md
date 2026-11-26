# Reproducibility

## Declaration of reproducibility

> I, **[Full name]** (**[Student ID]**), declare that:
>
> 1. All results, tables and figures reported for this project were produced by the code in this
>    repository, executed top-to-bottom in a single session of
>    `notebooks/Environmental_Sound_Classifier_final.ipynb` on Google Colab (NVIDIA T4 GPU).
>    The executed notebook, with all of its outputs, is included unchanged.
> 2. The code in `src/` and `scripts/` is a faithful refactoring of that notebook. It keeps the same
>    preprocessing, model, hyper-parameters, data splits, seeds and the same order of random-number
>    draws.
> 3. The two trained checkpoints in `checkpoints/` are the exact files saved by that run and
>    used to produce the reported results. Their SHA-256 hashes are listed in
>    `checkpoints/SHA256SUMS.txt`.
> 4. Only public datasets were used (ESC-50 and DEMAND). They are downloaded from their official
>    sources by `scripts/download_data.py`; ESC-50 is pinned to a fixed commit.
> 5. No result was selected, edited or tuned on the test fold (ESC-50 fold 5). Model selection used
>    only the validation fold (fold 4).
> 6. Following the instructions in `README.md` with the configuration in `configs/experiment.yaml`
>    reproduces the reported results within the tolerances described below.
>
> Signed: **[Full name]**  Date: **[DD/MM/YYYY]**

---

## Reproducibility artifacts

| Artifact | Location | Purpose |
|----------|----------|---------|
| Executed notebook (all outputs) | `notebooks/Environmental_Sound_Classifier_final.ipynb` | Original record of the submitted run |
| Source code | `src/esc_noise/`, `scripts/` | Re-run the pipeline from the command line |
| Configuration | `configs/experiment.yaml` | Every hyper-parameter, seed, fold, noise environment and SNR |
| Environment | `requirements.txt`, `environment.yml`, `requirements-colab-lock.txt`, `docs/ENVIRONMENT.md` | Software and hardware |
| Data provenance | `data/README.md`, `scripts/download_data.py` | Dataset sources, pinned ESC-50 commit, Zenodo record |
| Trained weights | `checkpoints/*.pth` + `checkpoints/SHA256SUMS.txt` | Re-evaluate without retraining |
| Reported results | `results/notebook_run/` (figures, tables, training logs) + `results/SHA256SUMS.txt` | Reference values to compare a re-run against |
| Version history | `docs/COMMIT_LOG.md` (and `git log`) | Commit hashes and timestamps |

## Sources of randomness and how they are controlled

| Source | Control |
|--------|---------|
| Weight initialisation | `set_seed(42)` immediately before building each model, so both models start from identical weights |
| Mini-batch order (DataLoader shuffle), dropout | Global torch RNG, seeded by `set_seed(42)` |
| Training augmentation (environment, segment, SNR) | Global NumPy RNG, seeded by `set_seed(42)`; draws in the same order as the notebook |
| Noisy test sets | Independent `np.random.default_rng(42 + trial)` for each environment × SNR × trial. The notebook verified that a regenerated set is bit-identical (cell 137: `Features identical: True`) |
| cuDNN | `torch.backends.cudnn.deterministic = True`, `benchmark = False` |
| Data | ESC-50 pinned to commit `33c8ce9e`; DEMAND from a versioned Zenodo record |

**Notebook parity detail.** Before training the baseline, the notebook ran one forward pass on a
training batch as a shape check (cell 39). That consumes random numbers (one shuffle permutation
and one dropout mask), so `scripts/train.py` repeats it to follow the same training trajectory.

## Expected agreement

| What you run | Expected agreement with `results/notebook_run/` |
|--------------|---------------------------------------------------|
| `evaluate.py` + `analyze.py` with the **submitted checkpoints** | Same values up to floating-point rounding, on any hardware. The noisy test audio is seeded and the models are fixed. Tiny differences are possible if a different `librosa`/`soxr` version resamples differently, so use the versions in `requirements-colab-lock.txt` for an exact match |
| Full retraining on **Colab T4** with the locked package versions | Very close to the reported numbers. Some GPU kernels (e.g. cuDNN convolution backward passes) are not bit-deterministic even with `cudnn.deterministic=True`, so individual epochs can differ slightly |
| Full retraining on **CPU or a different GPU / library versions** | Same trends and conclusions; exact numbers will differ by a few percentage points. The notebook's own limitations section notes that run-to-run differences of a few points are expected with only 24 training clips per class |

The qualitative conclusions do not depend on these differences. Augmentation helps under familiar
noise, gives no clear gain under unseen noise, and lowers clean accuracy.

## Known limitations affecting reproducibility

* Each model was trained once (seed 42). Repeated trials vary only the test noise, not training randomness.
* Section 11 of the notebook (preliminary single-run noisy evaluation) draws from the shared global
  NumPy RNG, so its values depend on every cell run before it. It is marked as preliminary, is
  **not** part of the final results, and is not reproduced by the scripts.
