# Results of the submitted run

`notebook_run/` holds the outputs of the executed notebook
(`notebooks/Environmental_Sound_Classifier_final.ipynb`), extracted with

```bash
python scripts/extract_notebook_outputs.py notebooks/Environmental_Sound_Classifier_final.ipynb --out results/notebook_run
```

| Folder | Contents |
|--------|----------|
| `figures/` | Training curves, performance vs SNR, per-environment accuracy, confusion matrices (clean / familiar / unseen), per-class gain, major-category F1 |
| `tables/` | Final results table (mean ± std over 3 trials), group summary by SNR with drop vs clean, augmentation gain, per-environment gain, top confusions, per-class analyses |
| `logs/` | Per-epoch training logs of both models, clean test results, research-question answers (Section 13.7) |

Tables extracted from the notebook are **rounded as displayed**. The full-precision CSVs saved by
the notebook to Google Drive (`stage1_outputs/`) can be placed in `results/stage1_outputs/`.
A re-run writes the same files at full precision to `outputs/` (see `scripts/analyze.py`).

Checksums: `SHA256SUMS.txt`.
