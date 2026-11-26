# Checkpoints

The two trained models from the submitted run. Both are the epoch with the
**lowest validation loss** (fold 4) out of 30 epochs.

| File | Experiment | Best epoch | Best val. loss | Clean test acc. | Clean test macro-F1 |
|------|------------|-----------:|---------------:|----------------:|--------------------:|
| `baseline_cnn_best.pth`  | A: clean training          | 26 | 1.7861 | 49.25 % | 0.4628 |
| `augmented_cnn_best.pth` | B: DEMAND noise augmentation | 27 | 1.9092 | 42.25 % | 0.3713 |

* Format: PyTorch `state_dict` (load with `torch.load(path, weights_only=True)`).
* Architecture: `src/esc_noise/model.py::BaselineCNN` (~99.6 k parameters, so each file is ~0.4 MB).
  The files are small enough to keep in the repository, so no external hosting is needed.
* Integrity: SHA-256 hashes are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt). Check them with
  `sha256sum -c checkpoints/SHA256SUMS.txt` from the repository root.

### Using them

```bash
# Re-create every number and figure in Section 12-13 from these checkpoints (no training):
python scripts/evaluate.py --checkpoint-dir checkpoints
python scripts/analyze.py
```

```python
from esc_noise.model import load_checkpoint
model = load_checkpoint("checkpoints/baseline_cnn_best.pth", device="cpu")
```

### Origin

The notebook saved them to `/content/drive/MyDrive/Environmental_Sound_Project/stage1_outputs/`
(cells 44 and 94). They were copied here unchanged.
