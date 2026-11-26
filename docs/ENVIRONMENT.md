# Environment of the submitted run

| Item | Value |
|------|-------|
| Platform | Google Colab |
| Accelerator | NVIDIA Tesla T4 (notebook metadata: `accelerator: GPU`, `gpuType: T4`) |
| Python | 3.12 (Colab default) |
| Exact package versions | [`../requirements-colab-lock.txt`](../requirements-colab-lock.txt) |
| Storage | Google Drive, `MyDrive/Environmental_Sound_Project/` |

## How `requirements-colab-lock.txt` is produced

Run this cell in the same Colab runtime type used for the project (GPU, T4), after the
notebook's `!pip install librosa soundfile -q` cell:

```python
!python --version
!nvidia-smi --query-gpu=name,driver_version --format=csv
import torch, librosa, numpy, sklearn
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
print("librosa", librosa.__version__, "numpy", numpy.__version__, "sklearn", sklearn.__version__)
!pip freeze > /content/drive/MyDrive/Environmental_Sound_Project/requirements-colab-lock.txt
```

Copy the resulting file into the repository root, replacing the placeholder.

Every run of `scripts/train.py` and `scripts/evaluate.py` also writes the versions it actually
used to `outputs/*_run_info.json`.
