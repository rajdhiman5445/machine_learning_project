"""Seeding, device selection and environment recording."""

import json
import platform
import random
import sys

import numpy as np
import torch


def set_seed(seed=42):
    """Fix all random seeds (same as Section 5 of the notebook)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def environment_info():
    """Versions and hardware, saved next to every run for traceability."""
    import librosa
    import pandas
    import sklearn

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "pandas": pandas.__version__,
        "librosa": librosa.__version__,
        "scikit-learn": sklearn.__version__,
    }
    return info


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
