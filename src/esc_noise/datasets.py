"""PyTorch datasets for clean (precomputed) and noise-augmented (on-the-fly) training."""

import os

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import audio_to_log_mel, load_clip
from .noise import augment_audio


class ESC50Dataset(Dataset):
    """Precomputed clean log-mel features."""

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class AugmentedESC50Dataset(Dataset):
    """A fresh noisy version of each clip every time it is drawn (every epoch)."""

    def __init__(self, dataframe, audio_dir, training_noises, audio_cfg, snr_choices):
        self.dataframe = dataframe.reset_index(drop=True)
        self.audio_dir = audio_dir
        self.training_noises = training_noises
        self.audio_cfg = audio_cfg
        self.snr_choices = snr_choices

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        clean = load_clip(os.path.join(self.audio_dir, row["filename"]), self.audio_cfg)
        noisy = augment_audio(clean, self.training_noises, self.audio_cfg, self.snr_choices)
        features = np.expand_dims(audio_to_log_mel(noisy, self.audio_cfg), axis=0)
        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(int(row["label"]), dtype=torch.long),
        )
