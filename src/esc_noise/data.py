"""ESC-50 metadata, label mapping, fold split and log-mel feature extraction (Sections 2-4)."""

import os

import librosa
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def load_metadata(meta_csv):
    """Read esc50.csv and add an integer `label` column (alphabetical class order)."""
    df = pd.read_csv(meta_csv)
    categories = sorted(df["category"].unique())
    category_to_idx = {c: i for i, c in enumerate(categories)}
    idx_to_category = {i: c for c, i in category_to_idx.items()}
    df["label"] = df["category"].map(category_to_idx)
    return df, categories, category_to_idx, idx_to_category


def split_by_folds(df, train_folds, val_fold, test_fold):
    """Index arrays and DataFrames for the predefined ESC-50 folds."""
    folds = df["fold"].values
    idx = {
        "train": np.where(np.isin(folds, train_folds))[0],
        "val": np.where(folds == val_fold)[0],
        "test": np.where(folds == test_fold)[0],
    }
    frames = {
        "train": df[df["fold"].isin(train_folds)].copy(),
        "val": df[df["fold"] == val_fold].copy(),
        "test": df[df["fold"] == test_fold].copy(),
    }
    return idx, frames


def load_clip(audio_path, audio_cfg):
    """Load a clip as mono at the target rate, fixed to `duration_s` seconds."""
    sr = audio_cfg["sample_rate"]
    y, _ = librosa.load(audio_path, sr=sr, mono=True)
    return librosa.util.fix_length(y, size=sr * audio_cfg["duration_s"])


def audio_to_log_mel(audio, audio_cfg):
    """128-band log-mel spectrogram, dB relative to the clip maximum."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        hop_length=audio_cfg["hop_length"],
        n_mels=audio_cfg["n_mels"],
        power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def extract_log_mel(audio_path, audio_cfg):
    return audio_to_log_mel(load_clip(audio_path, audio_cfg), audio_cfg)


def build_clean_features(df, audio_dir, audio_cfg, cache_path=None):
    """Clean log-mel features for every clip: X (N, 1, 128, 216) and y (N,).

    Optionally cached to `cache_path` (.npz) because extraction takes several minutes.
    """
    if cache_path and os.path.exists(cache_path):
        data = np.load(cache_path)
        return data["X"], data["y"]

    X, y = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing audio"):
        X.append(extract_log_mel(os.path.join(audio_dir, row["filename"]), audio_cfg))
        y.append(row["label"])
    X = np.expand_dims(np.array(X, dtype=np.float32), axis=1)
    y = np.array(y, dtype=np.int64)

    if cache_path:
        np.savez(cache_path, X=X, y=y)
    return X, y
