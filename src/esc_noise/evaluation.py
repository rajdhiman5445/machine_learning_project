"""Clean and repeated noisy evaluation (Sections 10 and 12)."""

import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .data import audio_to_log_mel, load_clip
from .noise import mix_audio_with_noise


def predict(model, loader, device):
    """Return (accuracy, macro_f1, true_labels, predictions)."""
    model.eval()
    all_labels, all_preds = [], []
    with torch.no_grad():
        for features, labels in loader:
            preds = model(features.to(device)).argmax(dim=1)
            all_labels.extend(labels.numpy())
            all_preds.extend(preds.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1, all_labels, all_preds


def make_loader(X, y, batch_size=32):
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def load_clean_test_audio(test_df, audio_dir, audio_cfg):
    """Clean test waveforms, loaded once and reused for every noisy condition."""
    return [load_clip(os.path.join(audio_dir, f), audio_cfg) for f in test_df["filename"]]


def generate_noisy_test_dataset(clean_clips, labels, environment, snr_db, trial,
                                sampler, audio_cfg, eval_seed):
    """Noisy test set for one (environment, SNR, trial); fully determined by the seed."""
    rng = np.random.default_rng(eval_seed + trial)
    feats = []
    for clean in clean_clips:
        noise_segment = sampler.segment(environment, rng)
        noisy = mix_audio_with_noise(clean, noise_segment, snr_db)
        feats.append(audio_to_log_mel(noisy, audio_cfg))
    X = np.expand_dims(np.array(feats, dtype=np.float32), axis=1)
    return X, np.asarray(labels, dtype=np.int64)


def repeated_noisy_evaluation(models, clean_clips, labels, environments, snr_levels,
                              num_trials, sampler, audio_cfg, eval_seed, device, batch_size=32):
    """Evaluate every model on identical noisy audio for each environment x SNR x trial.

    `models` is a dict like {"baseline": model_a, "augmented": model_b}.
    Returns (results DataFrame, predictions dict).
    """
    rows, predictions = [], {}
    start = time.time()
    for env in environments:
        for snr_db in snr_levels:
            for trial in range(1, num_trials + 1):
                print(f"Environment: {env} | SNR: {snr_db} dB | Trial: {trial}")
                X, y = generate_noisy_test_dataset(clean_clips, labels, env, snr_db, trial,
                                                   sampler, audio_cfg, eval_seed)
                loader = make_loader(X, y, batch_size)
                row = {"environment": env, "snr_db": snr_db, "trial": trial}
                key = f"{env}_{snr_db}dB_trial{trial}"
                predictions[key] = {}
                for name, model in models.items():
                    acc, f1, true, pred = predict(model, loader, device)
                    row[f"{name}_accuracy"] = acc
                    row[f"{name}_macro_f1"] = f1
                    predictions[key]["true_labels"] = true
                    predictions[key][f"{name}_predictions"] = pred
                rows.append(row)
                del X, y, loader
    print(f"Done: {len(rows)} conditions in {(time.time() - start) / 60:.1f} min")
    return pd.DataFrame(rows), predictions
