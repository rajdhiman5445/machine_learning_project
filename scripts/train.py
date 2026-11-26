"""Train Experiment A (baseline, clean audio) or Experiment B (noise-augmented).

Both experiments share architecture, splits, optimizer, learning rate, batch size,
epochs and initial weights (same seed). Only the training audio differs.

Usage:
    python scripts/train.py --experiment baseline
    python scripts/train.py --experiment augmented

Outputs (in outputs/ by default):
    checkpoints/{baseline,augmented}_cnn_best.pth   lowest-validation-loss weights
    {experiment}_training_history.csv               per-epoch loss / accuracy
    figures/{experiment}_training_curves.png
    {experiment}_run_info.json                      config, versions, hardware, best epoch
"""

import argparse
import os

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from esc_noise.analysis import plot_training_curves
from esc_noise.config import default_paths, load_config
from esc_noise.data import build_clean_features, load_metadata, split_by_folds
from esc_noise.datasets import AugmentedESC50Dataset, ESC50Dataset
from esc_noise.model import BaselineCNN
from esc_noise.noise import load_training_noises
from esc_noise.training import fit
from esc_noise.utils import environment_info, get_device, save_json, set_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", choices=["baseline", "augmented"], required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    paths = default_paths(args.data_dir, args.output_dir)
    paths.make_dirs()
    a, s, t, n = cfg["audio"], cfg["split"], cfg["training"], cfg["noise"]
    seed = cfg["seed"]
    device = get_device()
    print("Using device:", device)

    set_seed(seed)

    # Clean features (needed by both experiments: validation is always on clean fold 4)
    df, categories, _, _ = load_metadata(paths.esc50_meta)
    X, y = build_clean_features(df, paths.esc50_audio_dir, a,
                                cache_path=os.path.join(paths.cache_dir, "clean_logmel.npz"))
    idx, frames = split_by_folds(df, s["train_folds"], s["val_fold"], s["test_fold"])
    val_loader = DataLoader(ESC50Dataset(X[idx["val"]], y[idx["val"]]),
                            batch_size=t["batch_size"], shuffle=False)

    if args.experiment == "baseline":
        train_loader = DataLoader(ESC50Dataset(X[idx["train"]], y[idx["train"]]),
                                  batch_size=t["batch_size"], shuffle=True)
        set_seed(seed)  # same initial weights for both models
        model = BaselineCNN(t["num_classes"], t["dropout"]).to(device)

        # Notebook parity: the notebook ran one forward pass on a training batch
        # here as a shape check. It draws from the torch RNG (shuffle + dropout),
        # so it is kept to reproduce the exact training trajectory.
        sample_batch, _ = next(iter(train_loader))
        with torch.no_grad():
            model(sample_batch.to(device))
    else:
        training_noises = load_training_noises(paths.demand_extracted_dir, n["familiar_environments"],
                                               a["sample_rate"], n["training_channel"])
        train_ds = AugmentedESC50Dataset(frames["train"], paths.esc50_audio_dir, training_noises,
                                         a, n["train_snr_db"])
        train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True, num_workers=0)
        set_seed(seed)  # same initial weights as the baseline
        model = BaselineCNN(t["num_classes"], t["dropout"]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])

    ckpt = os.path.join(paths.checkpoint_dir, f"{args.experiment}_cnn_best.pth")
    history, best_val_loss, best_epoch = fit(model, train_loader, val_loader, optimizer, criterion,
                                             device, t["epochs"], ckpt)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(paths.output_dir, f"{args.experiment}_training_history.csv"), index=False)
    plot_training_curves(hist_df, f"{args.experiment.capitalize()} CNN - training curves",
                         os.path.join(paths.figure_dir, f"{args.experiment}_training_curves.png"))
    save_json({"experiment": args.experiment, "best_val_loss": best_val_loss, "best_epoch": best_epoch,
               "checkpoint": ckpt, "config": cfg, "environment": environment_info()},
              os.path.join(paths.output_dir, f"{args.experiment}_run_info.json"))
    print("Saved checkpoint:", ckpt)


if __name__ == "__main__":
    main()
