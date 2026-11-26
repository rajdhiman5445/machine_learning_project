"""Evaluate both trained models on clean audio and on 72 seeded noisy test sets.

8 DEMAND environments x 3 SNRs (0, 5, 10 dB) x 3 trials. Each trial uses
np.random.default_rng(eval_seed + trial) to pick a random channel and segment per
test clip, so both models are scored on identical, reproducible audio.

Usage:
    python scripts/evaluate.py [--checkpoint-dir checkpoints]

By default the checkpoints in checkpoints/ (the ones from the submitted run) are
used. Pass --checkpoint-dir outputs/checkpoints to evaluate freshly trained ones.

Outputs (outputs/):
    final_clean_results.csv, clean_test_predictions.csv
    repeated_noise_results.csv, repeated_noise_predictions.pkl
"""

import argparse
import os
import pickle

import pandas as pd
from torch.utils.data import DataLoader

import _bootstrap  # noqa: F401
from esc_noise.config import REPO_ROOT, default_paths, load_config
from esc_noise.data import build_clean_features, load_metadata, split_by_folds
from esc_noise.datasets import ESC50Dataset
from esc_noise.evaluation import load_clean_test_audio, predict, repeated_noisy_evaluation
from esc_noise.model import load_checkpoint
from esc_noise.noise import EvaluationNoiseSampler, all_channel_files
from esc_noise.utils import environment_info, get_device, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--checkpoint-dir", default=os.path.join(REPO_ROOT, "checkpoints"))
    ap.add_argument("--noise-cache-size", type=int, default=16,
                    help="Decoded DEMAND channels kept in memory (speed only; results unchanged)")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    paths = default_paths(args.data_dir, args.output_dir)
    paths.make_dirs()
    a, s, t, n, e = cfg["audio"], cfg["split"], cfg["training"], cfg["noise"], cfg["evaluation"]
    device = get_device()
    print("Using device:", device)

    models = {
        name: load_checkpoint(os.path.join(args.checkpoint_dir, f"{name}_cnn_best.pth"), device,
                              t["num_classes"], t["dropout"])
        for name in ("baseline", "augmented")
    }

    df, categories, _, _ = load_metadata(paths.esc50_meta)
    idx, frames = split_by_folds(df, s["train_folds"], s["val_fold"], s["test_fold"])

    # --- Clean test (Section 10) ---
    X, y = build_clean_features(df, paths.esc50_audio_dir, a,
                                cache_path=os.path.join(paths.cache_dir, "clean_logmel.npz"))
    test_loader = DataLoader(ESC50Dataset(X[idx["test"]], y[idx["test"]]),
                             batch_size=t["batch_size"], shuffle=False)
    clean_rows, clean_preds = [], {"filename": frames["test"]["filename"].values}
    for name, model in models.items():
        acc, f1, true, pred = predict(model, test_loader, device)
        print(f"Clean test | {name:9s}: acc {acc*100:.2f}%  macro-F1 {f1:.4f}")
        clean_rows.append({"model": name.capitalize(), "clean_accuracy": acc, "clean_macro_f1": f1})
        clean_preds["true_label"] = true
        clean_preds[f"{name}_prediction"] = pred
    pd.DataFrame(clean_rows).to_csv(os.path.join(paths.output_dir, "final_clean_results.csv"), index=False)
    pd.DataFrame(clean_preds).to_csv(os.path.join(paths.output_dir, "clean_test_predictions.csv"), index=False)

    # --- Repeated noisy evaluation (Section 12) ---
    envs = n["familiar_environments"] + n["unseen_environments"]
    sampler = EvaluationNoiseSampler(all_channel_files(paths.demand_extracted_dir, envs), a,
                                     cache_size=args.noise_cache_size)
    clean_clips = load_clean_test_audio(frames["test"], paths.esc50_audio_dir, a)
    results_df, predictions = repeated_noisy_evaluation(
        models, clean_clips, frames["test"]["label"].values, envs, e["snr_db"], e["num_trials"],
        sampler, a, e["seed"], device, t["batch_size"])

    results_df.to_csv(os.path.join(paths.output_dir, "repeated_noise_results.csv"), index=False)
    with open(os.path.join(paths.output_dir, "repeated_noise_predictions.pkl"), "wb") as f:
        pickle.dump(predictions, f)
    save_json({"checkpoint_dir": args.checkpoint_dir, "config": cfg, "environment": environment_info()},
              os.path.join(paths.output_dir, "evaluation_run_info.json"))
    print("Saved evaluation outputs to", paths.output_dir)


if __name__ == "__main__":
    main()
