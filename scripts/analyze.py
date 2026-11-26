"""Produce the final tables, figures and research-question answers (Section 13).

Reads the outputs of scripts/evaluate.py; needs no audio or GPU.

Usage:
    python scripts/analyze.py [--output-dir outputs]
"""

import argparse
import os
import pickle

import pandas as pd

import _bootstrap  # noqa: F401
from esc_noise import analysis as A
from esc_noise.config import default_paths, load_config
from esc_noise.data import load_metadata
from esc_noise.utils import save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else load_config()
    paths = default_paths(args.data_dir, args.output_dir)
    paths.make_dirs()
    out, figs = paths.output_dir, paths.figure_dir
    fam_envs, uns_envs = cfg["noise"]["familiar_environments"], cfg["noise"]["unseen_environments"]
    env_order = fam_envs + uns_envs
    snr_order = sorted(cfg["evaluation"]["snr_db"])

    df, categories, _, _ = load_metadata(paths.esc50_meta)
    class_to_target = df.drop_duplicates("category").set_index("category")["target"]

    clean = pd.read_csv(os.path.join(out, "final_clean_results.csv")).set_index("model")
    clean_ref = {(m, k): clean.loc[m, f"clean_{k}"] for m in A.MODEL_ORDER for k in ("accuracy", "macro_f1")}
    clean_preds = pd.read_csv(os.path.join(out, "clean_test_predictions.csv"))
    results_df = pd.read_csv(os.path.join(out, "repeated_noise_results.csv"))
    with open(os.path.join(out, "repeated_noise_predictions.pkl"), "rb") as f:
        predictions = pickle.load(f)

    # 13.1 / 13.2
    long_df = A.to_long(results_df, fam_envs)
    cond = A.condition_table(long_df)
    gs, by_snr = A.group_summary(long_df, clean_ref)
    gain = A.gain_table(gs, clean_ref)
    env_gain = A.environment_gain(cond)

    # 13.3 / 13.4
    A.plot_performance_vs_snr(by_snr, clean_ref, snr_order, os.path.join(figs, "performance_vs_snr.png"))
    A.plot_per_environment(cond, clean_ref, env_order, fam_envs, snr_order,
                           os.path.join(figs, "accuracy_per_environment.png"))

    # 13.5
    clean_t = (clean_preds["true_label"].values, clean_preds["baseline_prediction"].values,
               clean_preds["augmented_prediction"].values)
    fam_t = A.pool_predictions(predictions, fam_envs, snr_order)
    uns_t = A.pool_predictions(predictions, uns_envs, snr_order)
    for name, triple in [("Clean", clean_t), ("Familiar noise", fam_t), ("Unseen noise", uns_t)]:
        fname = name.lower().replace(" ", "_")
        A.plot_confusion_pair(*triple, categories, name, os.path.join(figs, f"confusion_{fname}.png"))
        if name != "Clean":
            for model, pred in [("baseline", triple[1]), ("augmented", triple[2])]:
                A.top_confusions(triple[0], pred, categories).to_csv(
                    os.path.join(out, f"top_confusions_{fname}_{model}.csv"), index=False)

    # 13.6
    class_df = A.per_class_table(categories, class_to_target, clean_t, fam_t, uns_t)
    group_f1 = class_df.groupby("major_group")[
        ["base_clean", "aug_clean", "base_familiar", "aug_familiar", "base_unseen", "aug_unseen"]
    ].mean().reindex(A.MAJOR_GROUPS)
    A.plot_per_class_gain(class_df, os.path.join(figs, "per_class_gain_unseen.png"))
    A.plot_major_groups(group_f1, os.path.join(figs, "major_category_f1.png"))

    # 13.8 save tables
    cond.to_csv(os.path.join(out, "final_condition_results.csv"), index=False)
    gs.to_csv(os.path.join(out, "final_group_summary.csv"), index=False)
    gain.to_csv(os.path.join(out, "final_augmentation_gain.csv"))
    env_gain.to_csv(os.path.join(out, "final_environment_gain.csv"))
    class_df.to_csv(os.path.join(out, "final_per_class_f1.csv"), index=False)
    group_f1.to_csv(os.path.join(out, "final_major_category_f1.csv"))

    # 13.7 headline answers
    def gv(nt, m, col="acc_mean", snr="all"):
        r = gs[(gs.noise_type == nt) & (gs.model == m) & (gs.snr_db.astype(str) == str(snr))]
        return float(r[col].iloc[0])

    summary = {
        "clean_accuracy": {m: clean_ref[(m, "accuracy")] for m in A.MODEL_ORDER},
        "clean_macro_f1": {m: clean_ref[(m, "macro_f1")] for m in A.MODEL_ORDER},
        "familiar_accuracy_gain_pp": (gv("Familiar", "Augmented") - gv("Familiar", "Baseline")) * 100,
        "unseen_accuracy_gain_pp": (gv("Unseen", "Augmented") - gv("Unseen", "Baseline")) * 100,
        "familiar_macro_f1_gain": gv("Familiar", "Augmented", "f1_mean") - gv("Familiar", "Baseline", "f1_mean"),
        "unseen_macro_f1_gain": gv("Unseen", "Augmented", "f1_mean") - gv("Unseen", "Baseline", "f1_mean"),
        "clean_accuracy_change_pp": (clean_ref[("Augmented", "accuracy")] - clean_ref[("Baseline", "accuracy")]) * 100,
        "conditions_augmented_better": {
            nt: f"{int((env_gain.loc[nt, 'gain_pp'] > 0).sum())}/{len(env_gain.loc[nt])}"
            for nt in ("Familiar", "Unseen")},
        "classes_improved_unseen": f"{int((class_df.aug_gain_unseen > 0).sum())}/{len(class_df)}",
    }
    save_json(summary, os.path.join(out, "summary.json"))
    print(pd.Series(summary).to_string())
    print("Tables in", out, "| figures in", figs)


if __name__ == "__main__":
    main()
