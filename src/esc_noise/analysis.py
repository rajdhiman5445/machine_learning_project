"""Final analysis: tables, gains, confusion matrices and per-class F1 (Section 13)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

MODEL_ORDER = ["Baseline", "Augmented"]
COLORS = {"Baseline": "tab:blue", "Augmented": "tab:orange"}
MAJOR_GROUPS = ["Animals", "Natural soundscapes & water", "Human non-speech",
                "Interior / domestic", "Exterior / urban"]


def fmt(mean, std, scale=1.0, digits=2):
    return f"{mean*scale:.{digits}f} ± {std*scale:.{digits}f}"


def to_long(results_df, familiar_envs):
    results_df = results_df.copy()
    results_df["noise_type"] = np.where(results_df["environment"].isin(familiar_envs), "Familiar", "Unseen")
    return pd.concat([
        pd.DataFrame({
            "environment": results_df["environment"], "noise_type": results_df["noise_type"],
            "snr_db": results_df["snr_db"], "trial": results_df["trial"], "model": name,
            "accuracy": results_df[f"{prefix}_accuracy"], "macro_f1": results_df[f"{prefix}_macro_f1"],
        })
        for name, prefix in [("Baseline", "baseline"), ("Augmented", "augmented")]
    ], ignore_index=True)


def condition_table(long_df):
    """Mean and std over trials for each (environment, SNR, model). Section 13.1."""
    return (long_df.groupby(["noise_type", "environment", "snr_db", "model"])
            .agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                 f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"))
            .reset_index())


def _summarise(frame, keys):
    return (frame.groupby(keys)
            .agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                 f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"))
            .reset_index())


def group_summary(long_df, clean_ref):
    """Average over trials per environment, then mean/std across environments. Section 13.2."""
    env_level = (long_df.groupby(["noise_type", "environment", "snr_db", "model"])[["accuracy", "macro_f1"]]
                 .mean().reset_index())
    by_snr = _summarise(env_level, ["noise_type", "snr_db", "model"])
    pooled = _summarise(env_level, ["noise_type", "model"])
    pooled["snr_db"] = "all"
    gs = pd.concat([by_snr, pooled], ignore_index=True)
    gs["clean_acc"] = [clean_ref[(m, "accuracy")] for m in gs["model"]]
    gs["clean_f1"] = [clean_ref[(m, "macro_f1")] for m in gs["model"]]
    gs["acc_drop_pp"] = (gs["clean_acc"] - gs["acc_mean"]) * 100
    gs["f1_drop"] = gs["clean_f1"] - gs["f1_mean"]
    return gs, by_snr


def gain_table(gs, clean_ref):
    g = gs.pivot_table(index=["noise_type", "snr_db"], columns="model", values=["acc_mean", "f1_mean"])
    out = pd.DataFrame({
        "Acc gain (pp)": (g[("acc_mean", "Augmented")] - g[("acc_mean", "Baseline")]) * 100,
        "Macro-F1 gain": g[("f1_mean", "Augmented")] - g[("f1_mean", "Baseline")],
    })
    out.loc[("Clean", "-"), :] = [
        (clean_ref[("Augmented", "accuracy")] - clean_ref[("Baseline", "accuracy")]) * 100,
        clean_ref[("Augmented", "macro_f1")] - clean_ref[("Baseline", "macro_f1")],
    ]
    return out


def plot_performance_vs_snr(by_snr, clean_ref, snr_order, path):
    x_pos = list(range(len(snr_order))) + [len(snr_order)]
    x_lab = [f"{s} dB" for s in snr_order] + ["Clean"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey="row")
    for r, (metric, key, ylabel, scale) in enumerate([("acc", "accuracy", "Accuracy (%)", 100),
                                                      ("f1", "macro_f1", "Macro-F1", 1)]):
        for c, nt in enumerate(["Familiar", "Unseen"]):
            ax = axes[r, c]
            for m in MODEL_ORDER:
                sub = by_snr[(by_snr.noise_type == nt) & (by_snr.model == m)].set_index("snr_db").loc[snr_order]
                means = list(sub[f"{metric}_mean"] * scale) + [clean_ref[(m, key)] * scale]
                stds = list(sub[f"{metric}_std"] * scale)
                ax.errorbar(x_pos[:-1], means[:-1], yerr=stds, marker="o", capsize=4, color=COLORS[m], label=m)
                ax.plot(x_pos[-2:], means[-2:], linestyle=":", color=COLORS[m])
                ax.scatter(x_pos[-1], means[-1], marker="*", s=180, color=COLORS[m], zorder=3)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_lab)
            ax.set_title(f"{nt} noise: {ylabel}")
            ax.set_xlabel("Test condition (SNR)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend()
    plt.suptitle("Performance vs SNR: Baseline vs Augmented CNN", fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_per_environment(cond, clean_ref, env_order, familiar_envs, snr_order, path):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True)
    for ax, env in zip(axes.flatten(), env_order):
        for m in MODEL_ORDER:
            sub = cond[(cond.environment == env) & (cond.model == m)].set_index("snr_db").loc[snr_order]
            ax.errorbar(snr_order, sub.acc_mean * 100, yerr=sub.acc_std * 100, marker="o", capsize=3,
                        color=COLORS[m], label=m)
            ax.axhline(clean_ref[(m, "accuracy")] * 100, color=COLORS[m], linestyle="--", alpha=0.5, linewidth=1)
        ax.set_title(f"{env} ({'familiar' if env in familiar_envs else 'unseen'})")
        ax.set_xticks(snr_order)
        ax.set_xlabel("SNR (dB)")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].legend(title="dashed = clean accuracy", fontsize=8)
    plt.suptitle("Accuracy vs SNR per noise environment", fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def environment_gain(cond):
    return (cond.pivot_table(index=["noise_type", "environment", "snr_db"], columns="model", values="acc_mean")
            .assign(gain_pp=lambda d: (d["Augmented"] - d["Baseline"]) * 100))


def pool_predictions(predictions, environments, snr_levels):
    y_true, base, aug = [], [], []
    for key, p in predictions.items():
        env, snr_part, _ = key.rsplit("_", 2)
        if env in environments and int(snr_part.replace("dB", "")) in snr_levels:
            y_true.extend(p["true_labels"])
            base.extend(p["baseline_predictions"])
            aug.extend(p["augmented_predictions"])
    return np.array(y_true), np.array(base), np.array(aug)


def plot_confusion_pair(y_true, base, aug, categories, name, path):
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    im = None
    for ax, pred, model in [(axes[0], base, "Baseline"), (axes[1], aug, "Augmented")]:
        cm = confusion_matrix(y_true, pred, labels=np.arange(len(categories)), normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(categories)))
        ax.set_yticks(np.arange(len(categories)))
        ax.set_xticklabels(categories, rotation=90, fontsize=6)
        ax.set_yticklabels(categories, fontsize=6)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(f"{model} CNN: {name}")
    fig.colorbar(im, ax=axes, fraction=0.02, label="Fraction of true class")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def top_confusions(y_true, y_pred, categories, top_n=10):
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(categories)))
    totals = cm.sum(axis=1)
    rows = [(categories[t], categories[p], int(cm[t, p]), cm[t, p] / totals[t] * 100)
            for t in range(cm.shape[0]) for p in range(cm.shape[1]) if t != p and cm[t, p] > 0]
    rows.sort(key=lambda r: r[2], reverse=True)
    return pd.DataFrame(rows[:top_n], columns=["True class", "Predicted as", "Count", "% of true class"]).round(1)


def per_class_table(categories, class_to_target, clean, fam, uns):
    """clean/fam/uns are (y_true, baseline_pred, augmented_pred) tuples. Section 13.6."""
    labels = np.arange(len(categories))

    def f1c(t, p):
        return f1_score(t, p, labels=labels, average=None, zero_division=0)

    df = pd.DataFrame({
        "class": categories,
        "base_clean": f1c(clean[0], clean[1]), "aug_clean": f1c(clean[0], clean[2]),
        "base_familiar": f1c(fam[0], fam[1]), "aug_familiar": f1c(fam[0], fam[2]),
        "base_unseen": f1c(uns[0], uns[1]), "aug_unseen": f1c(uns[0], uns[2]),
    })
    df["major_group"] = [MAJOR_GROUPS[class_to_target[c] // 10] for c in df["class"]]
    df["base_noise_drop"] = df["base_clean"] - (df["base_familiar"] + df["base_unseen"]) / 2
    df["aug_gain_familiar"] = df["aug_familiar"] - df["base_familiar"]
    df["aug_gain_unseen"] = df["aug_unseen"] - df["base_unseen"]
    df["aug_change_clean"] = df["aug_clean"] - df["base_clean"]
    df["noisy_f1_both"] = df[["base_familiar", "aug_familiar", "base_unseen", "aug_unseen"]].mean(axis=1)
    return df


def plot_per_class_gain(class_df, path):
    d = class_df.sort_values("aug_gain_unseen")
    fig, ax = plt.subplots(figsize=(9, 13))
    ax.barh(d["class"], d["aug_gain_unseen"],
            color=["tab:green" if v > 0 else "tab:red" for v in d["aug_gain_unseen"]])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("F1 gain from augmentation (Augmented − Baseline), unseen noise")
    ax.set_title("Per-class effect of noise augmentation under unseen noise")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_major_groups(group_f1, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    x = np.arange(len(MAJOR_GROUPS))
    w = 0.38
    for ax, cond in zip(axes, ["clean", "familiar", "unseen"]):
        ax.bar(x - w / 2, group_f1[f"base_{cond}"], w, label="Baseline", color=COLORS["Baseline"])
        ax.bar(x + w / 2, group_f1[f"aug_{cond}"], w, label="Augmented", color=COLORS["Augmented"])
        ax.set_xticks(x)
        ax.set_xticklabels(MAJOR_GROUPS, rotation=30, ha="right", fontsize=9)
        ax.set_title(f"{cond.capitalize()} audio")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean per-class F1")
    axes[0].legend()
    plt.suptitle("Effect of noise and augmentation by ESC-50 major category", fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history_df, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Training Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    axes[0].set_ylabel("Loss")
    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="Training Accuracy")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], label="Validation Accuracy")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True)
        ax.legend()
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save(path_dir, name, frame, index=False):
    frame.to_csv(os.path.join(path_dir, name), index=index)
