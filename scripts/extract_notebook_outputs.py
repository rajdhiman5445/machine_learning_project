"""Extract the figures and result tables stored in the executed notebook.

These are the exact outputs of the submitted run, so they can be compared with a
re-run without opening Colab.

Usage:
    python scripts/extract_notebook_outputs.py notebooks/Environmental_Sound_Classifier_final.ipynb \
        --out results/notebook_run
"""

import argparse
import base64
import json
import os
import re
from io import StringIO

import pandas as pd

# notebook cell index -> output file name(s), in output order
FIGURES = {
    45: ["baseline_loss_curve"], 46: ["baseline_accuracy_curve"],
    95: ["augmented_accuracy_curve"], 96: ["augmented_loss_curve"],
    153: ["performance_vs_snr"], 155: ["accuracy_per_environment"],
    157: ["confusion_clean", "confusion_familiar_noise", "confusion_unseen_noise"],
    161: ["per_class_gain_unseen", "major_category_f1"],
}
TABLES = {
    102: ["clean_test_comparison"],
    144: ["familiar_vs_unseen_summary"], 145: ["variability_across_conditions"],
    149: ["final_results_table"],
    151: ["group_summary_by_snr", "augmentation_gain"],
    155: ["environment_gain_pp"],
    158: ["top_confusions_familiar_baseline", "top_confusions_familiar_augmented",
          "top_confusions_unseen_baseline", "top_confusions_unseen_augmented"],
    160: ["per_class_most_affected_by_noise", "per_class_most_improved_unseen",
          "per_class_hurt_most_unseen", "per_class_hardest_under_noise"],
    161: ["major_category_f1"],
}
TEXT = {44: "baseline_training_log", 94: "augmented_training_log", 101: "clean_test_results",
        147: "clean_reference", 163: "research_question_answers"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--out", default="results/notebook_run")
    args = ap.parse_args()

    nb = json.load(open(args.notebook))
    fig_dir, tab_dir, log_dir = (os.path.join(args.out, d) for d in ("figures", "tables", "logs"))
    for d in (fig_dir, tab_dir, log_dir):
        os.makedirs(d, exist_ok=True)

    for i, cell in enumerate(nb["cells"]):
        outputs = cell.get("outputs", [])
        pngs = [o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {})]
        for name, png in zip(FIGURES.get(i, []), pngs):
            with open(os.path.join(fig_dir, f"{name}.png"), "wb") as f:
                f.write(base64.b64decode(png))

        htmls = ["".join(o["data"]["text/html"]) for o in outputs
                 if "text/html" in o.get("data", {}) and "<table" in "".join(o["data"]["text/html"])]
        for name, html in zip(TABLES.get(i, []), htmls):
            table = pd.read_html(StringIO(html))[0]
            if isinstance(table.columns, pd.MultiIndex):  # flatten pandas multi-level headers
                table.columns = [" | ".join(p for p in map(str, col) if not p.startswith("Unnamed")) or f"col{j}"
                                 for j, col in enumerate(table.columns)]
            table.to_csv(os.path.join(tab_dir, f"{name}.csv"), index=False)

        if i in TEXT:
            text = "".join("".join(o.get("text", "")) for o in outputs if o.get("output_type") == "stream")
            text = re.sub(r"\r[^\n]*", "", text)  # drop progress-bar redraws
            with open(os.path.join(log_dir, f"{TEXT[i]}.txt"), "w") as f:
                f.write(text)

    print("Extracted to", args.out)


if __name__ == "__main__":
    main()
