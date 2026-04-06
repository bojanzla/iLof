import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils import get_matched_sample_indices
from src.experiment import Experiment


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def plot_tech_signals_by_label(df, tech_label, outpath):
    """Plot 2x2 grid of raw signals for 2 healthy and 2 pathological samples."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.flatten()

    classes = sorted(df["Label"].unique())
    selected = []
    for cls in classes:
        subset = df[df["Label"] == cls].iloc[:2]
        selected.extend(subset.iterrows())

    for i, (_, row) in enumerate(selected):
        axs[i].plot(row["Wavenumbers"], row["Signal"], color="green")
        axs[i].set_title(
            f"{tech_label} - Sample {row['SampleID']} (Label: {row['Label']})")
        axs[i].set_xlabel("Wavenumber")
        axs[i].set_ylabel("Raw Intensity")

    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


import matplotlib.pyplot as plt
import numpy as np


import matplotlib.pyplot as plt
import numpy as np

def plot_class_means_with_outliers(signals, wavenumbers, labels, sample_ids, tech_label, outdir):
    """
    Plot class mean and highlight signals considered outliers in a 2x2 layout.
    """
    classes = sorted(np.unique(labels))
    num_classes = len(classes)

    # Always create a 2x2 layout (4 subplots)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    axs = axs.flatten()  # Flatten to make indexing easier

    for i, cls in enumerate(classes):
        ax = axs[i]

        cls_signals = [s for s, y in zip(signals, labels) if y == cls]
        cls_wns = [w for w, y in zip(wavenumbers, labels) if y == cls]
        cls_ids = [sid for sid, y in zip(sample_ids, labels) if y == cls]
        cls_signals = np.array(cls_signals)

        integrals = [np.trapz(s) for s in cls_signals]
        q1, q3 = np.percentile(integrals, [25, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outlier_mask = (np.array(integrals) < lower) | (np.array(integrals) > upper)

        mean_signal = np.mean(cls_signals, axis=0)
        wn = cls_wns[0]

        ax.plot(wn, mean_signal, label=f"Class {cls} Mean", linewidth=2)

        for is_outlier, sig, sid in zip(outlier_mask, cls_signals, cls_ids):
            if is_outlier:
                ax.plot(wn, sig, alpha=0.5, linestyle="--", label=f"Outlier {sid}")

        ax.set_title(f"Class {cls}")
        ax.set_xlabel("Wavenumber")
        ax.set_ylabel("Raw Intensity")
        ax.legend(fontsize=7, loc="best")

    # Hide unused subplots if fewer than 4 classes
    for j in range(len(classes), 4):
        fig.delaxes(axs[j])  # Or: axs[j].axis('off')

    plt.suptitle(f"{tech_label} - Class Means + Outliers", fontsize=14)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    outpath = outdir / f"all_classes_outliers_{tech_label.lower().replace(' ', '_')}.png"
    plt.savefig(outpath)
    plt.close()



def main(config_path):
    config = load_config(config_path)

    signals1, wns1, y1 = Experiment(1).get_signals()
    signals2, wns2, y2 = Experiment(2).get_signals()

    df1 = Experiment(1).data
    df2 = Experiment(2).data

    idx1, idx2 = get_matched_sample_indices(df1, df2)
    signals1 = [signals1[i] for i in idx1]
    wns1 = [wns1[i] for i in idx1]
    y1 = [y1[i] for i in idx1]
    signals2 = [signals2[i] for i in idx2]
    wns2 = [wns2[i] for i in idx2]
    y2 = [y2[i] for i in idx2]

    sample_ids1 = [df1.iloc[i]["SampleID"] for i in idx1]
    sample_ids2 = [df2.iloc[i]["SampleID"] for i in idx2]

    outdir = Path("reports/visualization")
    outdir.mkdir(parents=True, exist_ok=True)

    # 2x2 panels by class
    plot_tech_signals_by_label(df1, "Tech 1", outdir / "tech1_2x2_by_label.png")
    plot_tech_signals_by_label(df2, "Tech 2", outdir / "tech2_2x2_by_label.png")

    # Outlier plots per class
    plot_class_means_with_outliers(signals1, wns1, y1, sample_ids1, "Tech 1", outdir)
    plot_class_means_with_outliers(signals2, wns2, y2, sample_ids2, "Tech 2", outdir)

    print(f"\n✅ Refactored visualizations saved to {outdir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/pipeline_config.json")
    args = parser.parse_args()
    main(args.config)
