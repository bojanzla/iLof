import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
from umap import UMAP

from src.experiment import Experiment
from src.signal_pipeline import SignalPipeline
from src.overlap import GridStrategySelector
from src.harmonization import SignalHarmonizer
from src.utils import get_matched_sample_indices


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def plot_embedding(X1, X2, labels1, labels2, title, outpath, method="umap"):
    X = np.vstack([X1, X2])
    domain_labels = np.array(["Tech1"] * len(X1) + ["Tech2"] * len(X2))
    labels = np.concatenate([labels1, labels2])

    if method == "tsne":
        reducer = TSNE(n_components=2, random_state=42)
    else:
        reducer = UMAP(n_components=2, random_state=42)

    X_embedded = reducer.fit_transform(X)

    df_plot = pd.DataFrame({
        f"{method.upper()}1": X_embedded[:, 0],
        f"{method.upper()}2": X_embedded[:, 1],
        "Device": domain_labels,
        "Label": labels
    })

    plt.figure(figsize=(6, 5))
    sns.scatterplot(
        data=df_plot,
        x=f"{method.upper()}1",
        y=f"{method.upper()}2",
        hue="Device",
        style="Label",
        s=80
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()


def main(config_path):
    config = load_config(config_path)

    df1 = Experiment(1).data
    df2 = Experiment(2).data
    selector = GridStrategySelector(df1, df2)

    grid_strategy = config["grid_strategy"]["values"][1]
    grid = selector.select_grid(
        strategy=grid_strategy,
        n_points=config["neutral_grid_n_points"]
    )

    # Run preprocessing
    pipe1 = SignalPipeline(1, grid=grid, config=config)
    pipe2 = SignalPipeline(2, grid=grid, config=config)
    X1_raw, y1 = pipe1.run_preprocessing(mode="harmonized")
    X2_raw, y2 = pipe2.run_preprocessing(mode="harmonized")

    # Fit CCA on matched pairs
    idx1, idx2 = get_matched_sample_indices(df1, df2)
    harmonizer = SignalHarmonizer(
        method="cca",
        cca_components=config["harmonization"]["cca_components"][2],
        config=config
    )
    harmonizer.fit(X1_raw[idx1], X2_raw[idx2])

    # Harmonized outputs
    X1_h = harmonizer.transform(X1_raw, domain="source")
    X2_h = harmonizer.transform(X2_raw, domain="target")

    # Output folder
    outdir = Path("reports/harmonization")
    outdir.mkdir(parents=True, exist_ok=True)

    # UMAP + t-SNE BEFORE CCA
    plot_embedding(X1_raw, X2_raw, y1, y2,
                   title="UMAP Before CCA",
                   outpath=outdir / "umap_before_cca.png",
                   method="umap")

    plot_embedding(X1_raw, X2_raw, y1, y2,
                   title="t-SNE Before CCA",
                   outpath=outdir / "tsne_before_cca.png",
                   method="tsne")

    # UMAP + t-SNE AFTER CCA
    plot_embedding(X1_h, X2_h, y1, y2,
                   title="UMAP After CCA",
                   outpath=outdir / "umap_after_cca.png",
                   method="umap")

    plot_embedding(X1_h, X2_h, y1, y2,
                   title="t-SNE After CCA",
                   outpath=outdir / "tsne_after_cca.png",
                   method="tsne")

    print("\n✅ UMAP and t-SNE visualizations saved to:", outdir.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/pipeline_config.json")
    args = parser.parse_args()
    main(args.config)
