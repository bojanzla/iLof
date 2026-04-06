import json
import argparse
from pathlib import Path
from itertools import product
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from src.experiment import Experiment
from src.signal_pipeline import SignalPipeline
from src.overlap import GridStrategySelector
from src.harmonization import SignalHarmonizer
from src.utils import phase, get_matched_sample_indices


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def run_cross_device_test(config, method, grid):
    print(f"\n🔁 Harmonization: {method.upper()}")

    # Load metadata and matched indices
    df1 = Experiment(1).data
    df2 = Experiment(2).data
    idx1_all, idx2_all = get_matched_sample_indices(df1, df2)

    # Split matched indices into train/test sets (for harmonization vs eval)
    idx1_train, idx1_test, idx2_train, idx2_test = train_test_split(
        idx1_all, idx2_all, test_size=0.2, random_state=42
    )

    # Load preprocessed signal data
    X1, y1 = SignalPipeline(1, grid=grid, config=config).run_preprocessing(mode="harmonized")
    X2, y2 = SignalPipeline(2, grid=grid, config=config).run_preprocessing(mode="harmonized")

    harmonizer = SignalHarmonizer(
        method=method,
        cca_components=config["harmonization"].get("cca_components", [10])[0],
        config=config
    )

    # Fit harmonizer on the *training* matched pairs
    if method != "none":
        X1_matched_train = X1[idx1_train]
        X2_matched_train = X2[idx2_train]
        harmonizer.fit(X1_matched_train, X2_matched_train)

    # Transform *all* samples
    X1_mapped = harmonizer.transform(X1, domain="source")
    X2_mapped = harmonizer.transform(X2, domain="target")

    # Evaluate on held-out matched pairs only
    X1_test = X1_mapped[idx1_test]
    X2_test = X2_mapped[idx2_test]
    y1_test = y1[idx1_test]
    y2_test = y2[idx2_test]

    results = {}
    for src_name, X_train, y_train, X_eval, y_eval in [
        ("Tech1", X1_mapped[idx1_train], y1[idx1_train], X2_test, y2_test),
        ("Tech2", X2_mapped[idx2_train], y2[idx2_train], X1_test, y1_test),
    ]:
        clf = LogisticRegression(C=0.01, solver="lbfgs", max_iter=1000)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_eval)
        acc = accuracy_score(y_eval, y_pred)
        report = classification_report(y_eval, y_pred, digits=4)

        print(f"\n📊 Train on {src_name} → Test on held-out pairs (method: {method})")
        print(report)

        results[f"{src_name}_to_other"] = {
            "accuracy": acc,
            "report": report
        }

    return results


def main(config_path):
    config = load_config(config_path)

    df1 = Experiment(1).data
    df2 = Experiment(2).data
    selector = GridStrategySelector(df1, df2)
    grid_strategy = config["grid_strategy"]["values"][1]
    grid = selector.select_grid(strategy=grid_strategy,
                                n_points=config["neutral_grid_n_points"])

    methods = config["harmonization"]["method"]
    all_results = {}

    for method in methods:
        if method == "cca":
            for n_components in config["harmonization"].get("cca_components", [10]):
                config["harmonization"]["cca_components"] = [n_components]
                with phase(f"CCA ({n_components} components)"):
                    results = run_cross_device_test(config, method, grid)
                    all_results[f"cca_{n_components}"] = results

        elif method == "deep_autoencoder":
            ae_config = config["harmonization"].get("deep_autoencoder", {})
            param_grid = {
                "latent_dim": ae_config.get("latent_dim", [32]),
                "epochs": ae_config.get("epochs", [100]),
                "lr": ae_config.get("lr", [1e-3]),
                "batch_size": ae_config.get("batch_size", [16]),
            }

            keys, values = zip(*param_grid.items())
            for combo in product(*values):
                ae_params = dict(zip(keys, combo))
                config["harmonization"]["deep_autoencoder"] = ae_params
                name = "_".join(f"{k}{v}" for k, v in ae_params.items())
                with phase(f"Autoencoder ({name})"):
                    results = run_cross_device_test(config, method, grid)
                    all_results[f"deep_autoencoder_{name}"] = results

        else:
            with phase(f"{method}"):
                results = run_cross_device_test(config, method, grid)
                all_results[method] = results

    Path("reports/cross_device_classification").mkdir(parents=True, exist_ok=True)
    with open("reports/cross_device_classification/cross_device_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\n✅ Saved results to reports/cross_device_classification/cross_device_results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate cross-device cross_device_classification with optional harmonization.")
    parser.add_argument("--config", type=str, default="config/pipeline_config.json",
                        help="Path to pipeline configuration JSON")
    args = parser.parse_args()
    main(args.config)
