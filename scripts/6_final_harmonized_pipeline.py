import numpy as np
import json
from pathlib import Path
from joblib import load as joblib_load

from src.experiment import Experiment
from src.signal_pipeline import SignalPipeline
from src.overlap import GridStrategySelector
from src.harmonization import SignalHarmonizer
from src.utils import get_matched_sample_indices, phase
from src.grid_search import run_grid_search
from src.evaluator import Evaluator
from src.data_split import stratified_split


def load_config(config_path="config/pipeline_config.json"):
    with open(config_path, "r") as f:
        return json.load(f)


def main(config_path="config/pipeline_config.json"):
    config = load_config(config_path)

    # Fix harmonization and grid strategy
    config["harmonization"] = {
        "method": ["cca"],
        "cca_components": [50]
    }

    df1 = Experiment(1).data
    df2 = Experiment(2).data
    selector = GridStrategySelector(df1, df2)

    strategy = config["grid_strategy"]["values"][1]
    print(f"\n🧭 Grid Strategy: {strategy} → Using Tech 2 grid (interpolate smoother signal)")
    grid = selector.select_grid(strategy=strategy,
                                 n_points=config.get("neutral_grid_n_points", 1000))

    # Preprocess and harmonize signals
    pipe1 = SignalPipeline(1, grid=grid, config=config)
    pipe2 = SignalPipeline(2, grid=grid, config=config)
    X1_raw, y1 = pipe1.run_preprocessing(mode="harmonized")
    X2_raw, y2 = pipe2.run_preprocessing(mode="harmonized")

    idx1, idx2 = get_matched_sample_indices(df1, df2)
    harmonizer = SignalHarmonizer(
        method="cca",
        cca_components=config["harmonization"]["cca_components"][0],
        config=config
    )
    harmonizer.fit(X1_raw[idx1], X2_raw[idx2])

    # Apply transformation
    X1_h = harmonizer.transform(X1_raw, domain="source")
    X2_h = harmonizer.transform(X2_raw, domain="target")

    X = np.vstack([X1_h, X2_h])
    y = np.concatenate([y1, y2])

    # ➗ Split once into train/val and test
    X_train_val, X_test, y_train_val, y_test = stratified_split(X, y, test_size=0.2)

    # 🔍 Grid search
    with phase("Final Grid Search on Harmonized Data (CCA 50)"):
        search_results = run_grid_search(
            X_train_val,
            y_train_val,
            config=config,
            grid_strategy=strategy,
            tag="cca50"
        )

    # 🏆 Pick best model
    best_model = None
    best_name = None
    best_score = -1.0

    for model_name, search in search_results.items():
        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model = search.best_estimator_
            best_name = model_name

    print("\n🏆 Best Model on Harmonized CCA-Transformed Data:")
    print(f"🔹 Model: {best_name}")
    print(f"🔹 Score (train/val): {best_score:.4f}")

    # 🧪 Final test evaluation
    evaluator = Evaluator(
        best_model,
        X_test,
        y_test,
        model_id=f"final_harmonized_{best_name}",
        use_shap=False,
        output_dir="reports/harmonized_classification"
    )
    report_path = evaluator.generate_report()
    print(f"\n📄 Final evaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
