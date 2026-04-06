import numpy as np
import json
from src.experiment import Experiment
from src.signal_pipeline import SignalPipeline
from src.overlap import GridStrategySelector
from src.grid_search import run_grid_search
from src.utils import phase
from src.evaluator import Evaluator
from src.data_split import stratified_split


def load_config(config_path="config/pipeline_config.json"):
    with open(config_path, "r") as f:
        return json.load(f)


def main(config_path="config/pipeline_config.json"):
    config = load_config(config_path)

    # Load raw data to analyze wavenumber overlap and properties
    df1 = Experiment(1).data
    df2 = Experiment(2).data
    selector = GridStrategySelector(df1, df2)

    selector.print_overlap_summary()
    selector.print_density_stats()
    selector.print_signal_smoothness_stats()

    all_results = {}
    test_sets = {}

    with phase("Grid Search over Grid Strategies"):
        for strategy in config["grid_strategy"]["values"]:
            print(f"\n🌐 Trying grid strategy: {strategy}")
            grid = selector.select_grid(
                strategy=strategy,
                n_points=config.get("neutral_grid_n_points", 1000)
            )

            # Harmonize both devices on this common grid using the updated SignalPipeline
            pipe1 = SignalPipeline(1, grid=grid, config=config)
            pipe2 = SignalPipeline(2, grid=grid, config=config)

            X1, y1 = pipe1.run_preprocessing(mode="overlapped")
            X2, y2 = pipe2.run_preprocessing(mode="overlapped")
            assert X1.shape[1] == X2.shape[1], "Grid mismatch!"

            # Combine harmonized datasets
            X = np.vstack([X1, X2])
            y = np.concatenate([y1, y2])

            # Split off test set BEFORE training
            X_train_val, X_test, y_train_val, y_test = stratified_split(X, y,
                                                                        test_size=0.2)

            # Run model search
            search_results = run_grid_search(
                X_train_val, y_train_val,
                grid_strategy=strategy,
                config_path=config_path,
                tag="cross_device"
            )

            all_results[strategy] = search_results
            test_sets[strategy] = (X_test, y_test)

    # 🏆 Best model across all strategies
    best_model = None
    best_name = None
    best_strategy = None
    best_score = -1.0

    for strategy, result_dict in all_results.items():
        for model_name, search in result_dict.items():
            if search.best_score_ > best_score:
                best_score = search.best_score_
                best_model = search.best_estimator_
                best_name = model_name
                best_strategy = strategy

    print("\n🏆 Best Overall Model Across Grid Strategies:")
    print(f"🔹 Model: {best_name}")
    print(f"🔹 Strategy: {best_strategy}")
    print(f"🔹 Score (train/val): {best_score:.4f}")

    # 🧪 Final Evaluation
    X_test, y_test = test_sets[best_strategy]
    evaluator = Evaluator(
        best_model,
        X_test,
        y_test,
        model_id=f"best_{best_name}_{best_strategy}",
        use_shap=False,
        subfolder=f"grid_strategy_{best_strategy}"
    )
    report_path = evaluator.generate_report()
    print(f"\n📄 Final evaluation report saved to {report_path}")


if __name__ == "__main__":
    main()
