import argparse
import json
from src.signal_pipeline import SignalPipeline
from src.grid_search import run_grid_search
from src.data_split import stratified_split
from src.evaluator import evaluate_model
from src.utils import phase
from src.reporter import save_report
from src.evaluator import Evaluator


def load_config(path="config/pipeline_config.json"):
    with open(path, "r") as f:
        return json.load(f)


def main(device: int, config_path: str):
    config = load_config(config_path)

    print(f"🚀 Running pipeline for device {device}")

    with phase("Data Preprocessing"):
        pipe = SignalPipeline(device_id=device, config=config)
        prep_config = pipe.preprocessor.__dict__
        print("🧪 Preprocessing Settings:")
        for key, val in prep_config.items():
            print(f"   - {key}: {val}")

        X, y = pipe.run_preprocessing(mode="raw")
        X, y = X.astype("float32"), y

    with phase("Train/Test Splitting"):
        X_train_val, X_test, y_train_val, y_test = stratified_split(X, y,
                                                                    test_size=0.2)

    with phase("Grid Search + CV on Train/Val"):
        search_results = run_grid_search(
            X_train_val, y_train_val,
            config_path=config_path,
            tag=f"device{device}",
            report_subfolder=f"device_{device}_classification"
        )

        best_model_name, best_search = max(
            search_results.items(), key=lambda item: item[1].best_score_
        )
        best_model = best_search.best_estimator_

        print("\n🏆 Best Overall Model:")
        print(f"🔹 Model Type: {best_model_name}")
        print(f"🔹 Best Score: {best_search.best_score_:.4f}")
        print("🔍 Best Hyperparameters:")
        for k, v in best_search.best_params_.items():
            print(f"   - {k}: {v}")

        best_params_serializable = {
            k: str(v) if not isinstance(v, (int, float, str, bool)) else v
            for k, v in best_search.best_params_.items()
        }
        save_report({
            "best_score": best_search.best_score_,
            "best_params": best_params_serializable,
            "model_type": best_model_name,
            "saved_model_path": f"models/{best_model_name}_best.skops"
        }, model_name="best_overall")

    with phase("Final Evaluation on Test Set"):
        final_metrics = evaluate_model(best_model, X_test, y_test)

    print("\n📊 Final Test Set Performance:")
    for metric, value in final_metrics.items():
        if value is not None:
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: N/A (not computable)")

    evaluator = Evaluator(best_model, X_test, y_test, model_id="best_overall",
                          use_shap=False)
    report_path = evaluator.generate_report()
    print(f"\n📄 Evaluation report saved to {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ML pipeline for one technology.")
    parser.add_argument("--device", type=int, choices=[1, 2], required=True,
                        help="Device ID (1 or 2)")
    parser.add_argument("--config", type=str, default="config/pipeline_config.json",
                        help="Path to config file")
    args = parser.parse_args()
    main(args.device, args.config)
