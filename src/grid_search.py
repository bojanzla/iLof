import json
import time
from pathlib import Path
from typing import Optional
from joblib import dump as joblib_dump
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, LeaveOneOut, KFold
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from src.features import LDATransformer
from src.reporter import save_report

MODEL_MAP = {
    "rf": lambda: RandomForestClassifier(),
    "gb": lambda: HistGradientBoostingClassifier(),
    "svm": lambda: SVC(probability=True),
    "logistic": lambda: LogisticRegression()
}

FE_MAP = {
    "pca": PCA,
    "lda": LDATransformer
}


def load_config(path: str = "config/pipeline_config.json") -> dict:
    with open(path, "r") as f:
        return json.load(f)


def build_pipeline(model_name: str, fe_method: str = "none") -> Pipeline:
    model = MODEL_MAP[model_name]()
    fe = FE_MAP.get(fe_method, "passthrough")
    return Pipeline([
        ("feature_engineering", fe),
        ("classifier", model)
    ])


def run_grid_search(X, y,
                    config: Optional[dict] = None,
                    config_path: Optional[str] = None,
                    grid_strategy: Optional[str] = None,
                    tag: Optional[str] = None,
                    report_subfolder: Optional[str] = None) -> dict:
    """
    Run grid search for multiple models and feature engineering methods.
    Requires either `config` or `config_path`.
    """
    if config is None and config_path is None:
        raise ValueError("You must provide either `config` or `config_path`")

    if config is None:
        config = load_config(config_path)

    all_results = {}

    for model_name, model_param_grid in config["model"]["param_grid"].items():
        print(f"\n🔷 Running Grid Search for: {model_name.upper()}")
        pipeline = build_pipeline(model_name)
        param_grid = {}

        fe_methods = config["feature_engineering"]["method"]
        include_passthrough = config["feature_engineering"].get("include_passthrough", False)
        fe_objects = []

        if "pca" in fe_methods:
            fe_objects.extend([
                PCA(n_components=n) for n in config["feature_engineering"]["pca_components"]
            ])
        if "lda" in fe_methods:
            fe_objects.extend([
                LDATransformer(n_components=n) for n in config["feature_engineering"]["lda_components"]
            ])
        if "select_k_best" in fe_methods:
            fe_objects.extend([
                SelectKBest(score_func=f_classif, k=k) for k in
                config["feature_engineering"]["select_k_best_k"]
            ])
        if "none" in fe_methods and include_passthrough:
            fe_objects.append("passthrough")

        param_grid["feature_engineering"] = fe_objects
        param_grid.update({f"classifier__{k}": v for k, v in model_param_grid.items()})

        cv_type = config["cv"]["type"]
        cv = LeaveOneOut() if cv_type == "LeaveOneOut" else KFold(n_splits=5)
        search = GridSearchCV(pipeline, param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
        search.fit(X, y)

        best_params_serializable = {
            k: str(v) if not isinstance(v, (int, float, str, bool)) else v
            for k, v in search.best_params_.items()
        }

        model_path = None
        if config["logging"]["save_model"]:
            model_dir = Path("models")
            model_dir.mkdir(parents=True, exist_ok=True)
            filename_parts = [model_name]
            if grid_strategy:
                filename_parts.append(grid_strategy)
            if tag:
                filename_parts.append(tag)
            filename = "_".join(filename_parts) + "_best.joblib"
            model_path = model_dir / filename
            joblib_dump(search.best_estimator_, model_path)

        fe_step = search.best_estimator_.named_steps.get("feature_engineering", None)
        pca_components = getattr(fe_step, "n_components_", None)

        report_name = model_name
        if grid_strategy:
            report_name += f"_{grid_strategy}"
        if tag:
            report_name += f"_{tag}"

        save_report({
            "best_score": search.best_score_,
            "best_params": best_params_serializable,
            "model_type": model_name,
            "grid_strategy": grid_strategy,
            "saved_model_path": str(model_path),
            "num_models_tried": len(search.cv_results_["params"]),
            "pca_components_used": pca_components
        }, model_name=report_name, subfolder=report_subfolder)

        all_results[model_name] = search

    return all_results
