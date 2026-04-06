from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, precision_score, \
    recall_score, f1_score, accuracy_score, roc_auc_score
from sklearn.inspection import permutation_importance


class Evaluator:
    def __init__(self, model, X_test, y_test, output_dir="reports/",
                 model_id="best_overall_harmonized", use_shap=False, subfolder: str = ""):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.model_id = model_id
        self.use_shap = use_shap
        self.y_pred = model.predict(X_test)
        self.y_proba = model.predict_proba(X_test)[:, 1]

        # Add support for saving into subfolders
        self.output_dir = Path(output_dir) / subfolder if subfolder else Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_path = self.output_dir / f"{model_id}_evaluation.txt"


    def evaluate_basic_metrics(self):
        cm = confusion_matrix(self.y_test, self.y_pred)
        cr = classification_report(self.y_test, self.y_pred, digits=4, zero_division=0)
        auc = roc_auc_score(self.y_test, self.y_proba)
        return cm, cr, auc

    def optimize_threshold(self, thresholds=np.arange(0.3, 0.91, 0.05)):
        results = []
        print("Probabilities:\n", self.y_proba)

        for t in thresholds:
            y_cut = (self.y_proba >= t).astype(int)
            precision = precision_score(self.y_test, y_cut, zero_division=0)
            recall = recall_score(self.y_test, y_cut, zero_division=0)
            f1 = f1_score(self.y_test, y_cut, zero_division=0)
            accuracy = accuracy_score(self.y_test, y_cut)
            results.append((t, precision, recall, f1, accuracy))
        df = pd.DataFrame(results,
                          columns=["Threshold", "Precision", "Recall", "F1 Score",
                                   "Accuracy"])
        return df

    def analyze_feature_importance(self):
        fe = self.model.named_steps.get("feature_engineering", None)
        classifier = self.model.named_steps["classifier"]

        # 🧠 1. LDA is supervised and interpretable directly
        if hasattr(fe, "lda") and hasattr(fe.lda, "scalings_"):
            importance = np.abs(fe.lda.scalings_[:, 0])
            top_idx = np.argsort(importance)[::-1][:5]

            if isinstance(self.X_test, pd.DataFrame):
                top_features = self.X_test.columns[top_idx].tolist()
            else:
                top_features = top_idx.tolist()

            return {"type": "lda", "features": top_features}

        # 🧪 2. Apply SHAP or permutation importance to transformed features
        try:
            X_transformed = fe.transform(self.X_test) if fe not in [None,
                                                                    "passthrough"] else self.X_test
        except Exception:
            X_transformed = self.X_test  # Fallback if transform fails

        # 2a. SHAP if requested
        if self.use_shap:
            try:
                import shap
                explainer = shap.Explainer(classifier, X_transformed)
                shap_values = explainer(X_transformed)
                top_features = np.argsort(np.abs(shap_values.values).mean(0))[::-1][:5]
                return {"type": "shap", "features": top_features.tolist()}
            except Exception:
                return {"type": "shap_failed", "features": []}

        # 2b. Fallback: Permutation importance
        result = permutation_importance(classifier, X_transformed, self.y_test,
                                        n_repeats=10, random_state=42)
        top_idx = np.argsort(result.importances_mean)[::-1][:5]
        return {"type": "permutation", "features": top_idx.tolist()}

    def summarize_pipeline(self):
        clf = self.model.named_steps["classifier"]
        fe = self.model.named_steps.get("feature_engineering", "passthrough")
        prep = self.model.named_steps.get("preprocess")

        # Title customization based on model_id
        if "device_1" in self.model_id:
            title = "Device 1 Classification Report"
        elif "device_2" in self.model_id:
            title = "Device 2 Classification Report"
        elif "best_" in self.model_id:
            title = "Cross-Device Classification Report"
        else:
            title = "Model Evaluation Report"

        summary = f"{title}\n" + "=" * 60 + "\n"
        summary += f"Model ID: {self.model_id}\n"
        summary += f"Classifier: {clf}\n"
        summary += f"Feature Engineering: {fe}\n"
        if prep:
            summary += (
                f"Preprocessing: Savitzky-Golay(window_length={prep.window_length}, "
                f"polyorder={prep.polyorder}), SNV Normalization: {prep.normalize}\n")
        summary += "=" * 60 + "\n"
        return summary

    def generate_report(self):
        cm, cr, auc = self.evaluate_basic_metrics()
        df_thresholds = self.optimize_threshold()
        importance_info = self.analyze_feature_importance()

        with open(self.report_path, "w") as f:
            f.write(self.summarize_pipeline() + "\n")

            f.write("Confusion Matrix:\n")
            f.write(str(cm) + "\n\n")
            f.write("Classification Report:\n")
            f.write(cr + "\n")
            f.write(f"AUC (ROC): {auc:.4f}\n\n")
            f.write("Threshold Tuning:\n")
            f.write(df_thresholds.to_string(index=False) + "\n\n")
            f.write("Top Features:\n")
            if importance_info["type"] == "pca":
                for i, comp in enumerate(importance_info["components"]):
                    f.write(f"  PCA Component {i + 1}: Top Features: {comp}\n")
            elif importance_info["type"] == "shap":
                f.write(f" (via SHAP) Top Features: {importance_info['features']}\n")
            elif importance_info["type"] == "permutation":
                f.write(
                    f" (via Permutation Importance) Top Features: {importance_info['features']}\n")
            elif importance_info["type"] == "shap_failed":
                f.write(
                    " SHAP analysis failed. Consider running on a GPU environment.\n")
            elif importance_info["type"] == "lda":
                f.write(
                    f" (via LDA Coefficients) Top Features: {importance_info['features']}\n")
            else:
                f.write(" Feature importance not available for this model.\n")

        return self.report_path

def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluates model on test set with multiple metrics, handling edge cases."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    results = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }

    try:
        results["roc_auc"] = roc_auc_score(y_test, y_prob) if y_prob is not None else None
    except ValueError:
        results["roc_auc"] = None  # Happens if only one class in y_test

    return results
