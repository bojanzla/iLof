from pathlib import Path
from datetime import datetime
import json


def save_report(metrics: dict, model_name: str, output_dir: str = "reports/",
                subfolder: str = ""):
    """Saves a JSON report with training results.

    Args:
        metrics: Report contents (e.g. best_score, best_params).
        model_name: Name of model.
        output_dir: Base reports directory.
        subfolder: Subdirectory within output_dir for organization.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    full_output_dir = Path(output_dir) / subfolder if subfolder else Path(output_dir)
    full_output_dir.mkdir(parents=True, exist_ok=True)
    filename = full_output_dir / f"{model_name}_report_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(metrics, f, indent=4)
