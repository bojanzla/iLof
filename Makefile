# Default config path
CONFIG ?= config/pipeline_config.json

# --------------------
# Main Targets
# --------------------

# Full harmonized classification pipeline (uses CCA, trains classifier, evaluates)
final:
	python scripts/run_final_harmonized_pipeline.py --config $(CONFIG)

# Cross-device cross_device_classification experiment with all harmonization methods
cross-device:
	python scripts/evaluate_cross_device_generalization.py --config $(CONFIG)

# CCA-based harmonization report: UMAP + Top Wavenumbers
harmonize:
	python scripts/run_harmonization_report.py --config $(CONFIG)

# Visual comparison: UMAP and t-SNE before and after CCA
compare:
	python scripts/run_harmonization_visual_comparison.py --config $(CONFIG)

# Raw data visualizations (pre-alignment)
visualize_raw:
	python scripts/run_visualize_raw_data.py --config $(CONFIG)

# Clean up reports and temporary files
clean:
	rm -rf reports/harmonization/*.png reports/harmonization/*.csv reports/generalization/*.json reports/visualization/*.png

# Run all core experiments
all: clean visualize harmonize final cross-device
