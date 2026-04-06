from typing import Optional
import numpy as np
import hashlib
from src.experiment import Experiment
from src.preprocessing import Preprocessor
from time import time
from pathlib import Path
import joblib


class SignalPipeline:
    """Pipeline for managing signal preprocessing from a specific spectroscopic device.

    This class combines data loading and preprocessing using Experiment and Preprocessor
    components. It can be used for both device-specific analysis (Task 2) and unified
    cross-device processing (Task 3).

    Attributes:
        device_id (int): Identifier for the measurement device (1 or 2).
        experiment (Experiment): Data loader for the specified device.
        preprocessor (Preprocessor): Signal processing module.
    """

    def __init__(self, device_id: int, config: dict, grid: Optional[np.ndarray] = None):
        """Initializes the signal pipeline for a given device.

        Args:
            device_id (int): The device number (1 or 2).
            grid (Optional[np.ndarray], optional): Common wavenumber grid. If None,
                uses native wavenumber axes. Defaults to None.
        """
        self.device_id = device_id
        self.experiment = Experiment(device_id=device_id)
        self.preprocessor = Preprocessor(
            grid=grid,
            smoothing=config["preprocessing"]["smoothing"],
            normalize=config["preprocessing"]["normalize"],
            window_length=config["preprocessing"]["window_length"][0],
            polyorder=config["preprocessing"]["polyorder"][0],
            use_derivative=config["preprocessing"].get("use_derivative", False),
            derivative_order=config["preprocessing"].get("derivative_order", 1),
            derivative_sigma=config["preprocessing"].get("derivative_sigma", 0.0),
        )

    def _get_cache_path(self, mode: str) -> Path:
        """Generates a cache path that includes device ID, mode, and grid hash."""

        def _hash_grid(grid):
            return hashlib.md5(grid.tobytes()).hexdigest()[:8] if grid is not None else "native"

        grid_hash = _hash_grid(self.preprocessor.grid)
        return Path(f"data/processed/device_{self.device_id}_{mode}_{grid_hash}.pkl")

    def run_preprocessing(self, mode: str = "default"):
        """Runs preprocessing, using cache if available. Caches results uniquely by mode and grid."""
        cache_path = self._get_cache_path(mode)

        if cache_path.exists():
            print(f"📦 Loading cached preprocessed data from {cache_path}")
            X, y = joblib.load(cache_path)
        else:
            print(f"🔄 No cache found for mode={mode}. Running full preprocessing...")
            signals, wavenumbers, labels = self.experiment.get_signals()

            interp_time, smooth_time, deriv_time, norm_time = 0.0, 0.0, 0.0, 0.0
            X = []
            for sig, wn in zip(signals, wavenumbers):
                start = time()
                if self.preprocessor.grid is not None:
                    sig = self.preprocessor._interpolate(sig, wn)
                interp_time += time() - start

                start = time()
                if self.preprocessor.smoothing:
                    sig = self.preprocessor._smooth(sig)
                smooth_time += time() - start

                start = time()
                if self.preprocessor.use_derivative:
                    sig = self.preprocessor._derivative(
                        sig[None, :],
                        order=self.preprocessor.derivative_order,
                        sigma=self.preprocessor.derivative_sigma,
                    )[0]
                deriv_time += time() - start

                start = time()
                if self.preprocessor.normalize:
                    sig = self.preprocessor._normalize(sig)
                norm_time += time() - start

                X.append(sig)

            X = np.array(X)
            y = np.array([1 if label == "Pathological" else 0 for label in labels])
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump((X, y), cache_path)
            print(f"✅ Preprocessed data saved to {cache_path}")
            print(f"🕓 Time breakdown:")
            print(f"   - Interpolation: {interp_time:.2f}s")
            print(f"   - Smoothing:     {smooth_time:.2f}s")
            print(f"   - Derivative:    {deriv_time:.2f}s")
            print(f"   - Normalization: {norm_time:.2f}s")

        return X, y
