import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.ndimage import gaussian_filter1d
from numpy import gradient


class Preprocessor:
    """Preprocessor for spectroscopy signals with interpolation, smoothing,
    and normalization."""

    def __init__(self, grid: np.ndarray, smoothing: bool = True,
                 normalize: bool = True, window_length: int = 11, polyorder: int = 2,
                 use_derivative: bool = False, derivative_order: int = 1,
                 derivative_sigma: float = 0.0):
        """
        Initialize the Preprocessor.

        Args:
            grid (np.ndarray): Common grid for interpolation.
            smoothing (bool): Apply Savitzky-Golay smoothing.
            normalize (bool): Apply SNV normalization.
            window_length (int): Window length for smoothing filter.
            polyorder (int): Polynomial order for smoothing filter.
        """
        self.grid = np.array(grid) if grid is not None else None
        self.smoothing = smoothing
        self.normalize = normalize
        self.use_derivative = use_derivative
        self.derivative_order = derivative_order
        self.derivative_sigma = derivative_sigma
        self.window_length = window_length
        self.polyorder = polyorder

    def preprocess(self, signal: np.ndarray, wavenumbers: np.ndarray) -> np.ndarray:
        """Apply full preprocessing pipeline to a single signal."""
        if self.grid is not None:
            signal = self._interpolate(signal, wavenumbers)
        if self.smoothing:
            signal = self._smooth(signal)
        if self.use_derivative:
            signal = self._derivative(signal[None, :], order=self.derivative_order,
                                      sigma=self.derivative_sigma)[0]
        if self.normalize:
            signal = self._normalize(signal)
        return signal

    def _derivative(self, X, order=1, sigma=0.0):
        from scipy.ndimage import gaussian_filter1d
        if sigma > 0:
            X = gaussian_filter1d(X, sigma=sigma, axis=1)
        return np.gradient(X, axis=1) if order == 1 else np.gradient(
            np.gradient(X, axis=1), axis=1)

    def _interpolate(self, signal: np.ndarray,
                     wavenumbers: np.ndarray) -> np.ndarray:
        """Linearly interpolate the signal to the common grid."""
        interp_func = interp1d(wavenumbers, signal, kind='linear',
                               bounds_error=False, fill_value='extrapolate')
        return interp_func(self.grid)

    def _smooth(self, signal: np.ndarray) -> np.ndarray:
        """Apply Savitzky-Golay smoothing."""
        return savgol_filter(signal, window_length=self.window_length,
                             polyorder=self.polyorder)

    def _normalize(self, signal: np.ndarray) -> np.ndarray:
        """Apply Standard Normal Variate (SNV) normalization."""
        return (signal - np.mean(signal)) / np.std(signal)

class PreprocessingTransformer(BaseEstimator, TransformerMixin):
    """Sklearn-compatible transformer for smoothing and normalization."""

    def __init__(self, smoothing=True, window_length=11, polyorder=2,
                 normalize=True, use_derivative=False, derivative_order=1,
                 derivative_sigma=0.0):
        self.smoothing = smoothing
        self.window_length = window_length
        self.polyorder = polyorder
        self.normalize = normalize
        self.use_derivative = use_derivative
        self.derivative_order = derivative_order
        self.derivative_sigma = derivative_sigma

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_transformed = []
        for signal in X:
            if self.smoothing:
                signal = savgol_filter(signal, window_length=self.window_length,
                                       polyorder=self.polyorder)
            if self.use_derivative:
                if self.derivative_sigma > 0:
                    signal = gaussian_filter1d(signal, sigma=self.derivative_sigma)
                signal = gradient(signal) if self.derivative_order == 1 else gradient(
                    gradient(signal))
            if self.normalize:
                signal = (signal - np.mean(signal)) / np.std(signal)
            X_transformed.append(signal)
        return np.array(X_transformed)
