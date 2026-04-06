import numpy as np
import pandas as pd


class GridStrategySelector:
    def __init__(self, df1: pd.DataFrame, df2: pd.DataFrame):
        """
        Initialize the grid selector with two datasets.
        Automatically computes overlap, densities, and signal smoothness.
        """
        self.df1 = df1
        self.df2 = df2

        # Extract wavenumbers
        self.wn1 = df1["Wavenumbers"].iloc[0]
        self.wn2 = df2["Wavenumbers"].iloc[0]

        # Compute overlap
        self.overlap_min = max(self.wn1.min(), self.wn2.min())
        self.overlap_max = min(self.wn1.max(), self.wn2.max())
        self.overlap_range = (self.overlap_min, self.overlap_max)

        # Compute masks for overlap range
        self.mask1 = (self.wn1 >= self.overlap_min) & (self.wn1 <= self.overlap_max)
        self.mask2 = (self.wn2 >= self.overlap_min) & (self.wn2 <= self.overlap_max)

        # Densities
        self.density1 = self.mask1.sum()
        self.density2 = self.mask2.sum()

        # Signal smoothness
        self.smoothness1 = self._compute_signal_smoothness(df1["Signal"].values,
                                                           self.mask1)
        self.smoothness2 = self._compute_signal_smoothness(df2["Signal"].values,
                                                           self.mask2)

    def _compute_signal_smoothness(self, signals, mask):
        """Compute mean std of first derivatives for all signals in the overlap region."""
        deriv_std_list = []
        for sig in signals:
            sig = np.array(sig)[mask]
            deriv = np.gradient(sig)
            deriv_std_list.append(np.std(deriv))
        return np.mean(deriv_std_list)

    def print_overlap_summary(self):
        print(
            f"\n🔍 Wavenumber Overlap Range: {self.overlap_min:.2f}–{self.overlap_max:.2f} cm⁻¹")

    def print_density_stats(self):
        print(f"\n📏 Grid Density in Overlap:")
        print(f"  • Tech 1: {self.density1} points")
        print(f"  • Tech 2: {self.density2} points")

    def print_signal_smoothness_stats(self):
        print(f"\n📉 Signal Smoothness (Mean Derivative Std):")
        print(f"  • Tech 1: {self.smoothness1:.4f}")
        print(f"  • Tech 2: {self.smoothness2:.4f}")

    def select_grid(self, strategy="prefer_dense", n_points=None) -> np.ndarray:
        """
        Select the interpolation grid according to a specified strategy.

        Args:
            strategy (str): One of ["prefer_dense", "prefer_clean_interp", "neutral"]
            n_points (int, optional): For 'neutral' strategy, how many points in grid

        Returns:
            np.ndarray: Selected wavenumber grid
        """
        if strategy == "prefer_dense":
            grid = self.wn1[self.mask1] if self.density1 >= self.density2 else self.wn2[
                self.mask2]
            print(
                f"\n🧭 Grid Strategy: prefer_dense → Using {'Tech 1' if self.density1 >= self.density2 else 'Tech 2'} grid")
        elif strategy == "prefer_clean_interp":
            grid = self.wn2[self.mask2] if self.smoothness1 < self.smoothness2 else \
            self.wn1[self.mask1]
            print(
                f"\n🧭 Grid Strategy: prefer_clean_interp → Using {'Tech 2' if self.smoothness1 < self.smoothness2 else 'Tech 1'} grid (interpolate smoother signal)")
        elif strategy == "neutral":
            n_points = n_points or max(self.density1, self.density2)
            grid = np.linspace(self.overlap_min, self.overlap_max, num=n_points)
            print(
                f"\n🧭 Grid Strategy: neutral → Using uniform grid with {n_points} points")
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        return np.array(grid)
