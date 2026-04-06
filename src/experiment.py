import pandas as pd
import pickle
from pathlib import Path


class Experiment:
    """Handles loading and accessing spectral data from a specific measurement device.

    This class abstracts raw data loading from disk and exposes convenient accessors
    for signals, wavenumbers, labels, and sample IDs.

    Attributes:
        device_id (int): ID of the measuring device (e.g., 1 or 2).
        data_path (Path): Path to the device-specific .pkl file.
        _data (pd.DataFrame): Loaded data.
    """

    def __init__(self, device_id: int):
        """Initializes the Experiment instance for a given device.

        Args:
            device_id (int): The device number (1 or 2).
        """
        self.device_id = device_id
        self.data_path = Path(f"data/raw/df_tech{device_id}.pkl")
        self._data = self._load_data()

    def _load_data(self) -> pd.DataFrame:
        """Loads data from the specified .pkl file.

        Returns:
            pd.DataFrame: The loaded spectral dataset.
        """
        with open(self.data_path, "rb") as f:
            return pickle.load(f)

    @property
    def data(self) -> pd.DataFrame:
        """Returns the raw loaded DataFrame.

        Returns:
            pd.DataFrame: Raw data containing 'Signal', 'Wavenumbers', 'Label', etc.
        """
        return self._data

    def get_signals(self):
        """Returns signal, wavenumber, and label arrays from the dataset.

        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]:
                - Signal intensities
                - Wavenumber axes
                - Corresponding class labels
        """
        return (
            self._data['Signal'].values,
            self._data['Wavenumbers'].values,
            self._data['Label'].values,
        )

    def get_sample_ids(self):
        """Returns sample IDs based on device schema.

        Returns:
            np.ndarray: Array of sample identifiers.
        """
        if 'SampleID' in self._data.columns:
            return self._data['SampleID'].values
        elif 'SampleID_y' in self._data.columns:
            return self._data['SampleID_y'].values
        else:
            raise KeyError("Sample ID column not found in dataset.")
