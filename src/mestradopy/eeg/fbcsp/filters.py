"""Filter bank implementation for FBCSP."""
from __future__ import annotations

import numpy as np
from scipy import signal
from typing import List, Tuple


class FilterBank:
    """
    Filter bank for FBCSP.
    
    Default bands: 4-8, 8-12, 12-16, 16-20, 20-24, 24-28, 28-32, 32-36, 36-40 Hz
    """
    
    def __init__(
        self,
        bands: List[Tuple[float, float]] = None,
        fs: float = 250.0,
        order: int = 4,
        filter_type: str = "bandpass"
    ):
        """
        Initialize filter bank.
        
        Parameters
        ----------
        bands : list of tuples
            Frequency bands as (low, high) in Hz.
        fs : float
            Sampling frequency in Hz.
        order : int
            Filter order.
        filter_type : str
            Filter type ('bandpass', 'butterworth', etc.)
        """
        if bands is None:
            # Default 9 bands covering 4-40 Hz
            bands = [
                (4, 8), (8, 12), (12, 16), (16, 20),
                (20, 24), (24, 28), (28, 32), (32, 36), (36, 40)
            ]
        self.bands = bands
        self.fs = fs
        self.order = order
        self.filter_type = filter_type
        self._filters = []
        self._design_filters()
    
    def _design_filters(self):
        """Design bandpass filters for each band."""
        nyq = self.fs / 2.0
        for low, high in self.bands:
            # Normalize frequencies
            low_norm = low / nyq
            high_norm = high / nyq
            # Design Butterworth bandpass filter
            b, a = signal.butter(self.order, [low_norm, high_norm], btype='bandpass')
            self._filters.append((b, a))
    
    def apply(self, X: np.ndarray) -> List[np.ndarray]:
        """
        Apply filter bank to EEG data.
        
        Parameters
        ----------
        X : np.ndarray
            Shape (n_trials, n_channels, n_samples) or (n_channels, n_samples)
        
        Returns
        -------
        List[np.ndarray]
            List of filtered signals, one per band.
            Each has same shape as input.
        """
        original_shape = X.shape
        if X.ndim == 2:
            X = X[np.newaxis, ...]  # Add trial dimension
        
        n_trials, n_channels, n_samples = X.shape
        filtered_bands = []
        
        for b, a in self._filters:
            # Apply filter along the time axis (last axis)
            filtered = signal.filtfilt(b, a, X, axis=-1)
            filtered_bands.append(filtered)
        
        # Remove trial dimension if it was added
        if original_shape == (n_channels, n_samples):
            filtered_bands = [fb[0] for fb in filtered_bands]
        
        return filtered_bands
    
    def __len__(self) -> int:
        return len(self.bands)
    
    def __repr__(self) -> str:
        return f"FilterBank(bands={self.bands}, fs={self.fs}, order={self.order})"