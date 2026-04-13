from __future__ import annotations

import numpy as np


def sliding_window(signal: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """Return overlapping windows from a 1D signal."""
    if signal.ndim != 1:
        raise ValueError("signal must be 1D")
    if len(signal) < window_size:
        return np.empty((0, window_size), dtype=signal.dtype)
    windows = []
    for start in range(0, len(signal) - window_size + 1, stride):
        windows.append(signal[start:start + window_size])
    return np.stack(windows) if windows else np.empty((0, window_size), dtype=signal.dtype)
