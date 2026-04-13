from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.io import loadmat


@dataclass
class CWRUSample:
    file_id: str
    file_path: Path
    label_name: str
    label_id: int
    rpm: float
    signal: np.ndarray


class CWRULoader:
    """
    Minimal CWRU loader for phase 1.

    Uses only the Drive-End channel: X###_DE_time
    """

    PHASE1_LABEL_MAP = {
        "97": ("normal", 0),

        "105": ("inner_race", 1),
        "169": ("inner_race", 1),
        "209": ("inner_race", 1),

        "118": ("ball", 2),
        "185": ("ball", 2),
        "222": ("ball", 2),

        "130": ("outer_race", 3),
        "197": ("outer_race", 3),
        "234": ("outer_race", 3),
    }

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)

    @staticmethod
    def _extract_file_id(file_path: Path) -> str:
        return file_path.stem

    @staticmethod
    def _de_key(file_id: str) -> str:
        return f"X{int(file_id):03d}_DE_time"

    @staticmethod
    def _rpm_key(file_id: str) -> str:
        return f"X{int(file_id):03d}RPM"

    def load_one(self, file_path: str | Path) -> CWRUSample:
        file_path = Path(file_path)
        file_id = self._extract_file_id(file_path)

        if file_id not in self.PHASE1_LABEL_MAP:
            raise ValueError(f"Unsupported phase-1 CWRU file id: {file_id}")

        label_name, label_id = self.PHASE1_LABEL_MAP[file_id]

        mat = loadmat(file_path)

        de_key = self._de_key(file_id)
        rpm_key = self._rpm_key(file_id)

        if de_key not in mat:
            raise KeyError(f"Missing DE signal key '{de_key}' in {file_path}")

        signal = np.asarray(mat[de_key]).squeeze().astype(np.float32)

        if signal.ndim != 1:
            raise ValueError(f"Expected 1D signal for {file_path}, got shape {signal.shape}")

        rpm = float(np.asarray(mat[rpm_key]).squeeze()) if rpm_key in mat else np.nan

        return CWRUSample(
            file_id=file_id,
            file_path=file_path,
            label_name=label_name,
            label_id=label_id,
            rpm=rpm,
            signal=signal,
        )

    def load_phase1(self) -> List[CWRUSample]:
        samples: List[CWRUSample] = []

        for file_id in sorted(self.PHASE1_LABEL_MAP.keys(), key=int):
            file_path = self.root_dir / f"{file_id}.mat"
            if not file_path.exists():
                raise FileNotFoundError(f"Missing expected file: {file_path}")
            samples.append(self.load_one(file_path))

        return samples


def segment_signal(
    signal: np.ndarray,
    window_size: int = 1024,
    stride: int = 512,
) -> np.ndarray:
    if signal.ndim != 1:
        raise ValueError("signal must be 1D")
    if len(signal) < window_size:
        return np.empty((0, window_size), dtype=np.float32)

    windows = []
    for start in range(0, len(signal) - window_size + 1, stride):
        end = start + window_size
        windows.append(signal[start:end])

    return np.asarray(windows, dtype=np.float32)


def zscore_per_window(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    x shape: (n_windows, window_size)
    """
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + eps)


from typing import Dict, List, Tuple

def build_phase1_dataset(
    root_dir: str | Path,
    window_size: int = 1024,
    stride: int = 512,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    loader = CWRULoader(root_dir)
    samples = loader.load_phase1()

    x_list = []
    y_list = []
    group_list = []
    meta: List[dict] = []

    for sample in samples:
        windows = segment_signal(
            signal=sample.signal,
            window_size=window_size,
            stride=stride,
        )

        if len(windows) == 0:
            continue

        if normalize:
            windows = zscore_per_window(windows)

        labels = np.full((len(windows),), sample.label_id, dtype=np.int64)
        groups = np.array([sample.file_id] * len(windows))

        x_list.append(windows)
        y_list.append(labels)
        group_list.append(groups)

        meta.append(
            {
                "file_id": sample.file_id,
                "label_name": sample.label_name,
                "label_id": sample.label_id,
                "rpm": sample.rpm,
                "num_windows": int(len(windows)),
            }
        )

    if not x_list:
        raise RuntimeError("No windows were created from the selected CWRU files.")

    x = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    groups = np.concatenate(group_list, axis=0)

    return x, y, groups, meta