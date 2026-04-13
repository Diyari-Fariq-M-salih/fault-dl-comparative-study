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
    CWRU loader for official experiments.

    Uses only Drive-End channel: X###_DE_time
    """

    E1_LABEL_MAP: Dict[str, Tuple[str, int]] = {
        # normal
        "97": ("normal", 0),
        "98": ("normal", 0),
        "99": ("normal", 0),
        "100": ("normal", 0),

        # inner race
        "105": ("inner_race", 1),
        "106": ("inner_race", 1),
        "107": ("inner_race", 1),
        "108": ("inner_race", 1),

        # ball
        "118": ("ball", 2),
        "119": ("ball", 2),
        "120": ("ball", 2),
        "121": ("ball", 2),

        # outer race
        "130": ("outer_race", 3),
        "131": ("outer_race", 3),
        "132": ("outer_race", 3),
        "133": ("outer_race", 3),
    }

    E2_LABEL_MAP: Dict[str, Tuple[str, int]] = {
        "105": ("inner_race", 0),
        "169": ("inner_race", 0),
        "209": ("inner_race", 0),

        "118": ("ball", 1),
        "185": ("ball", 1),
        "222": ("ball", 1),

        "130": ("outer_race", 2),
        "197": ("outer_race", 2),
        "234": ("outer_race", 2),
    }

    def __init__(self, normal_dir: str | Path, fault_dir: str | Path) -> None:
        self.normal_dir = Path(normal_dir)
        self.fault_dir = Path(fault_dir)

    @staticmethod
    def _extract_file_id(file_path: Path) -> str:
        return file_path.stem

    @staticmethod
    def _de_key(file_id: str) -> str:
        return f"X{int(file_id):03d}_DE_time"

    @staticmethod
    def _rpm_key(file_id: str) -> str:
        return f"X{int(file_id):03d}RPM"

    def _resolve_path(self, file_id: str) -> Path:
        normal_path = self.normal_dir / f"{file_id}.mat"
        fault_path = self.fault_dir / f"{file_id}.mat"

        if normal_path.exists():
            return normal_path
        if fault_path.exists():
            return fault_path

        raise FileNotFoundError(f"Missing CWRU file id {file_id} in normal or fault directories")

    def load_one(self, file_id: str, label_map: Dict[str, Tuple[str, int]]) -> CWRUSample:
        file_path = self._resolve_path(file_id)
        label_name, label_id = label_map[file_id]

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

    def load_experiment(self, experiment: str) -> List[CWRUSample]:
        if experiment == "e1":
            label_map = self.E1_LABEL_MAP
        elif experiment == "e2":
            label_map = self.E2_LABEL_MAP
        else:
            raise ValueError("experiment must be 'e1' or 'e2'")

        samples: List[CWRUSample] = []
        for file_id in sorted(label_map.keys(), key=int):
            samples.append(self.load_one(file_id, label_map))
        return samples


def segment_signal(
    signal: np.ndarray,
    window_size: int = 1024,
    stride: int = 1024,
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
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + eps)


def build_cwru_dataset(
    experiment: str,
    normal_dir: str | Path = "data/raw/cwru/normal",
    fault_dir: str | Path = "data/raw/cwru/12k_de_fault",
    window_size: int = 1024,
    stride: int = 1024,
    normalize: bool = True,
):
    loader = CWRULoader(normal_dir=normal_dir, fault_dir=fault_dir)
    samples = loader.load_experiment(experiment)

    x_list = []
    y_list = []
    groups_list = []
    meta: List[dict] = []

    for sample in samples:
        windows = segment_signal(sample.signal, window_size=window_size, stride=stride)

        if len(windows) == 0:
            continue

        if normalize:
            windows = zscore_per_window(windows)

        labels = np.full((len(windows),), sample.label_id, dtype=np.int64)
        groups = np.array([sample.file_id] * len(windows))

        x_list.append(windows)
        y_list.append(labels)
        groups_list.append(groups)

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
        raise RuntimeError("No windows created for selected CWRU experiment")

    x = np.concatenate(x_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    groups = np.concatenate(groups_list, axis=0)

    return x, y, groups, meta