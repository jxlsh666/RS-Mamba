"""Dataset loading and chronological preprocessing for the eight benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


LONG_FORM_DATASETS = {"GECCO", "CalIt2", "SWAN", "PUMP", "CICIDS", "DLR"}


def _read_long_form(path: Path):
    names, columns, dates = [], [], []
    current_name, current_values, first_name = None, [], None
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"date", "data", "cols"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain date, data, and cols columns")
        for row in reader:
            name = str(row["cols"]).strip()
            if current_name is None:
                current_name = first_name = name
            elif name != current_name:
                names.append(current_name)
                columns.append(np.asarray(current_values, dtype=np.float32))
                current_name, current_values = name, []
                if current_name in names:
                    raise ValueError(f"{path} must store each channel in one contiguous group")
            if current_name == first_name:
                dates.append(row["date"])
            try:
                current_values.append(float(row["data"]))
            except (TypeError, ValueError):
                current_values.append(np.nan)
    if current_name is None:
        raise ValueError(f"{path} is empty")
    names.append(current_name)
    columns.append(np.asarray(current_values, dtype=np.float32))
    if len({len(values) for values in columns}) != 1:
        raise ValueError(f"{path} contains channels of unequal length")

    labels, features = None, []
    for name, values in zip(names, columns):
        if name == "label":
            labels = values
        else:
            features.append(values)
    data = np.stack(features, axis=-1).astype(np.float32)
    if labels is None:
        raise ValueError(f"{path} must include a channel named label for evaluation")
    return dates, data, labels.reshape(-1, 1).astype(np.float32)


def _load_long_form(root: Path, dataset: str):
    path = root / f"{dataset}.csv"
    _, data, labels = _read_long_form(path)
    meta_path = root / "DETECT_META.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} is required to reproduce the fixed reference/test split"
        )
    meta = pd.read_csv(meta_path)
    rows = meta.loc[meta["file_name"].astype(str) == path.name]
    if rows.empty and len(meta) == 1:
        row = meta.iloc[0]
    elif rows.empty:
        raise ValueError(f"No metadata row for {path.name}")
    else:
        row = rows.iloc[0]
    if int(row["time_steps"]) != len(data):
        raise ValueError("DETECT_META.csv and the series length disagree")
    split = int(row["train_lens"])
    if not 0 < split < len(data):
        raise ValueError("train_lens must be strictly between zero and time_steps")
    return data[:split], data[split:], labels[split:]


def _load_psm(root: Path):
    train = pd.read_csv(root / "train.csv").iloc[:, 1:].to_numpy(dtype=np.float32)
    test = pd.read_csv(root / "test.csv").iloc[:, 1:].to_numpy(dtype=np.float32)
    labels = pd.read_csv(root / "test_label.csv").iloc[:, 1:].to_numpy(dtype=np.float32)
    return train, test, labels


def _load_msl(root: Path):
    return (
        np.load(root / "MSL_train.npy").astype(np.float32),
        np.load(root / "MSL_test.npy").astype(np.float32),
        np.load(root / "MSL_test_label.npy").astype(np.float32),
    )


def load_sequences(dataset: str, data_root: str | Path):
    """Load raw reference/test arrays without consulting test labels for fitting."""
    root = Path(data_root) / dataset
    if dataset in LONG_FORM_DATASETS:
        reference, test, labels = _load_long_form(root, dataset)
    elif dataset == "PSM":
        reference, test, labels = _load_psm(root)
    elif dataset == "MSL":
        reference, test, labels = _load_msl(root)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    reference = np.nan_to_num(np.asarray(reference, dtype=np.float32))
    test = np.nan_to_num(np.asarray(test, dtype=np.float32))
    labels = (np.asarray(labels).reshape(-1) > 0).astype(np.int8)
    if len(test) != len(labels):
        raise ValueError("Test samples and labels have different lengths")
    if reference.ndim != 2 or test.ndim != 2 or reference.shape[1] != test.shape[1]:
        raise ValueError("Reference/test arrays must be 2D and have identical channel counts")
    return reference, test, labels


class WindowDataset(Dataset):
    """Stride-one windows over one already standardized sequence."""

    def __init__(self, values, window: int, labels=None):
        self.values = np.asarray(values, dtype=np.float32)
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int8)
        self.window = int(window)
        if len(self.values) < self.window:
            raise ValueError("Sequence is shorter than the input window")

    def __len__(self):
        return len(self.values) - self.window + 1

    def __getitem__(self, index):
        x = self.values[index : index + self.window]
        if self.labels is None:
            return x
        return x, self.labels[index : index + self.window]


def make_splits(dataset: str, data_root: str | Path, window: int):
    """Fit scaling on the first 80% of reference data and return four splits."""
    reference, test, labels = load_sequences(dataset, data_root)
    cut = int(0.8 * len(reference))
    if cut < window or len(reference) - cut < window:
        raise ValueError("The chronological train/validation split is too short")
    scaler = StandardScaler().fit(reference[:cut])
    scaled_reference = scaler.transform(reference).astype(np.float32)
    scaled_test = scaler.transform(test).astype(np.float32)
    return {
        "train": WindowDataset(scaled_reference[:cut], window),
        "validation": WindowDataset(scaled_reference[cut:], window),
        "test": WindowDataset(scaled_test, window, labels),
        "test_length": len(test),
        "labels": labels,
        "channels": reference.shape[1],
    }
