#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Training utilities for EEGCCT."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import bootstrap
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from src.mestradopy.eeg.mi_eegnet.data import carrega_bci2b, carrega_own


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def standardize_per_channel(X: np.ndarray) -> np.ndarray:
    """Standardize each channel independently (z-score per channel per trial)."""
    # X: (N, C, T)
    mean = X.mean(axis=2, keepdims=True)
    std = X.std(axis=2, keepdims=True) + 1e-9
    X = (X - mean) / std
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def prepare_bci2b_data(data_dir: Path, fs: int = 128, l_freq: float = 8.0,
                       h_freq: float = 32.0, window_sec: float = 2.0,
                       cue_offset: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess BCIC IV 2b data."""
    X, y, subj = carrega_bci2b(data_dir, fs=fs, l_freq=l_freq,
                                h_freq=h_freq, window_sec=window_sec,
                                cue_offset=cue_offset)
    X = standardize_per_channel(X)
    return X.astype(np.float32), y.astype(np.int64), subj.astype(np.int64)


def prepare_pilot_data(data_dir: Path, fs: int = 128, l_freq: float = 8.0,
                       h_freq: float = 32.0, window_sec: float = 2.0,
                       step_sec: float = 0.5, trial_sec: float = 4.0,
                       fase: str = "MI") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and preprocess pilot data."""
    X, y, groups, trial_y = carrega_own(data_dir, fs=fs, l_freq=l_freq,
                                         h_freq=h_freq, window_sec=window_sec,
                                         step_sec=step_sec, trial_sec=trial_sec,
                                         fase=fase)
    X = standardize_per_channel(X)
    return X.astype(np.float32), y.astype(np.int64), groups.astype(np.int64), trial_y.astype(np.int64)


def cross_session_bci2b(X: np.ndarray, y: np.ndarray, subj: np.ndarray) -> List[Dict[str, Any]]:
    """Perform within-subject cross-session validation for BCIC IV 2b.

    For each subject, train on 2 sessions, test on the 3rd session.
    Returns list of results per subject per fold.
    """
    results = []
    subjects = np.unique(subj)

    for s in subjects:
        # Get sessions for this subject
        mask = subj == s
        X_s = X[mask]
        y_s = y[mask]
        # Need to determine sessions from file names or use subj info
        # In BCIC 2b, each subject has 3 T sessions: 01T, 02T, 03T
        # The subj array contains subject number, not session
        # We need to load with session info

    return results


def cross_session_bci2b_detailed(data_dir: Path, fs: int = 128) -> List[Dict[str, Any]]:
    """Perform within-subject cross-session validation loading sessions separately.

    Returns list of dicts with keys: subject, test_session, ba, acc, cm
    """
    from src.mestradopy.eeg.mi_eegnet.data import carrega_bci2b

    results = []
    subjects = range(1, 10)  # B01-B09

    for s in subjects:
        # Load each session separately
        sessions_data = {}
        for sess in [1, 2, 3]:
            # Find the file for this subject and session (format: B{subject:02d}{session:02d}T.gdf)
            files = list(data_dir.glob(f"B{s:02d}{sess:02d}T.gdf"))
            if not files:
                continue
            f = files[0]
            raw = __import__('mne').io.read_raw_gdf(str(f), preload=True, verbose=False)
            raw.filter(8.0, 32.0, verbose=False)
            raw.resample(fs, verbose=False)
            picks = [c for c in ["EEG:C3", "EEG:Cz", "EEG:C4"] if c in raw.ch_names]
            raw.pick(picks)
            data = raw.get_data()
            events, event_id = __import__('mne').events_from_annotations(raw, verbose=False)
            code_to_label = {}
            for code, nome in [(769, 0), (770, 1)]:
                if str(code) in event_id:
                    code_to_label[int(event_id[str(code)])] = nome
            ev = events[np.isin(events[:, 2], list(code_to_label))]
            n = int(2.0 * fs)
            X_sess, y_sess = [], []
            for sample, _, code in ev:
                start = int(sample + 1.0 * fs)
                end = start + n
                if start < 0 or end > data.shape[1]:
                    continue
                X_sess.append(data[:, start:end])
                y_sess.append(code_to_label[int(code)])
            if X_sess:
                X_sess = np.stack(X_sess).astype(np.float32)
                y_sess = np.array(y_sess).astype(np.int64)
                X_sess = standardize_per_channel(X_sess)
                sessions_data[sess] = (X_sess, y_sess)

        # Cross-session: train on 2, test on 1
        for test_sess in [1, 2, 3]:
            if test_sess not in sessions_data:
                continue
            train_sess = [s for s in [1, 2, 3] if s != test_sess and s in sessions_data]
            if len(train_sess) != 2:
                continue

            X_train = np.concatenate([sessions_data[s][0] for s in train_sess])
            y_train = np.concatenate([sessions_data[s][1] for s in train_sess])
            X_test, y_test = sessions_data[test_sess]

            results.append({
                "subject": s,
                "test_session": test_sess,
                "train_sessions": train_sess,
                "X_train": X_train, "y_train": y_train,
                "X_test": X_test, "y_test": y_test,
                "n_train": len(X_train), "n_test": len(X_test)
            })

    return results


def load_folds_piloto(folds_path: Path) -> List[Dict[str, List[int]]]:
    """Load canonical folds for pilot data."""
    with open(folds_path, 'r') as f:
        data = json.load(f)
    return data["folds"]


def bootstrap_ci_ba(y_true: np.ndarray, y_pred: np.ndarray, groups: np.ndarray,
                    n_resamples: int = 2000, confidence_level: float = 0.95,
                    seed: int = 42) -> Tuple[float, float]:
    """Compute bootstrap confidence interval for balanced accuracy at trial level.

    Args:
        y_true: True labels per window
        y_pred: Predicted labels per window
        groups: Trial group indices per window
        n_resamples: Number of bootstrap resamples
        confidence_level: Confidence level
        seed: Random seed

    Returns:
        (lower_bound, upper_bound) of CI
    """
    # Aggregate predictions per trial
    unique_trials = np.unique(groups)
    trial_true = []
    trial_pred = []
    for t in unique_trials:
        mask = groups == t
        trial_true.append(y_true[mask][0])  # All windows in trial have same label
        # Majority vote
        trial_pred.append(int(np.mean(y_pred[mask]).round()))

    trial_true = np.array(trial_true)
    trial_pred = np.array(trial_pred)

    # Manual bootstrap for compatibility
    rng = np.random.default_rng(seed)
    n_trials = len(trial_true)
    bas = []
    for _ in range(n_resamples):
        idx = rng.choice(n_trials, n_trials, replace=True)
        ba = balanced_accuracy_score(trial_true[idx], trial_pred[idx])
        bas.append(ba)

    bas = np.array(bas)
    alpha = (1 - confidence_level) / 2
    lower = np.percentile(bas, 100 * alpha)
    upper = np.percentile(bas, 100 * (1 - alpha))
    return float(lower), float(upper)


def train_epoch(model: nn.Module, loader: torch.utils.data.DataLoader,
                optimizer: torch.optim.Optimizer, criterion: nn.Module,
                device: torch.device, augmentation_fn=None,
                X_aug: np.ndarray = None, y_aug: np.ndarray = None,
                batch_size: int = 32) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if augmentation_fn is not None and X_aug is not None and y_aug is not None:
            aug_images, aug_labels = augmentation_fn(X_aug, y_aug, batch_size)
            aug_images = torch.from_numpy(aug_images).to(device).float()
            aug_labels = torch.from_numpy(aug_labels).to(device).long()
            images = torch.cat((images, aug_images))
            labels = torch.cat((labels, aug_labels))

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches if n_batches > 0 else 0.0


def validate(model: nn.Module, loader: torch.utils.data.DataLoader,
             criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    """Validate model."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return total_loss / len(loader) if len(loader) > 0 else 0.0, correct / total if total > 0 else 0.0


class EarlyStopping:
    """Early stopping callback."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_state = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}

        return self.early_stop

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def segmentation_augmentation(timg: np.ndarray, label: np.ndarray,
                               batch_size: int, n_segments: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Segmentation and Reconstruction (S&R) data augmentation from original EEGCCT."""
    aug_data = []
    aug_label = []

    for cls4aug in range(2):  # 2 classes
        cls_idx = np.where(label == cls4aug)[0]
        tmp_data = timg[cls_idx]
        tmp_label = label[cls_idx]

        if len(tmp_data) == 0:
            continue

        tmp_aug_data = np.zeros((batch_size // 2, *tmp_data.shape[1:]), dtype=tmp_data.dtype)
        for ri in range(batch_size // 2):
            for rj in range(n_segments):
                rand_idx = np.random.randint(0, len(tmp_data), n_segments)
                seg_len = tmp_data.shape[-1] // n_segments
                start = rj * seg_len
                end = (rj + 1) * seg_len if rj < n_segments - 1 else tmp_data.shape[-1]
                tmp_aug_data[ri, ..., start:end] = tmp_data[rand_idx[rj], ..., start:end]

        aug_data.append(tmp_aug_data)
        aug_label.append(tmp_label[:batch_size // 2])

    if not aug_data:
        return np.zeros((0, *timg.shape[1:]), dtype=timg.dtype), np.zeros((0,), dtype=label.dtype)

    aug_data = np.concatenate(aug_data)
    aug_label = np.concatenate(aug_label)

    aug_shuffle = np.random.permutation(len(aug_data))
    aug_data = aug_data[aug_shuffle]
    aug_label = aug_label[aug_shuffle]

    return aug_data, aug_label