"""Metrics utilities for FBCSP evaluation."""
from __future__ import annotations

import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute balanced accuracy."""
    return balanced_accuracy_score(y_true, y_pred)


def confusion_matrix_labels(y_true: np.ndarray, y_pred: np.ndarray, labels: List[int] = None) -> np.ndarray:
    """Compute confusion matrix."""
    if labels is None:
        labels = [0, 1]
    return confusion_matrix(y_true, y_pred, labels=labels)


def bootstrap_ci_trial_level(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42
) -> Tuple[float, float]:
    """
    Compute bootstrap confidence interval at trial level.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels (n_windows,)
    y_pred : np.ndarray
        Predicted labels (n_windows,)
    groups : np.ndarray
        Trial indices for each window (n_windows,)
    n_bootstrap : int
        Number of bootstrap samples
    confidence : float
        Confidence level (e.g., 0.95)
    seed : int
        Random seed
    
    Returns
    -------
    Tuple[float, float]
        (lower_bound, upper_bound) of the confidence interval
    """
    np.random.seed(seed)
    
    unique_trials = np.unique(groups)
    n_trials = len(unique_trials)
    
    # Compute trial-level predictions (majority vote)
    trial_true = np.zeros(n_trials, dtype=int)
    trial_pred = np.zeros(n_trials, dtype=int)
    
    for i, trial_id in enumerate(unique_trials):
        mask = groups == trial_id
        trial_true[i] = y_true[mask][0]  # All windows in a trial have same label
        # Majority vote for prediction
        pred_trial = y_pred[mask]
        trial_pred[i] = np.bincount(pred_trial).argmax()
    
    # Bootstrap at trial level
    ba_scores = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n_trials, size=n_trials, replace=True)
        ba = balanced_accuracy_score(trial_true[idx], trial_pred[idx])
        ba_scores.append(ba)
    
    ba_scores = np.array(ba_scores)
    alpha = (1 - confidence) / 2
    lower = np.percentile(ba_scores, 100 * alpha)
    upper = np.percentile(ba_scores, 100 * (1 - alpha))
    
    return lower, upper


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Optional[np.ndarray] = None,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42
) -> Dict:
    """
    Compute comprehensive metrics.
    
    Returns
    -------
    dict with keys: ba, ci_lower, ci_upper, cm, n_trials, n_windows
    """
    ba = balanced_accuracy(y_true, y_pred)
    cm = confusion_matrix_labels(y_true, y_pred)
    
    result = {
        "ba": float(ba),
        "cm": cm.tolist(),
        "n_windows": int(len(y_true)),
    }
    
    if groups is not None:
        result["n_trials"] = int(len(np.unique(groups)))
        ci_lower, ci_upper = bootstrap_ci_trial_level(
            y_true, y_pred, groups, n_bootstrap, confidence, seed
        )
        result["ci_lower"] = float(ci_lower)
        result["ci_upper"] = float(ci_upper)
    
    return result


def aggregate_subject_results(subject_results: List[Dict]) -> Dict:
    """
    Aggregate results across subjects.
    
    Returns
    -------
    dict with mean, std, ci of BA across subjects
    """
    bas = [r["mean_ba"] for r in subject_results]
    mean_ba = np.mean(bas)
    std_ba = np.std(bas, ddof=1)
    
    # Bootstrap CI across subjects
    n_subjects = len(bas)
    n_bootstrap = 10000
    boot_means = []
    np.random.seed(42)
    for _ in range(n_bootstrap):
        idx = np.random.choice(n_subjects, size=n_subjects, replace=True)
        boot_means.append(np.mean([bas[i] for i in idx]))
    
    ci_lower = np.percentile(boot_means, 2.5)
    ci_upper = np.percentile(boot_means, 97.5)
    
    return {
        "mean_ba": float(mean_ba),
        "std_ba": float(std_ba),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "subject_bas": bas,
        "n_subjects": n_subjects
    }