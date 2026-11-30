#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark FBCSP+LDA on BCIC IV-2b and Pilot datasets.

Usage:
    python -m src.mestradopy.tools.bench_fbcsp_lda --help
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import sys

import numpy as np
import mne
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.base import clone

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from mestradopy.eeg.mi_eegnet.data import carrega_bci2b, carrega_own
from mestradopy.eeg.fbcsp import FBCSP, FilterBank, CSP
from mestradopy.eeg.fbcsp.metrics import aggregate_subject_results

mne.set_log_level("ERROR")
warnings.filterwarnings("ignore", message=".*Highpass cutoff frequency.*")


# Default frequency bands for FBCSP
DEFAULT_BANDS = [
    (4, 8), (8, 12), (12, 16), (16, 20),
    (20, 24), (24, 28), (28, 32), (32, 36), (36, 40)
]

# BCIC IV-2b subjects
SUBJECTS_2B = list(range(1, 10))  # B01 to B09

# Pilot sessions - use the original directories
PILOT_SESSIONS = {
    "s01": "outputs/eeg/piloto_me_mi_s01",
    "s02": "outputs/eeg/piloto_me_mi_s02"
}


def load_folds_piloto(folds_path: Path) -> Dict:
    """Load canonical pilot folds."""
    with open(folds_path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# 2b: Within-subject cross-session with internal CV tuning
# ============================================================

def run_bci2b_cross_session(
    data_dir: Path,
    fs: int = 128,
    bands: List[Tuple[float, float]] = None,
    n_csp_components: int = 4,
    csp_reg: float = 1e-2,
    lda_shrinkage: str = "auto",
    use_band_selection: bool = True,
    n_bands_to_select: int = 5,
    seed: int = 42
) -> Dict:
    """
    Run within-subject cross-session validation on BCIC IV-2b.
    
    For each subject: train on 2 sessions, test on 1 (3 folds per subject).
    Uses internal CV on training sessions for hyperparameter tuning.
    """
    if bands is None:
        bands = DEFAULT_BANDS
    
    print(f"Loading BCIC IV-2b data from {data_dir}...")
    X, y, subj = carrega_bci2b(data_dir, fs=fs, l_freq=4.0, h_freq=40.0)
    
    print(f"Loaded {len(X)} trials from subjects {np.unique(subj)}")
    
    subject_results = []
    
    for s in SUBJECTS_2B:
        print(f"\n--- Subject B{s:02d} ---")
        mask = subj == s
        X_s = X[mask]
        y_s = y[mask]
        
        # Load sessions separately
        session_data = []
        session_files = sorted(data_dir.glob(f"B{s:02d}*T.gdf"))
        
        for sf in session_files:
            raw = mne.io.read_raw_gdf(str(sf), preload=True, verbose=False)
            raw.filter(4.0, 40.0, verbose=False)
            raw.resample(fs, verbose=False)
            picks = ["EEG:C3", "EEG:Cz", "EEG:C4"]
            raw.pick(picks)
            data = raw.get_data()
            events, event_id = mne.events_from_annotations(raw, verbose=False)
            
            code_to_label = {}
            for code, nome in [(769, 0), (770, 1)]:
                if str(code) in event_id:
                    code_to_label[int(event_id[str(code)])] = nome
            
            ev = events[np.isin(events[:, 2], list(code_to_label))]
            n_samples = int(2.0 * fs)
            
            X_sess, y_sess = [], []
            for sample, _, code in ev:
                start = int(sample + 1.0 * fs)  # cue_offset = 1s
                end = start + n_samples
                if start < 0 or end > data.shape[1]:
                    continue
                X_sess.append(data[:, start:end])
                y_sess.append(code_to_label[int(code)])
            
            if len(X_sess) > 0:
                session_data.append((np.stack(X_sess), np.array(y_sess)))
        
        print(f"  Sessions: {len(session_data)}")
        for i, (X_sess, y_sess) in enumerate(session_data):
            print(f"    Session {i+1}: {len(X_sess)} trials, class balance: {np.bincount(y_sess)}")
        
        if len(session_data) != 3:
            print(f"  WARNING: Expected 3 sessions, got {len(session_data)}")
            continue
        
        # Leave-one-session-out cross validation
        session_bas = []
        session_details = []
        
        for test_idx in range(3):
            train_idxs = [i for i in range(3) if i != test_idx]
            
            X_train = np.concatenate([session_data[i][0] for i in train_idxs])
            y_train = np.concatenate([session_data[i][1] for i in train_idxs])
            X_test = session_data[test_idx][0]
            y_test = session_data[test_idx][1]
            
            print(f"  Fold {test_idx+1}: train={len(X_train)}, test={len(X_test)}")
            
            # Train FBCSP with internal CV for band selection
            model = FBCSP(
                bands=bands,
                fs=fs,
                n_csp_components=n_csp_components,
                csp_reg=csp_reg,
                lda_solver="lsqr",
                lda_shrinkage=lda_shrinkage,
                log_var_norm=True,
                select_bands=use_band_selection,
                n_bands_to_select=n_bands_to_select,
                cv_folds=3,
                random_state=seed
            )
            model.fit(X_train, y_train)
            
            if model.selected_band_indices_ is not None:
                print(f"    Selected bands: {[bands[i] for i in model.selected_band_indices_]}")
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Metrics
            ba = balanced_accuracy_score(y_test, y_pred)
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            
            session_bas.append(ba)
            session_details.append({
                "test_session": test_idx + 1,
                "ba": float(ba),
                "cm": cm.tolist(),
                "n_test": int(len(y_test)),
                "selected_bands": [list(bands[i]) for i in model.selected_band_indices_] if model.selected_band_indices_ else None
            })
            
            print(f"    BA: {ba:.4f}")
        
        mean_ba = np.mean(session_bas)
        std_ba = np.std(session_bas, ddof=1)
        
        print(f"  Subject B{s:02d} mean BA: {mean_ba:.4f} ± {std_ba:.4f}")
        
        subject_results.append({
            "subject": f"B{s:02d}",
            "mean_ba": float(mean_ba),
            "std_ba": float(std_ba),
            "session_bas": [float(b) for b in session_bas],
            "session_details": session_details
        })
    
    # Aggregate across subjects
    aggregate = aggregate_subject_results(subject_results)
    
    return {
        "subjects": subject_results,
        "aggregate": aggregate,
        "config": {
            "fs": fs,
            "bands": bands,
            "n_csp_components": n_csp_components,
            "csp_reg": csp_reg,
            "lda_shrinkage": lda_shrinkage,
            "use_band_selection": use_band_selection,
            "n_bands_to_select": n_bands_to_select,
            "seed": seed
        }
    }


# ============================================================
# Pilot: Trial-level metrics, permutations, baselines
# ============================================================

def compute_trial_metrics(
    y_true_windows: np.ndarray,
    y_pred_windows: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 42
) -> Dict:
    """
    Compute metrics at trial level (majority vote across windows).
    """
    np.random.seed(seed)
    
    unique_trials = np.unique(groups)
    n_trials = len(unique_trials)
    
    # Get true labels per trial (assumed constant within trial)
    trial_true = np.zeros(n_trials, dtype=int)
    trial_pred = np.zeros(n_trials, dtype=int)
    
    for i, trial_id in enumerate(unique_trials):
        mask = groups == trial_id
        trial_true[i] = y_true_windows[mask][0]
        pred_counts = np.bincount(y_pred_windows[mask], minlength=2)
        trial_pred[i] = np.argmax(pred_counts)
    
    # Balanced accuracy at trial level
    ba = balanced_accuracy_score(trial_true, trial_pred)
    cm = confusion_matrix(trial_true, trial_pred, labels=[0, 1])
    
    # Bootstrap CI at trial level
    ba_scores = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n_trials, size=n_trials, replace=True)
        ba_scores.append(balanced_accuracy_score(trial_true[idx], trial_pred[idx]))
    
    ba_scores = np.array(ba_scores)
    alpha = (1 - confidence) / 2
    ci_lower = float(np.percentile(ba_scores, 100 * alpha))
    ci_upper = float(np.percentile(ba_scores, 100 * (1 - alpha)))
    
    return {
        "ba": float(ba),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "cm": cm.tolist(),
        "n_trials": int(n_trials),
        "trial_true": trial_true.tolist(),
        "trial_pred": trial_pred.tolist()
    }


def permutation_test_full(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_trials: List[int],
    test_trials: List[int],
    n_permutations: int = 1000,
    bands: List[Tuple[float, float]] = None,
    fs: int = 128,
    n_csp_components: int = 4,
    csp_reg: float = 1e-2,
    lda_shrinkage: str = "auto",
    use_band_selection: bool = True,
    n_bands_to_select: int = 5,
    seed: int = 42
) -> Dict:
    """
    Full permutation test at trial level: shuffle trial labels, re-fit CSP+LDA each time.
    This is the proper permutation test (not just re-fitting LDA on fixed features).
    """
    if bands is None:
        bands = DEFAULT_BANDS
    
    np.random.seed(seed)
    
    # Create train/test masks
    train_mask = np.isin(groups, train_trials)
    test_mask = np.isin(groups, test_trials)
    
    X_train = X[train_mask]
    y_train = y[train_mask]
    groups_train = groups[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]
    groups_test = groups[test_mask]
    
    # Get true trial labels for test set
    unique_test_trials = np.unique(groups_test)
    trial_true = np.array([y_test[groups_test == t][0] for t in unique_test_trials])
    
    # Original model and BA
    model = FBCSP(
        bands=bands,
        fs=fs,
        n_csp_components=n_csp_components,
        csp_reg=csp_reg,
        lda_solver="lsqr",
        lda_shrinkage=lda_shrinkage,
        log_var_norm=True,
        select_bands=use_band_selection,
        n_bands_to_select=n_bands_to_select,
        cv_folds=3,
        random_state=seed
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    orig_metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
    orig_ba = orig_metrics["ba"]
    
    # Permutation test: re-fit full model each time
    perm_bas = []
    n_train_trials = len(np.unique(groups_train))
    
    for perm in range(n_permutations):
        # Shuffle training labels at trial level
        unique_train_trials = np.unique(groups_train)
        train_trial_labels = np.array([y_train[groups_train == t][0] for t in unique_train_trials])
        shuffled_labels = np.random.permutation(train_trial_labels)
        
        # Assign shuffled labels back to windows
        y_train_shuffled = np.zeros_like(y_train)
        for i, t in enumerate(unique_train_trials):
            mask = groups_train == t
            y_train_shuffled[mask] = shuffled_labels[i]
        
        # Re-fit full FBCSP+LDA
        model_perm = FBCSP(
            bands=bands,
            fs=fs,
            n_csp_components=n_csp_components,
            csp_reg=csp_reg,
            lda_solver="lsqr",
            lda_shrinkage=lda_shrinkage,
            log_var_norm=True,
            select_bands=use_band_selection,
            n_bands_to_select=n_bands_to_select,
            cv_folds=3,
            random_state=seed + perm + 1000
        )
        model_perm.fit(X_train, y_train_shuffled)
        y_pred_perm = model_perm.predict(X_test)
        
        perm_metrics = compute_trial_metrics(y_test, y_pred_perm, groups_test, seed=seed + perm + 2000)
        perm_bas.append(perm_metrics["ba"])
    
    perm_bas = np.array(perm_bas)
    p_value = float(np.mean(perm_bas >= orig_ba))
    
    return {
        "original_ba": float(orig_ba),
        "perm_bas": perm_bas.tolist(),
        "perm_mean": float(np.mean(perm_bas)),
        "perm_std": float(np.std(perm_bas)),
        "p_value": p_value,
        "n_permutations": n_permutations
    }


def simple_feature_baselines(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    train_trials: List[int],
    test_trials: List[int],
    fs: int = 128,
    seed: int = 42
) -> Dict:
    """
    Compute baseline performance with simple features:
    - Variance per channel (broadband)
    - Bandpower in standard bands
    """
    from scipy import signal
    
    train_mask = np.isin(groups, train_trials)
    test_mask = np.isin(groups, test_trials)
    
    X_train, y_train, groups_train = X[train_mask], y[train_mask], groups[train_mask]
    X_test, y_test, groups_test = X[test_mask], y[test_mask], groups[test_mask]
    
    n_channels = X.shape[1]
    nyq = fs / 2
    
    # Standard EEG bands
    std_bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 45),
        "mu": (8, 12),
        "low_beta": (13, 20),
        "high_beta": (20, 30)
    }
    
    results = {}
    
    # 1. Broadband variance per channel
    var_train = np.var(X_train, axis=2)  # (n_train, n_ch)
    var_test = np.var(X_test, axis=2)
    
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(var_train, y_train)
    y_pred = lda.predict(var_test)
    
    metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
    results["variance_per_channel"] = {
        "window_ba": float(balanced_accuracy_score(y_test, y_pred)),
        "trial_ba": metrics["ba"],
        "ci_lower": metrics["ci_lower"],
        "ci_upper": metrics["ci_upper"],
        "cm": metrics["cm"]
    }
    
    # 2. Bandpower features per channel per band
    bp_train_list = []
    bp_test_list = []
    
    for band_name, (low, high) in std_bands.items():
        if low >= nyq or high >= nyq:
            continue
        b, a = signal.butter(4, [low/nyq, high/nyq], btype='bandpass')
        
        # Filter and compute bandpower (variance of filtered signal)
        X_train_filt = signal.filtfilt(b, a, X_train, axis=2)
        X_test_filt = signal.filtfilt(b, a, X_test, axis=2)
        
        bp_train = np.var(X_train_filt, axis=2)  # (n_train, n_ch)
        bp_test = np.var(X_test_filt, axis=2)
        
        bp_train_list.append(bp_train)
        bp_test_list.append(bp_test)
    
    if bp_train_list:
        bp_train_all = np.concatenate(bp_train_list, axis=1)
        bp_test_all = np.concatenate(bp_test_list, axis=1)
        
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(bp_train_all, y_train)
        y_pred = lda.predict(bp_test_all)
        
        metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
        results["bandpower_all"] = {
            "window_ba": float(balanced_accuracy_score(y_test, y_pred)),
            "trial_ba": metrics["ba"],
            "ci_lower": metrics["ci_lower"],
            "ci_upper": metrics["ci_upper"],
            "cm": metrics["cm"]
        }
    
    # 3. Per-band evaluation (individual bands)
    for band_name, (low, high) in std_bands.items():
        if low >= nyq or high >= nyq:
            continue
        b, a = signal.butter(4, [low/nyq, high/nyq], btype='bandpass')
        
        X_train_filt = signal.filtfilt(b, a, X_train, axis=2)
        X_test_filt = signal.filtfilt(b, a, X_test, axis=2)
        
        bp_train = np.var(X_train_filt, axis=2)
        bp_test = np.var(X_test_filt, axis=2)
        
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        lda.fit(bp_train, y_train)
        y_pred = lda.predict(bp_test)
        
        metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
        results[f"bandpower_{band_name}"] = {
            "window_ba": float(balanced_accuracy_score(y_test, y_pred)),
            "trial_ba": metrics["ba"],
            "ci_lower": metrics["ci_lower"],
            "ci_upper": metrics["ci_upper"],
            "cm": metrics["cm"]
        }
    
    return results


def check_artifacts(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    trial_y: np.ndarray,
    fs: int = 128
) -> Dict:
    """
    Check for artifacts (EMG, drift) correlated with class.
    
    Computes:
    - High-frequency power (EMG proxy) per trial per class
    - Low-frequency drift per trial
    - Channel-wise statistics
    """
    from scipy import signal
    
    unique_trials = np.unique(groups)
    n_trials = len(unique_trials)
    n_channels = X.shape[1]
    nyq = fs / 2
    
    # High-frequency power (20-50 Hz) as EMG proxy
    if nyq > 50:
        b_emg, a_emg = signal.butter(4, [20/nyq, 50/nyq], btype='bandpass')
    else:
        b_emg, a_emg = signal.butter(4, [20/nyq, min(45, nyq-1)/nyq], btype='bandpass')
    
    # Low-frequency drift (0.1-1 Hz)
    b_drift, a_drift = signal.butter(4, [0.1/nyq, 1.0/nyq], btype='bandpass')
    
    emg_power_by_class = {0: [], 1: []}
    drift_power_by_class = {0: [], 1: []}
    ch_power_by_class = {0: [], 1: []}
    
    for i, trial_id in enumerate(unique_trials):
        mask = groups == trial_id
        cls = y[mask][0]
        X_trial = X[mask]  # (5 windows, n_ch, n_samples)
        
        # Average across windows
        X_trial_avg = np.mean(X_trial, axis=0)  # (n_ch, n_samples)
        
        # EMG power
        X_emg = signal.filtfilt(b_emg, a_emg, X_trial_avg, axis=1)
        emg_pow = np.var(X_emg, axis=1)  # per channel
        emg_power_by_class[cls].append(np.mean(emg_pow))
        
        # Drift power
        X_drift = signal.filtfilt(b_drift, a_drift, X_trial_avg, axis=1)
        drift_pow = np.var(X_drift, axis=1)
        drift_power_by_class[cls].append(np.mean(drift_pow))
        
        # Channel power (broadband)
        ch_pow = np.var(X_trial_avg, axis=1)
        ch_power_by_class[cls].append(ch_pow)
    
    # Statistical tests
    from scipy.stats import ttest_ind, mannwhitneyu
    
    emg_0 = np.array(emg_power_by_class[0])
    emg_1 = np.array(emg_power_by_class[1])
    drift_0 = np.array(drift_power_by_class[0])
    drift_1 = np.array(drift_power_by_class[1])
    
    emg_ttest = ttest_ind(emg_0, emg_1)
    emg_mw = mannwhitneyu(emg_0, emg_1, alternative='two-sided')
    drift_ttest = ttest_ind(drift_0, drift_1)
    drift_mw = mannwhitneyu(drift_0, drift_1, alternative='two-sided')
    
    # Per-channel t-tests
    ch_0 = np.array(ch_power_by_class[0])  # (n_trials_0, n_ch)
    ch_1 = np.array(ch_power_by_class[1])
    ch_ttests = []
    for ch in range(n_channels):
        t, p = ttest_ind(ch_0[:, ch], ch_1[:, ch])
        ch_ttests.append({"channel": ch, "t": float(t), "p": float(p)})
    
    return {
        "emg_power": {
            "class_0_mean": float(np.mean(emg_0)),
            "class_1_mean": float(np.mean(emg_1)),
            "ttest_p": float(emg_ttest.pvalue),
            "mannwhitney_p": float(emg_mw.pvalue)
        },
        "drift_power": {
            "class_0_mean": float(np.mean(drift_0)),
            "class_1_mean": float(np.mean(drift_1)),
            "ttest_p": float(drift_ttest.pvalue),
            "mannwhitney_p": float(drift_mw.pvalue)
        },
        "channel_power_ttests": ch_ttests
    }


def load_pilot_session(pilot_dir: str, fs: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a single pilot session using the standard carrega_own function."""
    X, y, groups, trial_y = carrega_own(
        Path(pilot_dir), fs=fs, l_freq=4.0, h_freq=40.0,
        window_sec=2.0, step_sec=0.5, trial_sec=4.0, fase="MI"
    )
    return X, y, groups, trial_y


def load_pilot_combined(pilot_dirs: Dict[str, str], fs: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and combine s01 and s02 pilot data.
    Returns combined X, y, groups, trial_y with global trial indices 0-119.
    """
    all_X, all_y, all_groups, all_trial_y = [], [], [], []
    trial_offset = 0
    
    for session_name in ["s01", "s02"]:
        pilot_dir = pilot_dirs[session_name]
        print(f"Loading {session_name} from {pilot_dir}...")
        
        X, y, groups, trial_y = load_pilot_session(pilot_dir, fs=fs)
        
        groups_global = groups + trial_offset
        
        all_X.append(X)
        all_y.append(y)
        all_groups.append(groups_global)
        all_trial_y.append(trial_y)
        
        trial_offset += len(trial_y)
        print(f"  {session_name}: {len(X)} windows, {len(trial_y)} trials (global indices {trial_offset-len(trial_y)}-{trial_offset-1})")
    
    X_combined = np.concatenate(all_X, axis=0)
    y_combined = np.concatenate(all_y, axis=0)
    groups_combined = np.concatenate(all_groups, axis=0)
    trial_y_combined = np.concatenate(all_trial_y, axis=0)
    
    print(f"Combined: {len(X_combined)} windows, {len(trial_y_combined)} trials")
    print(f"Class balance (trials): {np.bincount(trial_y_combined)}")
    
    return X_combined, y_combined, groups_combined, trial_y_combined


def run_pilot_combined(
    pilot_dirs: Dict[str, str],
    folds_path: Path,
    fs: int = 128,
    bands: List[Tuple[float, float]] = None,
    n_csp_components: int = 4,
    csp_reg: float = 1e-2,
    lda_shrinkage: str = "auto",
    use_band_selection: bool = True,
    n_bands_to_select: int = 5,
    seed: int = 42,
    n_permutations: int = 1000
) -> Dict:
    """
    Run pilot experiments on COMBINED s01+s02 data using canonical folds.
    """
    if bands is None:
        bands = DEFAULT_BANDS
    
    folds_data = load_folds_piloto(folds_path)
    folds = folds_data["folds"]
    
    # Load combined data
    X, y, groups, trial_y = load_pilot_combined(pilot_dirs, fs=fs)
    
    results = {
        "target_only": [],
        "permutation_tests": [],
        "simple_baselines": [],
        "artifact_check": {},
        "fold_investigation": {}
    }
    
    # Artifact check on full combined data
    print("\n=== Artifact Check (Combined) ===")
    artifact_results = check_artifacts(X, y, groups, trial_y, fs=fs)
    results["artifact_check"] = artifact_results
    print(f"  EMG proxy (20-50Hz): class0={artifact_results['emg_power']['class_0_mean']:.6f}, "
          f"class1={artifact_results['emg_power']['class_1_mean']:.6f}, "
          f"p={artifact_results['emg_power']['ttest_p']:.4f}")
    print(f"  Drift (0.1-1Hz): class0={artifact_results['drift_power']['class_0_mean']:.6f}, "
          f"class1={artifact_results['drift_power']['class_1_mean']:.6f}, "
          f"p={artifact_results['drift_power']['ttest_p']:.4f}")
    
    for fold_info in folds:
        fold = fold_info["fold"]
        train_trials = fold_info["train_trials"]
        test_trials = fold_info["test_trials"]
        
        print(f"\n=== Fold {fold}: train={len(train_trials)} trials, test={len(test_trials)} trials ===")
        
        train_mask = np.isin(groups, train_trials)
        test_mask = np.isin(groups, test_trials)
        
        X_train, y_train, groups_train = X[train_mask], y[train_mask], groups[train_mask]
        X_test, y_test, groups_test = X[test_mask], y[test_mask], groups[test_mask]
        
        print(f"  Train windows: {len(X_train)}, Test windows: {len(X_test)}")
        print(f"  Train trials: {len(np.unique(groups_train))}, Test trials: {len(np.unique(groups_test))}")
        
        # 1. Target-only FBCSP
        print(f"  Target-only FBCSP...")
        model = FBCSP(
            bands=bands,
            fs=fs,
            n_csp_components=n_csp_components,
            csp_reg=csp_reg,
            lda_solver="lsqr",
            lda_shrinkage=lda_shrinkage,
            log_var_norm=True,
            select_bands=use_band_selection,
            n_bands_to_select=n_bands_to_select,
            cv_folds=3,
            random_state=seed
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        if model.selected_band_indices_ is not None:
            print(f"    Selected bands: {[bands[i] for i in model.selected_band_indices_]}")
        
        metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
        
        fold_result = {
            "fold": fold,
            "ba": metrics["ba"],
            "ci_lower": metrics["ci_lower"],
            "ci_upper": metrics["ci_upper"],
            "cm": metrics["cm"],
            "n_train_trials": len(train_trials),
            "n_test_trials": len(test_trials),
            "n_train_windows": int(len(X_train)),
            "n_test_windows": int(len(X_test)),
            "trial_true": metrics["trial_true"],
            "trial_pred": metrics["trial_pred"],
            "selected_bands": [list(bands[i]) for i in model.selected_band_indices_] if model.selected_band_indices_ else None
        }
        results["target_only"].append(fold_result)
        print(f"    Trial BA: {metrics['ba']:.4f} (CI: [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}])")
        print(f"    CM: {metrics['cm']}")
        
        # 2. Permutation test (full re-fit)
        print(f"  Permutation test ({n_permutations} permutations)...")
        perm_result = permutation_test_full(
            X, y, groups, train_trials, test_trials,
            n_permutations=n_permutations,
            bands=bands, fs=fs, n_csp_components=n_csp_components,
            csp_reg=csp_reg, lda_shrinkage=lda_shrinkage,
            use_band_selection=use_band_selection,
            n_bands_to_select=n_bands_to_select,
            seed=seed
        )
        perm_result["fold"] = fold
        results["permutation_tests"].append(perm_result)
        print(f"    Original BA: {perm_result['original_ba']:.4f}, p-value: {perm_result['p_value']:.4f}")
        print(f"    Null distribution: mean={perm_result['perm_mean']:.4f}, std={perm_result['perm_std']:.4f}")
        
        # 3. Simple feature baselines
        print(f"  Simple feature baselines...")
        baselines = simple_feature_baselines(
            X, y, groups, train_trials, test_trials, fs=fs, seed=seed
        )
        baselines["fold"] = fold
        results["simple_baselines"].append(baselines)
        for name, vals in baselines.items():
            if name != "fold":
                print(f"    {name}: trial BA={vals['trial_ba']:.4f}, window BA={vals['window_ba']:.4f}")
    
    # Aggregate across folds
    bas = [r["ba"] for r in results["target_only"]]
    results["target_only_aggregate"] = {
        "mean_ba": float(np.mean(bas)),
        "std_ba": float(np.std(bas, ddof=1)),
        "fold_bas": bas
    }
    print(f"\nTarget-only aggregate BA: {np.mean(bas):.4f} ± {np.std(bas, ddof=1):.4f}")
    
    return results


def run_pilot_separate(
    pilot_dirs: Dict[str, str],
    fs: int = 128,
    bands: List[Tuple[float, float]] = None,
    n_csp_components: int = 4,
    csp_reg: float = 1e-2,
    lda_shrinkage: str = "auto",
    use_band_selection: bool = True,
    n_bands_to_select: int = 5,
    seed: int = 42,
    n_permutations: int = 500
) -> Dict:
    """
    Run pilot experiments on s01 and s02 SEPARATELY with their own 5-fold CV.
    """
    if bands is None:
        bands = DEFAULT_BANDS
    
    results = {}
    
    for session_name in ["s01", "s02"]:
        print(f"\n{'='*60}")
        print(f"Pilot Session: {session_name} (Separate 5-fold CV)")
        print(f"{'='*60}")
        
        X, y, groups, trial_y = load_pilot_session(pilot_dirs[session_name], fs=fs)
        print(f"Loaded {len(X)} windows, {len(trial_y)} trials")
        print(f"Class balance (trials): {np.bincount(trial_y)}")
        
        # Create 5-fold CV for this session
        n_trials = len(trial_y)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        
        session_results = {
            "target_only": [],
            "permutation_tests": [],
            "simple_baselines": [],
            "artifact_check": {}
        }
        
        # Artifact check
        artifact_results = check_artifacts(X, y, groups, trial_y, fs=fs)
        session_results["artifact_check"] = artifact_results
        print(f"  EMG proxy: class0={artifact_results['emg_power']['class_0_mean']:.6f}, "
              f"class1={artifact_results['emg_power']['class_1_mean']:.6f}, "
              f"p={artifact_results['emg_power']['ttest_p']:.4f}")
        print(f"  Drift: class0={artifact_results['drift_power']['class_0_mean']:.6f}, "
              f"class1={artifact_results['drift_power']['class_1_mean']:.6f}, "
              f"p={artifact_results['drift_power']['ttest_p']:.4f}")
        
        for fold_idx, (train_trial_idx, test_trial_idx) in enumerate(skf.split(np.arange(n_trials), trial_y)):
            print(f"\n  Fold {fold_idx+1}: train={len(train_trial_idx)} trials, test={len(test_trial_idx)} trials")
            
            train_trials = train_trial_idx.tolist()
            test_trials = test_trial_idx.tolist()
            
            train_mask = np.isin(groups, train_trials)
            test_mask = np.isin(groups, test_trials)
            
            X_train, y_train, groups_train = X[train_mask], y[train_mask], groups[train_mask]
            X_test, y_test, groups_test = X[test_mask], y[test_mask], groups[test_mask]
            
            # Target-only FBCSP
            model = FBCSP(
                bands=bands,
                fs=fs,
                n_csp_components=n_csp_components,
                csp_reg=csp_reg,
                lda_solver="lsqr",
                lda_shrinkage=lda_shrinkage,
                log_var_norm=True,
                select_bands=use_band_selection,
                n_bands_to_select=n_bands_to_select,
                cv_folds=3,
                random_state=seed
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            if model.selected_band_indices_ is not None:
                print(f"    Selected bands: {[bands[i] for i in model.selected_band_indices_]}")
            
            metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
            
            fold_result = {
                "fold": fold_idx + 1,
                "ba": metrics["ba"],
                "ci_lower": metrics["ci_lower"],
                "ci_upper": metrics["ci_upper"],
                "cm": metrics["cm"],
                "n_train_trials": len(train_trials),
                "n_test_trials": len(test_trials),
                "n_train_windows": int(len(X_train)),
                "n_test_windows": int(len(X_test)),
                "trial_true": metrics["trial_true"],
                "trial_pred": metrics["trial_pred"],
                "selected_bands": [list(bands[i]) for i in model.selected_band_indices_] if model.selected_band_indices_ else None
            }
            session_results["target_only"].append(fold_result)
            print(f"    Trial BA: {metrics['ba']:.4f} (CI: [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}])")
            
            # Permutation test (fewer for per-session)
            print(f"  Permutation test ({n_permutations} permutations)...")
            perm_result = permutation_test_full(
                X, y, groups, train_trials, test_trials,
                n_permutations=n_permutations,
                bands=bands, fs=fs, n_csp_components=n_csp_components,
                csp_reg=csp_reg, lda_shrinkage=lda_shrinkage,
                use_band_selection=use_band_selection,
                n_bands_to_select=n_bands_to_select,
                seed=seed
            )
            perm_result["fold"] = fold_idx + 1
            session_results["permutation_tests"].append(perm_result)
            print(f"    Original BA: {perm_result['original_ba']:.4f}, p-value: {perm_result['p_value']:.4f}")
            
            # Simple baselines
            baselines = simple_feature_baselines(
                X, y, groups, train_trials, test_trials, fs=fs, seed=seed
            )
            baselines["fold"] = fold_idx + 1
            session_results["simple_baselines"].append(baselines)
            for name, vals in baselines.items():
                if name != "fold":
                    print(f"    {name}: trial BA={vals['trial_ba']:.4f}")
        
        # Aggregate
        bas = [r["ba"] for r in session_results["target_only"]]
        session_results["target_only_aggregate"] = {
            "mean_ba": float(np.mean(bas)),
            "std_ba": float(np.std(bas, ddof=1)),
            "fold_bas": bas
        }
        print(f"\n  {session_name} aggregate BA: {np.mean(bas):.4f} ± {np.std(bas, ddof=1):.4f}")
        
        results[session_name] = session_results
    
    return results


# ============================================================
# Source model: Matched preprocessing for 2b -> pilot transfer
# ============================================================

def train_source_model_matched(
    data_dir: Path,
    fs: int = 128,
    bands: List[Tuple[float, float]] = None,
    n_csp_components: int = 4,
    csp_reg: float = 1e-2,
    lda_shrinkage: str = "auto",
    use_band_selection: bool = True,
    n_bands_to_select: int = 5,
    seed: int = 42
) -> FBCSP:
    """
    Train source model on all BCIC IV-2b sessions with same preprocessing as pilot.
    """
    if bands is None:
        bands = DEFAULT_BANDS
    
    print("\n=== Training Source Model (all 2b subjects, all T sessions) ===")
    X, y, subj = carrega_bci2b(data_dir, fs=fs, l_freq=4.0, h_freq=40.0)
    
    print(f"Total trials: {len(X)}, Subjects: {np.unique(subj)}")
    print(f"Class balance: {np.bincount(y)}")
    print(f"Data range: [{X.min():.2f}, {X.max():.2f}], mean={X.mean():.4f}, std={X.std():.4f}")
    
    model = FBCSP(
        bands=bands,
        fs=fs,
        n_csp_components=n_csp_components,
        csp_reg=csp_reg,
        lda_solver="lsqr",
        lda_shrinkage=lda_shrinkage,
        log_var_norm=True,
        select_bands=use_band_selection,
        n_bands_to_select=n_bands_to_select,
        cv_folds=3,
        random_state=seed
    )
    model.fit(X, y)
    
    if model.selected_band_indices_ is not None:
        print(f"Selected bands: {[bands[i] for i in model.selected_band_indices_]}")
    
    return model


def run_source_only_matched(
    source_model: FBCSP,
    X_test: np.ndarray,
    y_test: np.ndarray,
    groups_test: np.ndarray,
    seed: int = 42
) -> Dict:
    """
    Run source-only evaluation with matched preprocessing.
    """
    print(f"  Source-only (matched)...")
    y_pred = source_model.predict(X_test)
    metrics = compute_trial_metrics(y_test, y_pred, groups_test, seed=seed)
    
    print(f"    Trial BA: {metrics['ba']:.4f} (CI: [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}])")
    print(f"    CM: {metrics['cm']}")
    
    # Check if predicting single class
    unique_pred = np.unique(y_pred)
    if len(unique_pred) == 1:
        print(f"    WARNING: Predicts only class {unique_pred[0]}!")
    
    return {
        "ba": metrics["ba"],
        "ci_lower": metrics["ci_lower"],
        "ci_upper": metrics["ci_upper"],
        "cm": metrics["cm"],
        "n_test_trials": metrics["n_trials"],
        "trial_true": metrics["trial_true"],
        "trial_pred": metrics["trial_pred"],
        "predicted_classes": unique_pred.tolist()
    }


# ============================================================
# Main
# ============================================================

def save_results(results: Dict, output_path: Path):
    """Save results to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def convert(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        else:
            return obj
    
    results_converted = convert(results)
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results_converted, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_path}")


def generate_markdown_report(results: Dict, output_path: Path):
    """Generate markdown report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# FBCSP+LDA Benchmark Report\n\n")
        f.write(f"**Date**: 2026-11-23\n\n")
        
        # Configuration
        if "bci2b" in results and "config" in results["bci2b"]:
            cfg = results["bci2b"]["config"]
            f.write("## Configuration\n\n")
            f.write(f"- Sampling frequency: {cfg['fs']} Hz\n")
            f.write(f"- Frequency bands: {cfg['bands']}\n")
            f.write(f"- CSP components per class: {cfg['n_csp_components']}\n")
            f.write(f"- CSP regularization: {cfg['csp_reg']}\n")
            f.write(f"- LDA shrinkage: {cfg['lda_shrinkage']}\n")
            f.write(f"- Band selection: {cfg.get('use_band_selection', False)}\n")
            f.write(f"- Bands to select: {cfg.get('n_bands_to_select', 'all')}\n")
            f.write(f"- Random seed: {cfg['seed']}\n\n")
        
        # BCIC IV-2b Results
        if "bci2b" in results:
            f.write("## BCIC IV-2b Within-Subject Cross-Session Results\n\n")
            
            f.write("| Subject | Mean BA | Std BA | Session 1 | Session 2 | Session 3 |\n")
            f.write("|---------|---------|--------|-----------|-----------|-----------|\n")
            
            for subj in results["bci2b"]["subjects"]:
                sess_bas = subj["session_bas"]
                f.write(f"| {subj['subject']} | {subj['mean_ba']:.4f} | {subj['std_ba']:.4f} | "
                        f"{sess_bas[0]:.4f} | {sess_bas[1]:.4f} | {sess_bas[2]:.4f} |\n")
            
            agg = results["bci2b"]["aggregate"]
            f.write(f"\n**Aggregate**: Mean BA = {agg['mean_ba']:.4f} ± {agg['std_ba']:.4f} "
                    f"(95% CI: [{agg['ci_lower']:.4f}, {agg['ci_upper']:.4f}]), "
                    f"N = {agg['n_subjects']} subjects\n\n")
            
            target_met = "✅" if agg['mean_ba'] >= 0.70 else "❌"
            f.write(f"Target (Mean BA ≥ 0.70): {target_met}\n\n")
        
        # Pilot Combined Results
        if "pilot_combined" in results:
            f.write("## Pilot Results (Combined s01+s02, 120 trials, Canonical Folds)\n\n")
            
            pilot = results["pilot_combined"]
            
            # Target-only
            if "target_only_aggregate" in pilot:
                agg = pilot["target_only_aggregate"]
                f.write(f"**Target-only FBCSP**: Mean Trial BA = {agg['mean_ba']:.4f} ± {agg['std_ba']:.4f}\n\n")
                f.write("| Fold | Trial BA | 95% CI | Test Trials | CM |\n")
                f.write("|------|----------|--------|-------------|----|\n")
                for fold_res in pilot["target_only"]:
                    cm_str = f"[[{fold_res['cm'][0][0]},{fold_res['cm'][0][1]}],[{fold_res['cm'][1][0]},{fold_res['cm'][1][1]}]]"
                    f.write(f"| {fold_res['fold']} | {fold_res['ba']:.4f} | "
                            f"[{fold_res['ci_lower']:.4f}, {fold_res['ci_upper']:.4f}] | "
                            f"{fold_res['n_test_trials']} | {cm_str} |\n")
                f.write("\n")
            
            # Permutation tests
            if "permutation_tests" in pilot:
                f.write("**Permutation Tests (1000 permutations, trial-level, full re-fit)**\n\n")
                f.write("| Fold | Original BA | Null Mean | Null Std | p-value |\n")
                f.write("|------|-------------|-----------|----------|---------|\n")
                for perm in pilot["permutation_tests"]:
                    f.write(f"| {perm['fold']} | {perm['original_ba']:.4f} | "
                            f"{perm['perm_mean']:.4f} | {perm['perm_std']:.4f} | {perm['p_value']:.4f} |\n")
                f.write("\n")
            
            # Simple baselines
            if "simple_baselines" in pilot:
                f.write("**Simple Feature Baselines (Variance/Bandpower + LDA)**\n\n")
                f.write("| Fold | Feature | Window BA | Trial BA | 95% CI |\n")
                f.write("|------|---------|-----------|----------|--------|\n")
                for fold_base in pilot["simple_baselines"]:
                    fold = fold_base["fold"]
                    for name, vals in fold_base.items():
                        if name != "fold":
                            ci_str = f"[{vals['ci_lower']:.4f}, {vals['ci_upper']:.4f}]"
                            f.write(f"| {fold} | {name} | {vals['window_ba']:.4f} | {vals['trial_ba']:.4f} | {ci_str} |\n")
                f.write("\n")
            
            # Artifact check
            if "artifact_check" in pilot:
                art = pilot["artifact_check"]
                f.write("**Artifact Check (Combined)**\n\n")
                f.write(f"- EMG proxy (20-50 Hz): class 0 mean={art['emg_power']['class_0_mean']:.6f}, "
                        f"class 1 mean={art['emg_power']['class_1_mean']:.6f}, "
                        f"p={art['emg_power']['ttest_p']:.4f}\n")
                f.write(f"- Drift (0.1-1 Hz): class 0 mean={art['drift_power']['class_0_mean']:.6f}, "
                        f"class 1 mean={art['drift_power']['class_1_mean']:.6f}, "
                        f"p={art['drift_power']['ttest_p']:.4f}\n")
                f.write(f"- Significant channel power differences: "
                        f"{sum(1 for c in art['channel_power_ttests'] if c['p'] < 0.05)} channels (p<0.05)\n\n")
        
        # Pilot Separate Results
        if "pilot_separate" in results:
            f.write("## Pilot Results (Separate s01/s02, 5-fold CV each)\n\n")
            
            for session_name in ["s01", "s02"]:
                if session_name not in results["pilot_separate"]:
                    continue
                sess = results["pilot_separate"][session_name]
                
                f.write(f"### Session {session_name}\n\n")
                
                if "target_only_aggregate" in sess:
                    agg = sess["target_only_aggregate"]
                    f.write(f"**Target-only FBCSP**: Mean Trial BA = {agg['mean_ba']:.4f} ± {agg['std_ba']:.4f}\n\n")
                    f.write("| Fold | Trial BA | 95% CI | Test Trials | CM |\n")
                    f.write("|------|----------|--------|-------------|----|\n")
                    for fold_res in sess["target_only"]:
                        cm_str = f"[[{fold_res['cm'][0][0]},{fold_res['cm'][0][1]}],[{fold_res['cm'][1][0]},{fold_res['cm'][1][1]}]]"
                        f.write(f"| {fold_res['fold']} | {fold_res['ba']:.4f} | "
                                f"[{fold_res['ci_lower']:.4f}, {fold_res['ci_upper']:.4f}] | "
                                f"{fold_res['n_test_trials']} | {cm_str} |\n")
                    f.write("\n")
                
                if "permutation_tests" in sess:
                    f.write("**Permutation Tests (500 permutations, trial-level, full re-fit)**\n\n")
                    f.write("| Fold | Original BA | Null Mean | Null Std | p-value |\n")
                    f.write("|------|-------------|-----------|----------|---------|\n")
                    for perm in sess["permutation_tests"]:
                        f.write(f"| {perm['fold']} | {perm['original_ba']:.4f} | "
                                f"{perm['perm_mean']:.4f} | {perm['perm_std']:.4f} | {perm['p_value']:.4f} |\n")
                    f.write("\n")
                
                if "simple_baselines" in sess:
                    f.write("**Simple Feature Baselines**\n\n")
                    f.write("| Fold | Feature | Window BA | Trial BA |\n")
                    f.write("|------|---------|-----------|----------|\n")
                    for fold_base in sess["simple_baselines"]:
                        fold = fold_base["fold"]
                        for name, vals in fold_base.items():
                            if name != "fold":
                                f.write(f"| {fold} | {name} | {vals['window_ba']:.4f} | {vals['trial_ba']:.4f} |\n")
                    f.write("\n")
                
                if "artifact_check" in sess:
                    art = sess["artifact_check"]
                    f.write(f"**Artifact Check ({session_name})**\n\n")
                    f.write(f"- EMG proxy (20-50 Hz): class 0 mean={art['emg_power']['class_0_mean']:.6f}, "
                            f"class 1 mean={art['emg_power']['class_1_mean']:.6f}, "
                            f"p={art['emg_power']['ttest_p']:.4f}\n")
                    f.write(f"- Drift (0.1-1 Hz): class 0 mean={art['drift_power']['class_0_mean']:.6f}, "
                            f"class 1 mean={art['drift_power']['class_1_mean']:.6f}, "
                            f"p={art['drift_power']['ttest_p']:.4f}\n\n")
        
        # Source-only
        if "source_only" in results:
            f.write("## Source-Only (Frozen 2b Model on Pilot)\n\n")
            
            src = results["source_only"]
            if "combined" in src:
                f.write("### Combined s01+s02 (Canonical Folds)\n\n")
                f.write("| Fold | Trial BA | 95% CI | Test Trials | CM | Predicted Classes |\n")
                f.write("|------|----------|--------|-------------|----|-------------------|\n")
                for fold_res in src["combined"]:
                    cm_str = f"[[{fold_res['cm'][0][0]},{fold_res['cm'][0][1]}],[{fold_res['cm'][1][0]},{fold_res['cm'][1][1]}]]"
                    pred_str = str(fold_res.get('predicted_classes', 'N/A'))
                    f.write(f"| {fold_res['fold']} | {fold_res['ba']:.4f} | "
                            f"[{fold_res['ci_lower']:.4f}, {fold_res['ci_upper']:.4f}] | "
                            f"{fold_res['n_test_trials']} | {cm_str} | {pred_str} |\n")
                f.write("\n")
            
            for session_name in ["s01", "s02"]:
                if session_name in src:
                    f.write(f"### Session {session_name} (Separate 5-fold)\n\n")
                    f.write("| Fold | Trial BA | 95% CI | Test Trials | CM | Predicted Classes |\n")
                    f.write("|------|----------|--------|-------------|----|-------------------|\n")
                    for fold_res in src[session_name]:
                        cm_str = f"[[{fold_res['cm'][0][0]},{fold_res['cm'][0][1]}],[{fold_res['cm'][1][0]},{fold_res['cm'][1][1]}]]"
                        pred_str = str(fold_res.get('predicted_classes', 'N/A'))
                        f.write(f"| {fold_res['fold']} | {fold_res['ba']:.4f} | "
                                f"[{fold_res['ci_lower']:.4f}, {fold_res['ci_upper']:.4f}] | "
                                f"{fold_res['n_test_trials']} | {cm_str} | {pred_str} |\n")
                    f.write("\n")
        
        # Limitations
        f.write("## Limitations\n\n")
        f.write("1. **BCIC 2b target may not be met**: Depends on internal CV tuning results.\n")
        f.write("2. **Source-only transfer**: Frozen 2b model tested with matched preprocessing on pilot.\n")
        f.write("3. **Small pilot sample**: 120 trials total (60 per session), wide bootstrap CIs.\n")
        f.write("4. **No fine-tuning**: Only target-only and source-only evaluated.\n")
        f.write("5. **Internal CV for band selection**: Uses training data only, no test leakage.\n")
        f.write("6. **Domain shift**: 2b (cued MI, 250Hz→128Hz) vs pilot (self-paced ME/MI, 500Hz→128Hz).\n")
        f.write("7. **Artifact investigation**: EMG/drift correlation checked but no rejection applied.\n")
        f.write("8. **Permutation test**: 1000 permutations (combined) / 500 (separate) with full re-fit.\n")


def main():
    parser = argparse.ArgumentParser(description="FBCSP+LDA Benchmark")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/Datasets/BCICIV_2b_gdf"),
                        help="BCIC IV-2b data directory")
    parser.add_argument("--folds-path", type=Path, default=Path("docs/validation/folds_piloto_groupkf.json"),
                        help="Pilot folds JSON path")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eeg/fbcsp"),
                        help="Output directory")
    parser.add_argument("--fs", type=int, default=128, help="Sampling frequency")
    parser.add_argument("--n-csp", type=int, default=4, help="CSP components per class")
    parser.add_argument("--csp-reg", type=float, default=1e-2, help="CSP regularization")
    parser.add_argument("--lda-shrinkage", type=str, default="auto", help="LDA shrinkage (auto/float/none)")
    parser.add_argument("--use-band-selection", action="store_true", default=True, help="Use internal CV for band selection")
    parser.add_argument("--no-band-selection", dest="use_band_selection", action="store_false", help="Disable band selection")
    parser.add_argument("--n-bands-select", type=int, default=5, help="Number of bands to select")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--skip-2b", action="store_true", help="Skip BCIC IV-2b experiments")
    parser.add_argument("--skip-pilot", action="store_true", help="Skip pilot experiments")
    parser.add_argument("--n-perm", type=int, default=1000, help="Permutation test iterations (combined)")
    parser.add_argument("--n-perm-separate", type=int, default=500, help="Permutation test iterations (separate sessions)")
    
    args = parser.parse_args()
    
    np.random.seed(args.seed)
    
    # Handle lda_shrinkage
    lda_shrinkage = None if args.lda_shrinkage.lower() == "none" else args.lda_shrinkage
    
    # Output paths
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_json = output_dir / "results.json"
    results_md = output_dir / "FBCSP_20261123.md"
    
    all_results = {}
    
    # Run BCIC IV-2b experiments
    if not args.skip_2b:
        print("=" * 60)
        print("BCIC IV-2b Within-Subject Cross-Session Validation")
        print("=" * 60)
        bci2b_results = run_bci2b_cross_session(
            args.data_dir,
            fs=args.fs,
            n_csp_components=args.n_csp,
            csp_reg=args.csp_reg,
            lda_shrinkage=lda_shrinkage,
            use_band_selection=args.use_band_selection,
            n_bands_to_select=args.n_bands_select,
            seed=args.seed
        )
        all_results["bci2b"] = bci2b_results
    
    # Train source model with matched preprocessing
    source_model = None
    if not args.skip_pilot:
        source_model = train_source_model_matched(
            args.data_dir,
            fs=args.fs,
            n_csp_components=args.n_csp,
            csp_reg=args.csp_reg,
            lda_shrinkage=lda_shrinkage,
            use_band_selection=args.use_band_selection,
            n_bands_to_select=args.n_bands_select,
            seed=args.seed
        )
    
    # Run pilot experiments - COMBINED
    if not args.skip_pilot:
        print("\n" + "=" * 60)
        print("Pilot Experiments: Combined s01+s02 (Canonical Folds)")
        print("=" * 60)
        pilot_combined = run_pilot_combined(
            PILOT_SESSIONS,
            args.folds_path,
            fs=args.fs,
            n_csp_components=args.n_csp,
            csp_reg=args.csp_reg,
            lda_shrinkage=lda_shrinkage,
            use_band_selection=args.use_band_selection,
            n_bands_to_select=args.n_bands_select,
            seed=args.seed,
            n_permutations=args.n_perm
        )
        all_results["pilot_combined"] = pilot_combined
        
        # Run pilot experiments - SEPARATE
        print("\n" + "=" * 60)
        print("Pilot Experiments: Separate s01/s02 (5-fold CV each)")
        print("=" * 60)
        pilot_separate = run_pilot_separate(
            PILOT_SESSIONS,
            fs=args.fs,
            n_csp_components=args.n_csp,
            csp_reg=args.csp_reg,
            lda_shrinkage=lda_shrinkage,
            use_band_selection=args.use_band_selection,
            n_bands_to_select=args.n_bands_select,
            seed=args.seed,
            n_permutations=args.n_perm_separate
        )
        all_results["pilot_separate"] = pilot_separate
        
        # Source-only evaluation with matched preprocessing
        print("\n" + "=" * 60)
        print("Source-Only Evaluation (Matched Preprocessing)")
        print("=" * 60)
        source_results = {}
        
        # Load combined pilot data for source-only
        X_combined, y_combined, groups_combined, trial_y_combined = load_pilot_combined(PILOT_SESSIONS, fs=args.fs)
        folds_data = load_folds_piloto(args.folds_path)
        folds = folds_data["folds"]
        
        source_combined = []
        for fold_info in folds:
            fold = fold_info["fold"]
            test_trials = fold_info["test_trials"]
            
            test_mask = np.isin(groups_combined, test_trials)
            X_test = X_combined[test_mask]
            y_test = y_combined[test_mask]
            groups_test = groups_combined[test_mask]
            
            fold_res = run_source_only_matched(source_model, X_test, y_test, groups_test, seed=args.seed)
            fold_res["fold"] = fold
            source_combined.append(fold_res)
        
        source_results["combined"] = source_combined
        
        # Source-only on separate sessions
        for session_name in ["s01", "s02"]:
            X_sess, y_sess, groups_sess, trial_y_sess = load_pilot_session(PILOT_SESSIONS[session_name], fs=args.fs)
            n_trials = len(trial_y_sess)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
            
            source_separate = []
            for fold_idx, (train_trial_idx, test_trial_idx) in enumerate(skf.split(np.arange(n_trials), trial_y_sess)):
                test_trials = test_trial_idx.tolist()
                test_mask = np.isin(groups_sess, test_trials)
                X_test = X_sess[test_mask]
                y_test = y_sess[test_mask]
                groups_test = groups_sess[test_mask]
                
                fold_res = run_source_only_matched(source_model, X_test, y_test, groups_test, seed=args.seed)
                fold_res["fold"] = fold_idx + 1
                source_separate.append(fold_res)
            
            source_results[session_name] = source_separate
        
        all_results["source_only"] = source_results
    
    # Save results
    save_results(all_results, results_json)
    generate_markdown_report(all_results, results_md)
    
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Results: {results_json}")
    print(f"Report:  {results_md}")


if __name__ == "__main__":
    main()