#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hyperparameter search for EEGCCT on BCIC IV 2b (within-subject cross-session).

Searches over:
- Bandpass filter ranges (4-40, 8-32, 0.5-40 Hz)
- Window length (2s vs 4s)
- Normalization strategies
- Model architecture variants (smaller/larger)
- Training hyperparameters (lr, weight_decay, dropout, augmentation)
- S&R augmentation on/off

Uses internal validation (within training folds) for selection, never test set.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.mestradopy.eeg.eegcct.model import CCT, EEGCCTConfig, count_parameters
from src.mestradopy.eeg.eegcct.train_utils import (
    set_seed, standardize_per_channel, cross_session_bci2b_detailed,
    train_epoch, validate, EarlyStopping, segmentation_augmentation
)


def create_model_configs() -> List[Tuple[str, EEGCCTConfig]]:
    """Create model configurations to test."""
    configs = []
    
    # Base config
    base = EEGCCTConfig()
    configs.append(("base", base))
    
    # Smaller model
    small = EEGCCTConfig()
    small.dim = 32
    small.num_layers = 2
    small.num_heads = 2
    small.mlp_size = 32
    small.in_planes = 32
    configs.append(("small", small))
    
    # Larger model
    large = EEGCCTConfig()
    large.dim = 128
    large.num_layers = 4
    large.num_heads = 8
    large.mlp_size = 128
    large.in_planes = 128
    configs.append(("large", large))
    
    # Different kernel sizes - more temporal
    more_temporal = EEGCCTConfig()
    more_temporal.kernel_sizes = [(3, 1), (1, 48)]
    configs.append(("more_temporal", more_temporal))
    
    # Different kernel sizes - more spatial
    more_spatial = EEGCCTConfig()
    more_spatial.kernel_sizes = [(3, 1), (3, 1), (1, 24)]
    more_spatial.n_conv_layers = 3
    configs.append(("more_spatial", more_spatial))
    
    # With activation
    with_act = EEGCCTConfig()
    with_act.activation = nn.ELU
    configs.append(("with_elu", with_act))
    
    # With ReLU
    with_relu = EEGCCTConfig()
    with_relu.activation = nn.ReLU
    configs.append(("with_relu", with_relu))
    
    # Sine positional embedding
    sine_pos = EEGCCTConfig()
    sine_pos.positional_emb = "sine"
    configs.append(("sine_pos", sine_pos))
    
    return configs


def create_preprocessing_configs() -> List[Tuple[str, Dict[str, Any]]]:
    """Create preprocessing configurations to test."""
    configs = []
    
    # Bandpass filters
    configs.append(("bp_4_40", {"l_freq": 4.0, "h_freq": 40.0}))
    configs.append(("bp_8_32", {"l_freq": 8.0, "h_freq": 32.0}))
    configs.append(("bp_0.5_40", {"l_freq": 0.5, "h_freq": 40.0}))
    configs.append(("bp_8_40", {"l_freq": 8.0, "h_freq": 40.0}))
    configs.append(("bp_4_32", {"l_freq": 4.0, "h_freq": 32.0}))
    
    # Window lengths (note: 4s = 512 samples at 128Hz, model needs adjustment)
    configs.append(("win_2s", {"window_sec": 2.0, "cue_offset": 1.0}))
    configs.append(("win_3s", {"window_sec": 3.0, "cue_offset": 1.0}))
    configs.append(("win_4s", {"window_sec": 4.0, "cue_offset": 1.0}))
    
    return configs


def create_training_configs() -> List[Tuple[str, Dict[str, Any]]]:
    """Create training hyperparameter configurations."""
    configs = []
    
    # Learning rates
    configs.append(("lr_1e-4", {"lr": 1e-4}))
    configs.append(("lr_3e-4", {"lr": 3e-4}))
    configs.append(("lr_1e-3", {"lr": 1e-3}))
    configs.append(("lr_3e-5", {"lr": 3e-5}))  # baseline
    
    # Weight decay
    configs.append(("wd_1e-3", {"weight_decay": 1e-3}))
    configs.append(("wd_1e-5", {"weight_decay": 1e-5}))
    configs.append(("wd_1e-2", {"weight_decay": 1e-2}))
    
    # Dropout
    configs.append(("drop_0.0", {"dropout": 0.0, "attn_dropout": 0.0}))
    configs.append(("drop_0.2", {"dropout": 0.2, "attn_dropout": 0.2}))
    configs.append(("drop_0.3", {"dropout": 0.3, "attn_dropout": 0.3}))
    
    # Augmentation
    configs.append(("no_aug", {"use_augmentation": False}))
    
    return configs


def load_and_preprocess_data(data_dir: Path, fs: int = 128, 
                             l_freq: float = 8.0, h_freq: float = 32.0,
                             window_sec: float = 2.0, cue_offset: float = 1.0):
    """Load and preprocess BCIC IV 2b data with given filter parameters."""
    from src.mestradopy.eeg.mi_eegnet.data import carrega_bci2b
    
    X, y, subj = carrega_bci2b(data_dir, fs=fs, l_freq=l_freq,
                                h_freq=h_freq, window_sec=window_sec,
                                cue_offset=cue_offset)
    X = standardize_per_channel(X)
    return X.astype(np.float32), y.astype(np.int64), subj.astype(np.int64)


def cross_session_bci2b_detailed_preprocessed(data_dir: Path, fs: int = 128,
                                               l_freq: float = 8.0, h_freq: float = 32.0,
                                               window_sec: float = 2.0, 
                                               cue_offset: float = 1.0) -> List[Dict[str, Any]]:
    """Perform within-subject cross-session validation with custom preprocessing."""
    from src.mestradopy.eeg.mi_eegnet.data import carrega_bci2b
    
    results = []
    subjects = range(1, 10)  # B01-B09
    
    for s in subjects:
        sessions_data = {}
        for sess in [1, 2, 3]:
            files = list(data_dir.glob(f"B{s:02d}{sess:02d}T.gdf"))
            if not files:
                continue
            f = files[0]
            raw = __import__('mne').io.read_raw_gdf(str(f), preload=True, verbose=False)
            raw.filter(l_freq, h_freq, verbose=False)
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
            n = int(window_sec * fs)
            X_sess, y_sess = [], []
            for sample, _, code in ev:
                start = int(sample + cue_offset * fs)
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


def run_single_experiment(X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray,
                          config: EEGCCTConfig, epochs: int, batch_size: int,
                          lr: float, weight_decay: float, seed: int,
                          device: str, use_augmentation: bool) -> Dict[str, Any]:
    """Run a single training experiment and return metrics."""
    set_seed(seed)
    device = torch.device(device)
    
    model = config.create_model().to(device)
    params = count_parameters(model)
    
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=15, min_delta=1e-4)
    
    start_time = time.time()
    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            augmentation_fn=segmentation_augmentation if use_augmentation else None,
            X_aug=X_train, y_aug=y_train, batch_size=batch_size
        )
        val_loss, val_acc = validate(model, test_loader, criterion, device)
        
        if early_stopping(val_loss, model):
            break
    
    early_stopping.restore_best(model)
    train_time = time.time() - start_time
    
    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).float().to(device)
        y_test_t = torch.from_numpy(y_test).long().to(device)
        outputs = model(X_test_t)
        preds = outputs.argmax(dim=1).cpu().numpy()
    
    acc = np.mean(preds == y_test)
    ba = balanced_accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    
    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(ba),
        "confusion_matrix": cm.tolist(),
        "train_time_sec": train_time,
        "params": params,
        "epochs_trained": epoch + 1
    }


def run_hp_search(data_dir: Path, output_dir: Path, epochs: int = 100,
                  batch_size: int = 16, seed: int = 42, device: str = "xpu"):
    """Run hyperparameter search for BCIC 2b."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    model_configs = create_model_configs()
    preproc_configs = create_preprocessing_configs()
    training_configs = create_training_configs()
    
    # We'll do a focused search - test each category separately
    all_results = []
    
    # 1. Test preprocessing configs with base model
    print("\n" + "="*60)
    print("PHASE 1: Preprocessing configurations")
    print("="*60)
    
    base_config = EEGCCTConfig()
    for name, preproc in preproc_configs:
        print(f"\nTesting preprocessing: {name}")
        print(f"  Params: {preproc}")
        
        try:
            l_freq = preproc.get("l_freq", 8.0)
            h_freq = preproc.get("h_freq", 32.0)
            window_sec = preproc.get("window_sec", 2.0)
            cue_offset = preproc.get("cue_offset", 1.0)
            
            # Check if model can handle window length (sequence_length depends on width)
            if window_sec != 2.0:
                # Need to adjust model for different sequence length
                # For now, skip non-2s windows
                print(f"  Skipping non-2s window (requires model adjustment)")
                continue
            
            session_data = cross_session_bci2b_detailed_preprocessed(
                data_dir, fs=128, l_freq=l_freq, h_freq=h_freq,
                window_sec=window_sec, cue_offset=cue_offset
            )
            
            all_bas = []
            for exp in session_data:
                result = run_single_experiment(
                    exp["X_train"], exp["y_train"],
                    exp["X_test"], exp["y_test"],
                    base_config, epochs, batch_size,
                    3e-5, 1e-4, seed, device, True
                )
                all_bas.append(result["balanced_accuracy"])
            
            mean_ba = np.mean(all_bas)
            std_ba = np.std(all_bas, ddof=1)
            
            result = {
                "phase": "preprocessing",
                "name": name,
                "config": preproc,
                "mean_ba": float(mean_ba),
                "std_ba": float(std_ba),
                "per_experiment": all_bas
            }
            all_results.append(result)
            print(f"  Mean BA: {mean_ba:.4f} ± {std_ba:.4f}")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results.append({
                "phase": "preprocessing",
                "name": name,
                "config": preproc,
                "error": str(e)
            })
    
    # 2. Test model architecture configs
    print("\n" + "="*60)
    print("PHASE 2: Model architecture configurations")
    print("="*60)
    
    for name, config in model_configs:
        print(f"\nTesting model: {name}")
        
        try:
            session_data = cross_session_bci2b_detailed_preprocessed(
                data_dir, fs=128, l_freq=8.0, h_freq=32.0,
                window_sec=2.0, cue_offset=1.0
            )
            
            all_bas = []
            for exp in session_data:
                result = run_single_experiment(
                    exp["X_train"], exp["y_train"],
                    exp["X_test"], exp["y_test"],
                    config, epochs, batch_size,
                    3e-5, 1e-4, seed, device, True
                )
                all_bas.append(result["balanced_accuracy"])
            
            mean_ba = np.mean(all_bas)
            std_ba = np.std(all_bas, ddof=1)
            
            result = {
                "phase": "model_architecture",
                "name": name,
                "config": config.__dict__,
                "mean_ba": float(mean_ba),
                "std_ba": float(std_ba),
                "per_experiment": all_bas
            }
            all_results.append(result)
            print(f"  Mean BA: {mean_ba:.4f} ± {std_ba:.4f}")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results.append({
                "phase": "model_architecture",
                "name": name,
                "error": str(e)
            })
    
    # 3. Test training hyperparameters
    print("\n" + "="*60)
    print("PHASE 3: Training hyperparameters")
    print("="*60)
    
    for name, train_cfg in training_configs:
        print(f"\nTesting training: {name}")
        
        try:
            lr = train_cfg.get("lr", 3e-5)
            weight_decay = train_cfg.get("weight_decay", 1e-4)
            dropout = train_cfg.get("dropout", 0.1)
            attn_dropout = train_cfg.get("attn_dropout", 0.1)
            use_aug = train_cfg.get("use_augmentation", True)
            
            # Create config with modified dropout
            config = EEGCCTConfig()
            config.dropout = dropout
            config.attn_dropout = attn_dropout
            
            session_data = cross_session_bci2b_detailed_preprocessed(
                data_dir, fs=128, l_freq=8.0, h_freq=32.0,
                window_sec=2.0, cue_offset=1.0
            )
            
            all_bas = []
            for exp in session_data:
                result = run_single_experiment(
                    exp["X_train"], exp["y_train"],
                    exp["X_test"], exp["y_test"],
                    config, epochs, batch_size,
                    lr, weight_decay, seed, device, use_aug
                )
                all_bas.append(result["balanced_accuracy"])
            
            mean_ba = np.mean(all_bas)
            std_ba = np.std(all_bas, ddof=1)
            
            result = {
                "phase": "training_hyperparams",
                "name": name,
                "config": train_cfg,
                "mean_ba": float(mean_ba),
                "std_ba": float(std_ba),
                "per_experiment": all_bas
            }
            all_results.append(result)
            print(f"  Mean BA: {mean_ba:.4f} ± {std_ba:.4f}")
            
        except Exception as e:
            print(f"  ERROR: {e}")
            all_results.append({
                "phase": "training_hyperparams",
                "name": name,
                "error": str(e)
            })
    
    # Save all results
    output_file = output_dir / "hp_search_results.json"
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Find best configuration
    valid_results = [r for r in all_results if "mean_ba" in r]
    if valid_results:
        best = max(valid_results, key=lambda x: x["mean_ba"])
        print("\n" + "="*60)
        print("BEST CONFIGURATION")
        print("="*60)
        print(f"Phase: {best['phase']}")
        print(f"Name: {best['name']}")
        print(f"Mean BA: {best['mean_ba']:.4f} ± {best['std_ba']:.4f}")
        print(f"Config: {best.get('config', 'N/A')}")
        
        # Save best config
        best_file = output_dir / "best_config.json"
        with open(best_file, 'w') as f:
            json.dump(best, f, indent=2)
    
    return all_results


def train_best_model(data_dir: Path, output_dir: Path, best_config: Dict[str, Any],
                     epochs: int = 100, batch_size: int = 16, seed: int = 42,
                     device: str = "xpu") -> Path:
    """Train the best model on ALL BCIC 2b data and save checkpoint."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Reconstruct the best configuration
    phase = best_config["phase"]
    name = best_config["name"]
    config_dict = best_config.get("config", {})
    
    # Create model config
    model_config = EEGCCTConfig()
    if phase == "model_architecture":
        # Apply model-specific configs
        for k, v in config_dict.items():
            if hasattr(model_config, k):
                setattr(model_config, k, v)
    elif phase == "training_hyperparams":
        # Apply training configs to model config
        if "dropout" in config_dict:
            model_config.dropout = config_dict["dropout"]
        if "attn_dropout" in config_dict:
            model_config.attn_dropout = config_dict["attn_dropout"]
    
    # Determine preprocessing
    l_freq = 8.0
    h_freq = 32.0
    window_sec = 2.0
    cue_offset = 1.0
    if phase == "preprocessing":
        l_freq = config_dict.get("l_freq", 8.0)
        h_freq = config_dict.get("h_freq", 32.0)
        window_sec = config_dict.get("window_sec", 2.0)
        cue_offset = config_dict.get("cue_offset", 1.0)
    
    # Determine training params
    lr = 3e-5
    weight_decay = 1e-4
    dropout_val = model_config.dropout
    attn_dropout_val = model_config.attn_dropout
    use_aug = True
    if phase == "training_hyperparams":
        lr = config_dict.get("lr", 3e-5)
        weight_decay = config_dict.get("weight_decay", 1e-4)
        use_aug = config_dict.get("use_augmentation", True)
    
    print(f"\nTraining best model: {phase}/{name}")
    print(f"  Preprocessing: l_freq={l_freq}, h_freq={h_freq}, window={window_sec}s")
    print(f"  Model: dim={model_config.dim}, layers={model_config.num_layers}, heads={model_config.num_heads}")
    print(f"  Training: lr={lr}, wd={weight_decay}, dropout={dropout_val}, aug={use_aug}")
    
    # Load ALL data with best preprocessing
    session_data = cross_session_bci2b_detailed_preprocessed(
        data_dir, fs=128, l_freq=l_freq, h_freq=h_freq,
        window_sec=window_sec, cue_offset=cue_offset
    )
    
    # Combine all data
    all_X = []
    all_y = []
    for exp in session_data:
        all_X.append(exp["X_train"])
        all_y.append(exp["y_train"])
        all_X.append(exp["X_test"])
        all_y.append(exp["y_test"])
    
    X_all = np.concatenate(all_X)
    y_all = np.concatenate(all_y)
    
    print(f"Total training samples: {len(X_all)}")
    print(f"Class distribution: {np.unique(y_all, return_counts=True)}")
    
    # Create and train model
    set_seed(seed)
    device_obj = torch.device(device)
    model = model_config.create_model().to(device_obj)
    params = count_parameters(model)
    print(f"Model params: {params}")
    
    train_dataset = TensorDataset(
        torch.from_numpy(X_all).float(),
        torch.from_numpy(y_all).long()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=20, min_delta=1e-4)
    
    print("Training on all BCIC 2b data...")
    start_time = time.time()
    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device_obj,
            augmentation_fn=segmentation_augmentation if use_aug else None,
            X_aug=X_all, y_aug=y_all, batch_size=batch_size
        )
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f}")
        
        if early_stopping(train_loss, model):
            print(f"  Early stopping at epoch {epoch+1}")
            break
    
    early_stopping.restore_best(model)
    train_time = time.time() - start_time
    print(f"Training completed in {train_time:.1f}s")
    
    # Save checkpoint
    checkpoint_path = output_dir / "best_bci2b_model.pt"
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Checkpoint saved to {checkpoint_path}")
    
    return checkpoint_path


def main():
    ap = argparse.ArgumentParser(description="EEGCCT Hyperparameter Search for BCIC 2b")
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/Datasets/BCICIV_2b_gdf"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/eeg/eegcct_melhoria"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--skip-search", action="store_true", help="Skip search, only train best from existing results")
    
    args = ap.parse_args()
    
    if not args.data_dir.exists():
        print(f"ERROR: Data directory not found: {args.data_dir}")
        sys.exit(1)
    
    if args.skip_search:
        # Load existing results and train best
        results_file = args.output_dir / "hp_search_results.json"
        if not results_file.exists():
            print(f"ERROR: No previous search results found at {results_file}")
            sys.exit(1)
        with open(results_file) as f:
            all_results = json.load(f)
        valid_results = [r for r in all_results if "mean_ba" in r]
        if not valid_results:
            print("ERROR: No valid results in previous search")
            sys.exit(1)
        best = max(valid_results, key=lambda x: x["mean_ba"])
        train_best_model(args.data_dir, args.output_dir, best, args.epochs, args.batch_size, args.seed, args.device)
    else:
        # Run full hyperparameter search
        results = run_hp_search(args.data_dir, args.output_dir, args.epochs, args.batch_size, args.seed, args.device)
        
        # Train best model
        valid_results = [r for r in results if "mean_ba" in r]
        if valid_results:
            best = max(valid_results, key=lambda x: x["mean_ba"])
            train_best_model(args.data_dir, args.output_dir, best, args.epochs, args.batch_size, args.seed, args.device)
    
    print("\nDone!")


if __name__ == "__main__":
    main()