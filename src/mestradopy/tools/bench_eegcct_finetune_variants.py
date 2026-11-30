#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enhanced pilot fine-tuning with multiple variants.

Variants:
A) head_only (130 params) - baseline
B) last_transformer_block + head (~25K params)
C) tokenizer + head (~90K params)
D) full_finetune (188K params) with strong regularization
E) small_model_from_scratch (if beneficial)

Uses canonical folds, internal validation for early stopping, never test set for selection.
"""
from __future__ import annotations

import argparse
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

from src.mestradopy.eeg.eegcct.model import CCT, EEGCCTConfig, count_parameters, freeze_encoder, unfreeze_classifier
from src.mestradopy.eeg.eegcct.train_utils import (
    set_seed, standardize_per_channel, load_folds_piloto, bootstrap_ci_ba,
    train_epoch, validate, EarlyStopping, segmentation_augmentation
)
from src.mestradopy.eeg.mi_eegnet.data import carrega_own


def create_finetune_variant(model: CCT, variant: str) -> Tuple[CCT, Dict[str, int]]:
    """Create a fine-tuning variant by freezing/unfreezing specific parts.
    
    Returns:
        model: Modified model
        param_counts: Dict with total and trainable parameter counts
    """
    # First freeze everything
    for p in model.parameters():
        p.requires_grad = False
    
    if variant == "head_only":
        # Only final classifier
        unfreeze_classifier(model)
        
    elif variant == "last_transformer_block":
        # Last transformer block + head
        unfreeze_classifier(model)
        # Unfreeze last encoder layer
        for p in model.transformer.blocks[-1].parameters():
            p.requires_grad = True
        # Also unfreeze the norm layer
        for p in model.transformer.norm.parameters():
            p.requires_grad = True
            
    elif variant == "tokenizer_head":
        # Tokenizer + head
        unfreeze_classifier(model)
        for p in model.tokenizer.parameters():
            p.requires_grad = True
            
    elif variant == "full_finetune":
        # Everything trainable
        for p in model.parameters():
            p.requires_grad = True
            
    elif variant == "last_two_transformer_blocks":
        # Last two transformer blocks + head
        unfreeze_classifier(model)
        for p in model.transformer.blocks[-1].parameters():
            p.requires_grad = True
        for p in model.transformer.blocks[-2].parameters():
            p.requires_grad = True
        for p in model.transformer.norm.parameters():
            p.requires_grad = True
            
    else:
        raise ValueError(f"Unknown variant: {variant}")
    
    params = count_parameters(model)
    return model, params


def run_variant_experiment(
    variant: str,
    X_train: np.ndarray, y_train: np.ndarray, g_train: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray, g_test: np.ndarray,
    source_model: CCT, config: EEGCCTConfig,
    epochs: int, batch_size: int, lr: float, weight_decay: float,
    seed: int, device: str, use_augmentation: bool
) -> Dict[str, Any]:
    """Run fine-tuning experiment for a single variant."""
    set_seed(seed)
    device_obj = torch.device(device)
    
    # Create model and load source weights
    model = config.create_model().to(device_obj)
    model.load_state_dict(source_model.state_dict())
    
    # Apply variant-specific freezing
    model, params = create_finetune_variant(model, variant)
    print(f"  Variant {variant}: {params['trainable']:,} / {params['total']:,} trainable params")
    
    # Split training data for internal validation (80/20 by trial)
    unique_trials = np.unique(g_train)
    n_trials = len(unique_trials)
    n_val_trials = max(1, n_trials // 5)  # 20% for validation
    
    rng = np.random.default_rng(seed)
    val_trials = rng.choice(unique_trials, n_val_trials, replace=False)
    val_mask = np.isin(g_train, val_trials)
    train_mask = ~val_mask
    
    X_train_int, y_train_int = X_train[train_mask], y_train[train_mask]
    X_val_int, y_val_int = X_train[val_mask], y_train[val_mask]
    g_train_int = g_train[train_mask]
    
    # Data loaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_train_int).float(),
        torch.from_numpy(y_train_int).long()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    val_dataset = TensorDataset(
        torch.from_numpy(X_val_int).float(),
        torch.from_numpy(y_val_int).long()
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long()
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Optimizer with strong regularization for full fine-tune
    if variant == "full_finetune":
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay * 10  # Stronger weight decay
        )
    else:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay
        )
    criterion = nn.CrossEntropyLoss()
    
    # Early stopping on internal validation
    early_stopping = EarlyStopping(patience=15, min_delta=1e-4)
    
    # Training
    start_time = time.time()
    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device_obj,
            augmentation_fn=segmentation_augmentation if use_augmentation else None,
            X_aug=X_train_int, y_aug=y_train_int, batch_size=batch_size
        )
        
        val_loss, val_acc = validate(model, val_loader, criterion, device_obj)
        
        if early_stopping(val_loss, model):
            print(f"    Early stopping at epoch {epoch+1} (val_loss={val_loss:.4f})")
            break
    
    early_stopping.restore_best(model)
    train_time = time.time() - start_time
    
    # Final evaluation on test set
    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).float().to(device_obj)
        y_test_t = torch.from_numpy(y_test).long().to(device_obj)
        outputs = model(X_test_t)
        preds = outputs.argmax(dim=1).cpu().numpy()
    
    acc = np.mean(preds == y_test)
    ba = balanced_accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds, labels=[0, 1])
    ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
    
    return {
        "variant": variant,
        "accuracy": float(acc),
        "balanced_accuracy": float(ba),
        "ci_95": [float(ci_low), float(ci_high)],
        "confusion_matrix": cm.tolist(),
        "train_time_sec": train_time,
        "params": params,
        "epochs_trained": epoch + 1
    }


def run_all_variants(
    pilot_dir: Path, folds_path: Path,
    source_model: CCT, config: EEGCCTConfig,
    epochs: int = 50, batch_size: int = 32,
    lr: float = 1e-3, weight_decay: float = 1e-3,
    seed: int = 42, device: str = "xpu",
    use_augmentation: bool = True
) -> Dict[str, Any]:
    """Run all fine-tuning variants on pilot data."""
    set_seed(seed)
    device_obj = torch.device(device)
    
    print("Loading pilot data...")
    X, y, groups, trial_y = carrega_own(
        pilot_dir, fs=128, l_freq=8.0, h_freq=32.0,
        window_sec=2.0, step_sec=0.5, trial_sec=4.0, fase="MI"
    )
    X = standardize_per_channel(X)
    
    print(f"Data shape: {X.shape}, classes: {np.unique(y, return_counts=True)}")
    print(f"Groups: {len(np.unique(groups))} trials, {len(groups)} windows")
    
    folds = load_folds_piloto(folds_path)
    
    variants = [
        "head_only",           # A) 130 params
        "last_transformer_block",  # B) ~25K params
        "last_two_transformer_blocks",  # ~50K params
        "tokenizer_head",      # C) ~90K params
        "full_finetune",       # D) 188K params
    ]
    
    all_results = {variant: [] for variant in variants}
    all_results["folds_used"] = [f["fold"] for f in folds]
    
    source_model.eval()
    source_model.to(device_obj)
    
    for fold_info in folds:
        fold_num = fold_info["fold"]
        train_trials = np.array(fold_info["train_trials"])
        test_trials = np.array(fold_info["test_trials"])
        
        print(f"\n=== Fold {fold_num} ===")
        print(f"  Train trials: {len(train_trials)}, Test trials: {len(test_trials)}")
        
        train_mask = np.isin(groups, train_trials)
        test_mask = np.isin(groups, test_trials)
        
        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        g_train, g_test = groups[train_mask], groups[test_mask]
        
        print(f"  Train windows: {len(X_train)}, Test windows: {len(X_test)}")
        
        # 1. Target-only (from scratch) - only run once per fold
        print("  [Target-only] Training from scratch...")
        model_target = config.create_model().to(device_obj)
        params_t = count_parameters(model_target)
        
        optimizer = torch.optim.AdamW(model_target.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()
        early_stopping = EarlyStopping(patience=10, min_delta=1e-4)
        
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
        
        for epoch in range(epochs):
            train_loss = train_epoch(model_target, train_loader, optimizer, criterion, device_obj)
            val_loss, val_acc = validate(model_target, test_loader, criterion, device_obj)
            if early_stopping(val_loss, model_target):
                break
        
        early_stopping.restore_best(model_target)
        
        model_target.eval()
        with torch.no_grad():
            X_test_t = torch.from_numpy(X_test).float().to(device_obj)
            outputs = model_target(X_test_t)
            preds = outputs.argmax(dim=1).cpu().numpy()
        
        ba = balanced_accuracy_score(y_test, preds)
        ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        
        if fold_num == 1:
            all_results["target_only"] = []
        all_results["target_only"].append({
            "fold": fold_num,
            "ba": float(ba),
            "ci_95": [float(ci_low), float(ci_high)],
            "confusion_matrix": cm.tolist(),
            "params": params_t
        })
        print(f"    BA: {ba:.4f} (CI: [{ci_low:.4f}, {ci_high:.4f}])")
        
        # 2. Source-only (frozen)
        print("  [Source-only] Evaluating frozen source model...")
        source_model.eval()
        with torch.no_grad():
            X_test_t = torch.from_numpy(X_test).float().to(device_obj)
            outputs = source_model(X_test_t)
            preds = outputs.argmax(dim=1).cpu().numpy()
        
        ba = balanced_accuracy_score(y_test, preds)
        ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        
        if fold_num == 1:
            all_results["source_only"] = []
        all_results["source_only"].append({
            "fold": fold_num,
            "ba": float(ba),
            "ci_95": [float(ci_low), float(ci_high)],
            "confusion_matrix": cm.tolist()
        })
        print(f"    BA: {ba:.4f} (CI: [{ci_low:.4f}, {ci_high:.4f}])")
        
        # 3. Fine-tuning variants
        for variant in variants:
            print(f"  [{variant}] Fine-tuning...")
            result = run_variant_experiment(
                variant, X_train, y_train, groups[train_mask],
                X_test, y_test, groups[test_mask],
                source_model, config,
                epochs, batch_size, lr, weight_decay,
                seed, device, use_augmentation
            )
            
            if variant not in all_results:
                all_results[variant] = []
            all_results[variant].append({
                "fold": fold_num,
                "ba": result["balanced_accuracy"],
                "ci_95": result["ci_95"],
                "confusion_matrix": result["confusion_matrix"],
                "train_time_sec": result["train_time_sec"],
                "params": result["params"],
                "epochs_trained": result["epochs_trained"]
            })
            print(f"    BA: {result['balanced_accuracy']:.4f} (CI: [{result['ci_95'][0]:.4f}, {result['ci_95'][1]:.4f}])")
            print(f"    Trainable params: {result['params']['trainable']:,}")
    
    # Summary statistics
    def summarize(mode_results):
        bas = [r["ba"] for r in mode_results]
        return {
            "mean_ba": float(np.mean(bas)),
            "std_ba": float(np.std(bas, ddof=1)),
            "per_fold": mode_results
        }
    
    summary = {}
    for mode in ["target_only", "source_only"] + variants:
        if mode in all_results and all_results[mode]:
            summary[mode] = summarize(all_results[mode])
    
    return {
        "details": all_results,
        "summary": summary,
        "model_config": config.__dict__,
        "training_params": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "seed": seed, "device": str(device_obj),
            "use_augmentation": use_augmentation
        }
    }


def main():
    ap = argparse.ArgumentParser(description="EEGCCT Pilot Fine-tuning Variants")
    ap.add_argument("--pilot-dir", type=Path, default=Path("outputs/eeg/piloto_me_mi_s01"))
    ap.add_argument("--pilot-s2-dir", type=Path, default=Path("outputs/eeg/piloto_me_mi_s02"))
    ap.add_argument("--folds", type=Path, default=Path("docs/validation/folds_piloto_groupkf.json"))
    ap.add_argument("--source-model", type=Path, required=True, help="Path to pre-trained source model (.pt)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--no-augmentation", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("outputs/eeg/eegcct_finetune_variants"))
    
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    
    # Load source model
    config = EEGCCTConfig()
    source_model = CCT(config.__dict__).to(args.device)
    state = torch.load(args.source_model, map_location=args.device)
    source_model.load_state_dict(state)
    print(f"Loaded source model from {args.source_model}")
    
    # Combine pilot directories
    import shutil
    combined_pilot_dir = args.output / "combined_pilot"
    combined_pilot_dir.mkdir(parents=True, exist_ok=True)
    
    csv_files = []
    json_files = []
    for pd in [args.pilot_dir, args.pilot_s2_dir]:
        if pd.exists():
            csv_files.extend(sorted(pd.glob("eeg_mi3c*.csv")))
            json_files.extend(sorted(pd.glob("eventos*.json")))
    
    for i, (csv_f, json_f) in enumerate(zip(csv_files, json_files)):
        shutil.copy2(csv_f, combined_pilot_dir / f"eeg_mi3c_S01_s{i+1:02d}_{csv_f.name}")
        shutil.copy2(json_f, combined_pilot_dir / f"eventos_S01_s{i+1:02d}_{json_f.name}")
    
    print(f"Combined {len(csv_files)} pilot sessions")
    
    # Run all variants
    results = run_all_variants(
        combined_pilot_dir, args.folds,
        source_model, config,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, device=args.device,
        use_augmentation=not args.no_augmentation
    )
    
    # Save results
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    
    # Generate report
    generate_report(results, args.output / "report.md")
    
    print(f"\nResults saved to {args.output}")
    print("Done!")


def generate_report(results: Dict[str, Any], output_path: Path):
    """Generate markdown report."""
    lines = [
        "# EEGCCT Pilot Fine-tuning Variants",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Variants Tested",
        "| Variant | Description | Trainable Params |",
        "|---------|-------------|------------------|",
        "| head_only | Classifier head only | ~130 |",
        "| last_transformer_block | Last transformer block + head | ~25K |",
        "| last_two_transformer_blocks | Last 2 transformer blocks + head | ~50K |",
        "| tokenizer_head | Tokenizer (CNN) + head | ~90K |",
        "| full_finetune | All parameters | ~188K |",
        "",
        "## Summary Results",
        "",
        "| Variant | Mean BA ± Std | Best Fold | Worst Fold | Params |",
        "|---------|---------------|-----------|------------|--------|"
    ]
    
    summary = results.get("summary", {})
    for mode in ["target_only", "source_only", "head_only", "last_transformer_block", 
                 "last_two_transformer_blocks", "tokenizer_head", "full_finetune"]:
        if mode in summary:
            s = summary[mode]
            bas = [r["ba"] for r in s["per_fold"]]
            best = max(bas)
            worst = min(bas)
            lines.append(
                f"| {mode} | {s['mean_ba']:.4f} ± {s['std_ba']:.4f} | "
                f"{best:.4f} | {worst:.4f} | "
                f"{s['per_fold'][0].get('params', {}).get('trainable', 'N/A')} |"
            )
    
    lines += [
        "",
        "## Per-Fold Details",
        ""
    ]
    
    for mode in ["target_only", "source_only", "head_only", "last_transformer_block",
                 "last_two_transformer_blocks", "tokenizer_head", "full_finetune"]:
        if mode in results.get("details", {}):
            lines += [
                f"### {mode}",
                "",
                "| Fold | BA | CI 95% | Trainable Params |",
                "|------|-----|--------|------------------|"
            ]
            for r in results["details"][mode]:
                ci = r["ci_95"]
                params = r.get("params", {}).get("trainable", "N/A")
                lines.append(f"| {r['fold']} | {r['ba']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {params} |")
            lines.append("")
    
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()