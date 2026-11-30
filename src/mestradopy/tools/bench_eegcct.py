#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark EEGCCT on BCIC IV 2b (within-subject cross-session) and Pilot (fine-tuning).

Protocolo:
1. BCIC 2b: within-subject cross-session (treina 2 sessões T, testa a terceira)
   - 9 sujeitos × 3 folds = 27 experimentos
   - Alvo ~70% BA; reporte por sujeito, média, dp e IC
2. Piloto: fine-tuning do classificador com encoder congelado
   - Splits por trial usando folds canônicos (docs/validation/folds_piloto_groupkf.json)
   - Comparação: target-only, source-only (congelado), fine-tuning classificador
3. Métricas: BA, IC95% bootstrap no nível do trial, matriz de confusão, n de parâmetros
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
    set_seed, standardize_per_channel, cross_session_bci2b_detailed,
    load_folds_piloto, bootstrap_ci_ba, train_epoch, validate,
    EarlyStopping, segmentation_augmentation
)
from src.mestradopy.eeg.mi_eegnet.data import carrega_own


def run_bci2b_cross_session(data_dir: Path, config: EEGCCTConfig,
                            epochs: int = 100, batch_size: int = 32,
                            lr: float = 3e-5, weight_decay: float = 1e-4,
                            seed: int = 42, device: str = "cpu",
                            use_augmentation: bool = True) -> Dict[str, Any]:
    """Run within-subject cross-session validation on BCIC IV 2b."""
    set_seed(seed)
    device = torch.device(device)

    print("Loading BCIC IV 2b sessions...")
    session_data = cross_session_bci2b_detailed(data_dir, fs=128)

    results = []
    all_bas = []

    for exp in session_data:
        s = exp["subject"]
        test_sess = exp["test_session"]
        train_sess = exp["train_sessions"]

        print(f"\nSubject B{s:02d} - Test session {test_sess}, Train sessions {train_sess}")

        X_train, y_train = exp["X_train"], exp["y_train"]
        X_test, y_test = exp["X_test"], exp["y_test"]

        # Create model
        model = config.create_model().to(device)
        params = count_parameters(model)
        print(f"  Model params: total={params['total']:,}, trainable={params['trainable']:,}")

        # Data loaders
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

        # Optimizer
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()
        early_stopping = EarlyStopping(patience=15, min_delta=1e-4)

        # Training
        start_time = time.time()
        for epoch in range(epochs):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, device,
                augmentation_fn=segmentation_augmentation if use_augmentation else None,
                X_aug=X_train, y_aug=y_train, batch_size=batch_size
            )
            val_loss, val_acc = validate(model, test_loader, criterion, device)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f}, val_acc={val_acc:.4f}")

            if early_stopping(val_loss, model):
                print(f"  Early stopping at epoch {epoch+1}")
                break

        early_stopping.restore_best(model)
        train_time = time.time() - start_time

        # Final evaluation
        model.eval()
        with torch.no_grad():
            X_test_t = torch.from_numpy(X_test).float().to(device)
            y_test_t = torch.from_numpy(y_test).long().to(device)
            outputs = model(X_test_t)
            preds = outputs.argmax(dim=1).cpu().numpy()

        acc = np.mean(preds == y_test)
        ba = balanced_accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])

        all_bas.append(ba)

        result = {
            "subject": s,
            "test_session": test_sess,
            "train_sessions": train_sess,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "accuracy": float(acc),
            "balanced_accuracy": float(ba),
            "confusion_matrix": cm.tolist(),
            "train_time_sec": train_time,
            "params": params
        }
        results.append(result)

        print(f"  BA: {ba:.4f}, Acc: {acc:.4f}")
        print(f"  CM:\n{cm}")

    # Summary statistics
    mean_ba = np.mean(all_bas)
    std_ba = np.std(all_bas, ddof=1)
    ci_low = mean_ba - 1.96 * std_ba / np.sqrt(len(all_bas))
    ci_high = mean_ba + 1.96 * std_ba / np.sqrt(len(all_bas))

    summary = {
        "per_subject": results,
        "mean_ba": float(mean_ba),
        "std_ba": float(std_ba),
        "ci_95": [float(ci_low), float(ci_high)],
        "n_experiments": len(results),
        "model_config": config.__dict__,
        "training_params": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "seed": seed, "device": str(device),
            "use_augmentation": use_augmentation
        }
    }

    return summary


def run_pilot_finetune(pilot_dir: Path, folds_path: Path,
                       source_model: CCT = None,
                       config: EEGCCTConfig = None,
                       epochs: int = 50, batch_size: int = 32,
                       lr: float = 1e-3, weight_decay: float = 1e-3,
                       seed: int = 42, device: str = "cpu",
                       freeze_encoder_flag: bool = True) -> Dict[str, Any]:
    """Run pilot fine-tuning experiment using canonical folds.

    Compares:
    - target-only: train from scratch on pilot
    - source-only: frozen source model, no adaptation
    - fine-tune-clf: freeze encoder, train only classifier
    """
    set_seed(seed)
    device = torch.device(device)

    print("Loading pilot data...")
    # Load MI phase data
    X, y, groups, trial_y = carrega_own(
        pilot_dir, fs=128, l_freq=8.0, h_freq=32.0,
        window_sec=2.0, step_sec=0.5, trial_sec=4.0, fase="MI"
    )
    X = standardize_per_channel(X)

    print(f"Data shape: {X.shape}, classes: {np.unique(y, return_counts=True)}")
    print(f"Groups: {len(np.unique(groups))} trials, {len(groups)} windows")

    folds = load_folds_piloto(folds_path)

    # Prepare base model config
    if config is None:
        config = EEGCCTConfig()

    results = {
        "target_only": [],
        "source_only": [],
        "finetune_classifier": [],
        "folds_used": [f["fold"] for f in folds]
    }

    # If source model provided, evaluate it on pilot (source-only)
    if source_model is not None:
        source_model.eval()
        source_model.to(device)

    for fold_info in folds:
        fold_num = fold_info["fold"]
        train_trials = np.array(fold_info["train_trials"])
        test_trials = np.array(fold_info["test_trials"])

        print(f"\n=== Fold {fold_num} ===")
        print(f"  Train trials: {len(train_trials)}, Test trials: {len(test_trials)}")

        # Map trial indices to window indices
        train_mask = np.isin(groups, train_trials)
        test_mask = np.isin(groups, test_trials)

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]
        g_train, g_test = groups[train_mask], groups[test_mask]

        print(f"  Train windows: {len(X_train)}, Test windows: {len(X_test)}")

        # 1. Target-only: train from scratch
        print("  [Target-only] Training from scratch...")
        model_target = config.create_model().to(device)
        params = count_parameters(model_target)
        print(f"    Params: {params['trainable']:,} trainable")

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
            train_loss = train_epoch(model_target, train_loader, optimizer, criterion, device)
            val_loss, val_acc = validate(model_target, test_loader, criterion, device)

            if early_stopping(val_loss, model_target):
                break

        early_stopping.restore_best(model_target)

        # Evaluate target-only
        model_target.eval()
        with torch.no_grad():
            X_test_t = torch.from_numpy(X_test).float().to(device)
            outputs = model_target(X_test_t)
            preds = outputs.argmax(dim=1).cpu().numpy()

        ba = balanced_accuracy_score(y_test, preds)
        ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])

        results["target_only"].append({
            "fold": fold_num,
            "ba": float(ba),
            "ci_95": [float(ci_low), float(ci_high)],
            "confusion_matrix": cm.tolist(),
            "params": params
        })
        print(f"    BA: {ba:.4f} (CI: [{ci_low:.4f}, {ci_high:.4f}])")

        # 2. Source-only (if source model available)
        if source_model is not None:
            print("  [Source-only] Evaluating frozen source model...")
            source_model.eval()
            with torch.no_grad():
                X_test_t = torch.from_numpy(X_test).float().to(device)
                outputs = source_model(X_test_t)
                preds = outputs.argmax(dim=1).cpu().numpy()

            ba = balanced_accuracy_score(y_test, preds)
            ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
            cm = confusion_matrix(y_test, preds, labels=[0, 1])

            results["source_only"].append({
                "fold": fold_num,
                "ba": float(ba),
                "ci_95": [float(ci_low), float(ci_high)],
                "confusion_matrix": cm.tolist()
            })
            print(f"    BA: {ba:.4f} (CI: [{ci_low:.4f}, {ci_high:.4f}])")

        # 3. Fine-tune classifier only
        print("  [Fine-tune classifier] Freezing encoder, training classifier...")
        model_ft = config.create_model().to(device)

        # Load source weights if available
        if source_model is not None:
            model_ft.load_state_dict(source_model.state_dict())

        # Freeze encoder (tokenizer + transformer except final FC)
        freeze_encoder(model_ft, freeze_tokenizer=True, freeze_transformer=True)
        unfreeze_classifier(model_ft)

        ft_params = count_parameters(model_ft)
        print(f"    Params: total={ft_params['total']:,}, trainable={ft_params['trainable']:,}")

        optimizer = torch.optim.AdamW(
            [p for p in model_ft.parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay
        )
        criterion = nn.CrossEntropyLoss()
        early_stopping = EarlyStopping(patience=10, min_delta=1e-4)

        train_dataset = TensorDataset(
            torch.from_numpy(X_train).float(),
            torch.from_numpy(y_train).long()
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            train_loss = train_epoch(model_ft, train_loader, optimizer, criterion, device)
            val_loss, val_acc = validate(model_ft, test_loader, criterion, device)

            if early_stopping(val_loss, model_ft):
                break

        early_stopping.restore_best(model_ft)

        # Evaluate fine-tuned
        model_ft.eval()
        with torch.no_grad():
            X_test_t = torch.from_numpy(X_test).float().to(device)
            outputs = model_ft(X_test_t)
            preds = outputs.argmax(dim=1).cpu().numpy()

        ba = balanced_accuracy_score(y_test, preds)
        ci_low, ci_high = bootstrap_ci_ba(y_test, preds, g_test)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])

        results["finetune_classifier"].append({
            "fold": fold_num,
            "ba": float(ba),
            "ci_95": [float(ci_low), float(ci_high)],
            "confusion_matrix": cm.tolist(),
            "params": ft_params
        })
        print(f"    BA: {ba:.4f} (CI: [{ci_low:.4f}, {ci_high:.4f}])")

    # Summary statistics
    def summarize(mode_results):
        bas = [r["ba"] for r in mode_results]
        return {
            "mean_ba": float(np.mean(bas)),
            "std_ba": float(np.std(bas, ddof=1)),
            "per_fold": mode_results
        }

    summary = {}
    for mode in ["target_only", "source_only", "finetune_classifier"]:
        if results[mode]:
            summary[mode] = summarize(results[mode])

    return {
        "details": results,
        "summary": summary,
        "model_config": config.__dict__,
        "training_params": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr,
            "weight_decay": weight_decay, "seed": seed, "device": str(device),
            "freeze_encoder": freeze_encoder_flag
        }
    }


def load_source_model(model_path: Path, config: EEGCCTConfig, device: str) -> CCT:
    """Load pre-trained source model."""
    model = config.create_model().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def train_source_model_all_bci2b(data_dir: Path, config: EEGCCTConfig,
                                epochs: int = 100, batch_size: int = 32,
                                lr: float = 3e-5, weight_decay: float = 1e-4,
                                seed: int = 42, device: str = "cpu",
                                use_augmentation: bool = True,
                                save_path: Path = None) -> CCT:
    """Train a model on ALL BCIC 2b data (all subjects, all sessions) for use as source model."""
    set_seed(seed)
    device = torch.device(device)

    print("Loading ALL BCIC IV 2b sessions for source model training...")
    session_data = cross_session_bci2b_detailed(data_dir, fs=128)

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

    # Create model
    model = config.create_model().to(device)
    params = count_parameters(model)
    print(f"Model params: total={params['total']:,}, trainable={params['trainable']:,}")

    # Data loaders
    train_dataset = TensorDataset(
        torch.from_numpy(X_all).float(),
        torch.from_numpy(y_all).long()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    early_stopping = EarlyStopping(patience=20, min_delta=1e-4)

    # Training
    print("Training source model on all BCIC 2b data...")
    start_time = time.time()
    for epoch in range(epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            augmentation_fn=segmentation_augmentation if use_augmentation else None,
            X_aug=X_all, y_aug=y_all, batch_size=batch_size
        )

        # Use training loss for early stopping (no validation set)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs}: train_loss={train_loss:.4f}")

        if early_stopping(train_loss, model):
            print(f"  Early stopping at epoch {epoch+1}")
            break

    early_stopping.restore_best(model)
    train_time = time.time() - start_time
    print(f"Source model training completed in {train_time:.1f}s")

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"Source model saved to {save_path}")

    return model


def main():
    ap = argparse.ArgumentParser(description="EEGCCT Benchmark")
    ap.add_argument("--mode", choices=["bci2b", "pilot", "both"], default="both")
    ap.add_argument("--bci2b-dir", type=Path, default=Path("data/raw/Datasets/BCICIV_2b_gdf"))
    ap.add_argument("--pilot-dir", type=Path, default=Path("outputs/eeg/piloto_me_mi_s01"))
    ap.add_argument("--pilot-s2-dir", type=Path, default=Path("outputs/eeg/piloto_me_mi_s02"))
    ap.add_argument("--folds", type=Path, default=Path("docs/validation/folds_piloto_groupkf.json"))
    ap.add_argument("--source-model", type=Path, help="Path to pre-trained source model (.pt)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--pilot-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--pilot-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-augmentation", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("outputs/eeg/eegcct"))

    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Model config for 3 channels x 256 samples (2s @ 128Hz)
    config = EEGCCTConfig()

    all_results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "config": config.__dict__
    }

    # Run BCIC 2b cross-session
    if args.mode in ["bci2b", "both"]:
        print("\n" + "="*60)
        print("BCIC IV 2b - Within-subject cross-session")
        print("="*60)

        if not args.bci2b_dir.exists():
            print(f"ERROR: BCIC 2b directory not found: {args.bci2b_dir}")
            sys.exit(1)

        bci2b_results = run_bci2b_cross_session(
            args.bci2b_dir, config,
            epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay,
            seed=args.seed, device=args.device,
            use_augmentation=not args.no_augmentation
        )
        all_results["bci2b"] = bci2b_results

        # Save intermediate
        (args.output / "bci2b_results.json").write_text(
            json.dumps(bci2b_results, indent=2), encoding="utf-8")

        # Train and save source model on ALL BCIC 2b data
        if args.mode == "both" or args.mode == "bci2b":
            source_model_path = args.output / "best_bci2b_model.pt"
            print("\n" + "="*60)
            print("Training source model on ALL BCIC 2b data")
            print("="*60)
            source_model = train_source_model_all_bci2b(
                args.bci2b_dir, config,
                epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, weight_decay=args.weight_decay,
                seed=args.seed, device=args.device,
                use_augmentation=not args.no_augmentation,
                save_path=source_model_path
            )
            all_results["source_model_path"] = str(source_model_path)

    # Run Pilot fine-tuning
    if args.mode in ["pilot", "both"]:
        print("\n" + "="*60)
        print("Pilot - Fine-tuning evaluation")
        print("="*60)

        # Load source model if provided
        source_model = None
        if args.source_model and args.source_model.exists():
            print(f"Loading source model from {args.source_model}")
            source_model = load_source_model(args.source_model, config, args.device)
        elif args.mode == "both" and "source_model_path" in all_results:
            # Use the source model trained on all BCIC 2b data
            source_model_path = Path(all_results["source_model_path"])
            print(f"Loading source model from {source_model_path}")
            source_model = load_source_model(source_model_path, config, args.device)

        # Combine both pilot directories (s01 + s02 = 120 trials total)
        pilot_dirs = []
        if args.pilot_dir.exists():
            pilot_dirs.append(args.pilot_dir)
        if args.pilot_s2_dir.exists():
            pilot_dirs.append(args.pilot_s2_dir)

        if not pilot_dirs:
            print(f"WARNING: Pilot directories not found: {args.pilot_dir} or {args.pilot_s2_dir}")
            print("Run the acquisition script first to generate pilot data.")
        else:
            # Combine data from both sessions
            combined_pilot_dir = args.output / "combined_pilot"
            combined_pilot_dir.mkdir(parents=True, exist_ok=True)
            
            # Find CSV and JSON files from both sessions
            import shutil
            csv_files = []
            json_files = []
            for pd in pilot_dirs:
                csv_files.extend(sorted(pd.glob("eeg_mi3c*.csv")))
                json_files.extend(sorted(pd.glob("eventos*.json")))
            
            # Copy to combined directory
            for i, (csv_f, json_f) in enumerate(zip(csv_files, json_files)):
                shutil.copy2(csv_f, combined_pilot_dir / f"eeg_mi3c_S01_s{i+1:02d}_{csv_f.name}")
                shutil.copy2(json_f, combined_pilot_dir / f"eventos_S01_s{i+1:02d}_{json_f.name}")
            
            print(f"Combined {len(pilot_dirs)} pilot sessions into {combined_pilot_dir}")
            
            pilot_results = run_pilot_finetune(
                combined_pilot_dir, args.folds,
                source_model=source_model,
                config=config,
                epochs=args.pilot_epochs, batch_size=args.batch_size,
                lr=args.pilot_lr, weight_decay=args.weight_decay,
                seed=args.seed, device=args.device,
                freeze_encoder_flag=True
            )
            all_results["pilot"] = pilot_results

            # Save intermediate
            (args.output / "pilot_results.json").write_text(
                json.dumps(pilot_results, indent=2), encoding="utf-8")

    # Save complete results
    (args.output / "results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8")

    # Generate markdown report
    generate_report(all_results, args.output / "report.md")

    print(f"\nResults saved to {args.output}")
    print("Done!")


def generate_report(results: Dict[str, Any], output_path: Path):
    """Generate markdown report."""
    lines = [
        "# EEGCCT Benchmark Results",
        f"**Date:** {results['timestamp']}",
        f"**Seed:** {results['seed']}",
        "",
        "## Model Configuration",
        f"- Architecture: Compact Convolutional Transformer (CCT)",
        f"- Input: 3 channels × 256 samples (2s @ 128Hz)",
        f"- Tokenizer: {results['config']['n_conv_layers']} conv layers, "
        f"dim={results['config']['dim']}",
        f"- Transformer: {results['config']['num_layers']} layers, "
        f"{results['config']['num_heads']} heads, mlp_size={results['config']['mlp_size']}",
        f"- Positional embedding: {results['config']['positional_emb']}",
        f"- Dropout: {results['config']['dropout']}, attn_dropout: {results['config']['attn_dropout']}",
        ""
    ]

    # BCIC 2b results
    if "bci2b" in results:
        bci2b = results["bci2b"]
        lines += [
            "## BCIC IV 2b - Within-Subject Cross-Session",
            f"**Mean BA:** {bci2b['mean_ba']:.4f} ± {bci2b['std_ba']:.4f}",
            f"**95% CI:** [{bci2b['ci_95'][0]:.4f}, {bci2b['ci_95'][1]:.4f}]",
            f"**N experiments:** {bci2b['n_experiments']}",
            "",
            "### Per Subject Results",
            "| Subject | Test Session | BA | Acc | N Train | N Test |",
            "|---------|-------------|-----|-----|---------|--------|"
        ]
        for r in bci2b["per_subject"]:
            lines.append(
                f"| B{r['subject']:02d} | {r['test_session']} | "
                f"{r['balanced_accuracy']:.4f} | {r['accuracy']:.4f} | "
                f"{r['n_train']} | {r['n_test']} |"
            )

        lines += ["", "### Confusion Matrices (aggregated)"]
        # Aggregate CM
        all_cm = np.zeros((2, 2), dtype=int)
        for r in bci2b["per_subject"]:
            all_cm += np.array(r["confusion_matrix"])
        lines += [
            f"| | Pred Left | Pred Right |",
            f"|---|---|---|",
            f"| True Left | {all_cm[0,0]} | {all_cm[0,1]} |",
            f"| True Right | {all_cm[1,0]} | {all_cm[1,1]} |",
            ""
        ]

    # Pilot results
    if "pilot" in results:
        pilot = results["pilot"]
        lines += ["## Pilot - Fine-Tuning Evaluation", ""]

        for mode in ["target_only", "source_only", "finetune_classifier"]:
            if mode in pilot.get("summary", {}):
                summary = pilot["summary"][mode]
                mode_name = {
                    "target_only": "Target-Only (Train from Scratch)",
                    "source_only": "Source-Only (Frozen Pre-trained)",
                    "finetune_classifier": "Fine-Tune Classifier (Encoder Frozen)"
                }[mode]
                lines += [
                    f"### {mode_name}",
                    f"**Mean BA:** {summary['mean_ba']:.4f} ± {summary['std_ba']:.4f}",
                    "",
                    "| Fold | BA | CI 95% |",
                    "|------|-----|--------|"
                ]
                for r in summary["per_fold"]:
                    ci = r["ci_95"]
                    lines.append(f"| {r['fold']} | {r['ba']:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
                lines.append("")

    # Parameters
    if "bci2b" in results and results["bci2b"]["per_subject"]:
        params = results["bci2b"]["per_subject"][0]["params"]
        lines += [
            "## Model Parameters",
            f"- Total parameters: {params['total']:,}",
            f"- Trainable parameters: {params['trainable']:,}",
            ""
        ]

    lines += [
        "## Limitations & Notes",
        "- BCIC 2b: Cross-session within-subject (3 folds per subject, 9 subjects)",
        "- Pilot: 5-fold grouped by trial (canonical folds from folds_piloto_groupkf.json)",
        "- Fine-tuning: Only classifier head trained, encoder frozen",
        "- Data augmentation: Segmentation & Reconstruction (S&R) for BCIC 2b",
        "- Bootstrap CI: 2000 resamples at trial level",
        ""
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()