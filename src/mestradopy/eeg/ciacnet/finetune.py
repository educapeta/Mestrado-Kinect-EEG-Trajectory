#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fine-tuning no dataset piloto REAL com GroupKFold por trial (folds canônicos).

Protocolo:
- APENAS fine-tuning no piloto (sem combinar com 2b no mesmo treino)
- GroupKFold por trial usando folds canônicos: docs/validation/folds_piloto_groupkf.json
- 120 trials combinados: s01 (0-59) + s02 (60-119)
- Congela backbone e treina apenas classificador final (Strategy A)
- Strategy B: unfreeze mais camadas (justificar com n=120 trials)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .data import (carrega_folds_piloto, get_piloto_folds_indices,
                    prepare_piloto_combined, carrega_config)
from .model import build_model, count_parameters
from .pretrain import escolhe_device
from .train_utils import (ChannelScaler, bootstrap_ci_trial, predict_windows,
                           set_seed, soft_vote, trial_metrics, train_model,
                           split_trials)


def carrega_pretrained(path: Path, cfg: dict, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(cfg)
    model.load_state_dict(ck["state_dict"])
    return model, ck


def count_trainable_params(model):
    """Conta parametros treinaveis (requires_grad=True)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_on_trials(model, scaler, Xw, yw, gw, trial_ids, device):
    """Avalia modelo nos trials especificados (soft-vote por trial)."""
    mask = np.isin(gw, trial_ids)
    probs = predict_windows(model, scaler, Xw[mask], device)
    groups = gw[mask]
    _, pm, pred = soft_vote(probs, groups)
    y_trial = np.array([yw[mask][groups == g][0] for g in np.unique(groups)])
    return trial_metrics(y_trial, pred, pm), y_trial, pred, pm


def run_finetune_fold(Xw, yw, gw, y_trial, train_trial_ids, val_trial_ids,
                      test_trial_ids, pretrained_state, cfg, device, strategy):
    """Treina e avalia em um fold do piloto."""
    c = cfg["finetune"]

    # Split interno de validacao dentro do treino
    tr_ids, in_val_ids = split_trials(
        y_trial[train_trial_ids],
        max(1, int(round(len(train_trial_ids) * c["inner_val_fraction"]))),
        cfg["seed"]
    )
    tr_ids = train_trial_ids[tr_ids]
    in_val_ids = train_trial_ids[in_val_ids]

    mtr = np.isin(gw, tr_ids)
    mva = np.isin(gw, in_val_ids)

    model = build_model(cfg)
    model.load_state_dict(pretrained_state)

    freeze = (strategy == "A")  # A = freeze backbone
    lr = c["strategy_a_lr"] if freeze else c["strategy_b_lr"]
    wd = c["strategy_a_weight_decay"] if freeze else c["strategy_b_weight_decay"]

    print(f"  [{strategy}] Treino: {len(tr_ids)} trials, Val: {len(in_val_ids)} trials, "
          f"Freeze backbone: {freeze}, LR: {lr}", flush=True)

    res = train_model(
        Xw[mtr], yw[mtr], Xw[mva], yw[mva], model,
        epochs=c["epochs"], patience=c["patience"], lr=lr,
        weight_decay=wd, batch_size=c["batch_size"],
        augment=True, freeze_backbone=freeze, seed=cfg["seed"],
        device=device, verbose=False)

    trainable = count_trainable_params(res.model)
    print(f"  [{strategy}] Parametros treinaveis: {trainable:,}", flush=True)

    # Avaliacao no fold de validacao
    val_metrics, _, _, _ = evaluate_on_trials(
        res.model, res.scaler, Xw, yw, gw, val_trial_ids, device)

    return {
        "val_ba": val_metrics["balanced_accuracy"],
        "val_acc": val_metrics["accuracy"],
        "val_confusion": val_metrics["confusion"],
        "trainable_params": trainable,
        "model_state": {k: v.detach().cpu() for k, v in res.model.state_dict().items()},
        "scaler_mean": res.scaler.mean,
        "scaler_std": res.scaler.std,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path,
                    default=Path("src/mestradopy/eeg/ciacnet/config.yaml"))
    ap.add_argument("--pretrained", type=Path,
                    default=Path("outputs/eeg/ciacnet_out/pretrain/ciacnet_pretrained.pt"))
    ap.add_argument("--saida", type=Path, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--strategy", choices=["A", "B", "both"], default="both")
    args = ap.parse_args()

    cfg = carrega_config(args.config)
    if args.epochs:
        cfg["finetune"]["epochs"] = args.epochs
    set_seed(cfg["seed"])
    device = escolhe_device(args.device)
    out = Path(args.saida or cfg["paths"]["out"]) / "finetune_real"
    out.mkdir(parents=True, exist_ok=True)

    # Carrega dados REAIS do piloto combinados (s01 + s02 = 120 trials)
    s01_path = Path("outputs/eeg/piloto_me_mi_s01")
    s02_path = Path("outputs/eeg/piloto_me_mi_s02")
    ds = cfg["preprocessing"]
    Xw, yw, gw, y_trial = prepare_piloto_combined(
        s01_path, s02_path, fs=ds["fs"], l_freq=ds["l_freq"],
        h_freq=ds["h_freq"], window_sec=ds["window_sec"],
        step_sec=ds["step_sec"])
    print(f"Piloto REAL combinado: {Xw.shape} janelas, {len(y_trial)} trials (0..119)", flush=True)
    print(f"Distribuicao classes: {np.bincount(y_trial)}", flush=True)

    # Carrega folds CANONICOS (esperam 120 trials indices 0..119)
    canonical_folds_path = Path(cfg["paths"]["folds_piloto"])
    folds_data = carrega_folds_piloto(canonical_folds_path)
    print(f"Folds canônicos carregados: {folds_data['n_splits']} folds, "
          f"seed={folds_data['seed']}, n_trials={folds_data['n_trials']}", flush=True)
    assert folds_data["n_trials"] == 120, "Folds canônicos esperam 120 trials"
    assert len(y_trial) == 120, f"Dados têm {len(y_trial)} trials, esperado 120"

    # Carrega modelo pre-treinado
    pretrained, ck = carrega_pretrained(args.pretrained, cfg, device)
    print(f"Modelo pre-treinado carregado (sujeito {ck.get('subject', '?')}, "
          f"val_BA={ck.get('val_ba', '?')})", flush=True)
    print(f"Parametros totais: {count_parameters(pretrained):,}", flush=True)

    strategies = ["A", "B"] if args.strategy == "both" else [args.strategy]
    all_results = {}

    for strategy in strategies:
        print(f"\n=== Estrategia {strategy} ===", flush=True)
        fold_results = []

        for fold_idx in range(folds_data["n_splits"]):
            train_trial_ids, test_trial_ids = get_piloto_folds_indices(folds_data, fold_idx)
            # Validacao interna: SEPARADA do fold de teste. O teste nunca participa
            # da escolha de estrategia/early stopping.
            n_inner_val = max(1, int(round(
                len(train_trial_ids) * cfg["finetune"]["inner_val_fraction"])))
            inner_tr_rel, inner_val_rel = split_trials(
                y_trial[train_trial_ids], n_inner_val, cfg["seed"])
            inner_train_ids = train_trial_ids[inner_tr_rel]
            inner_val_ids = train_trial_ids[inner_val_rel]

            print(f"  Fold {fold_idx+1}: treino={len(inner_train_ids)} trials, "
                  f"val_interna={len(inner_val_ids)} trials, "
                  f"teste={len(test_trial_ids)} trials", flush=True)

            res = run_finetune_fold(
                Xw, yw, gw, y_trial, inner_train_ids, inner_val_ids,
                test_trial_ids, ck["state_dict"], cfg, device, strategy)
            res["fold"] = fold_idx + 1
            fold_results.append(res)
            print(f"    Fold {fold_idx+1} val_BA={res['val_ba']:.4f}", flush=True)

        mean_ba = float(np.mean([r["val_ba"] for r in fold_results]))
        std_ba = float(np.std([r["val_ba"] for r in fold_results]))
        print(f"  Estrategia {strategy}: BA media={mean_ba:.4f} ± {std_ba:.4f}", flush=True)

        all_results[f"strategy_{strategy}"] = {
            "folds": fold_results,
            "mean_val_ba": mean_ba,
            "std_val_ba": std_ba,
        }

        # Salva resultados dos folds
        pd.DataFrame([{
            "fold": r["fold"],
            "val_ba": r["val_ba"],
            "val_acc": r["val_acc"],
            "trainable_params": r["trainable_params"],
        } for r in fold_results]).to_csv(out / f"strategy_{strategy}_folds.csv", index=False)

    # Seleciona melhor estrategia pela media de validacao
    best_strat = max(all_results, key=lambda k: all_results[k]["mean_val_ba"])
    print(f"\nMelhor estrategia: {best_strat} (BA={all_results[best_strat]['mean_val_ba']:.4f})", flush=True)

    # Avaliacao final: Leave-One-Fold-Out (treina em 4 folds, testa no 5o)
    print("\n=== Avaliacao final (Leave-One-Fold-Out) ===", flush=True)
    all_y_test = []
    all_pred_test = []
    all_proba_test = []
    fold_details = []

    for test_fold_idx in range(folds_data["n_splits"]):
        # Treino = todos os outros folds
        train_trials = []
        for f_idx in range(folds_data["n_splits"]):
            if f_idx != test_fold_idx:
                # Em 5-fold, a uniao dos TRAIN dos outros folds cobre todos
                # os trials, inclusive o fold de teste. Usar os TEST folds
                # dos outros folds e' o complemento correto do teste.
                _, tr = get_piloto_folds_indices(folds_data, f_idx)
                train_trials.extend(tr.tolist())
        train_trials = np.array(train_trials)
        _, test_trials = get_piloto_folds_indices(folds_data, test_fold_idx)

        print(f"  Teste final fold {test_fold_idx+1}: treino={len(train_trials)}, "
              f"teste={len(test_trials)}", flush=True)

        # Split interno para validacao durante treino
        tr_ids, in_val_ids = split_trials(
            y_trial[train_trials],
            max(1, int(round(len(train_trials) * cfg["finetune"]["inner_val_fraction"]))),
            cfg["seed"]
        )
        tr_ids = train_trials[tr_ids]
        in_val_ids = train_trials[in_val_ids]

        mtr = np.isin(gw, tr_ids)
        mva = np.isin(gw, in_val_ids)

        model = build_model(cfg)
        model.load_state_dict(ck["state_dict"])
        freeze = (best_strat == "strategy_A")
        lr = cfg["finetune"]["strategy_a_lr"] if freeze else cfg["finetune"]["strategy_b_lr"]
        wd = cfg["finetune"]["strategy_a_weight_decay"] if freeze else cfg["finetune"]["strategy_b_weight_decay"]

        res = train_model(
            Xw[mtr], yw[mtr], Xw[mva], yw[mva], model,
            epochs=cfg["finetune"]["epochs"], patience=cfg["finetune"]["patience"],
            lr=lr, weight_decay=wd, batch_size=cfg["finetune"]["batch_size"],
            augment=True, freeze_backbone=freeze, seed=cfg["seed"],
            device=device, verbose=False)

        # Avaliacao final no fold de teste
        test_metrics, y_test, pred_test, proba_test = evaluate_on_trials(
            res.model, res.scaler, Xw, yw, gw, test_trials, device)

        ci = bootstrap_ci_trial(y_test, pred_test, cfg["evaluation"]["bootstrap"], cfg["seed"])
        test_metrics["bootstrap_ci"] = ci
        test_metrics["fold"] = test_fold_idx + 1

        all_y_test.extend(y_test.tolist())
        all_pred_test.extend(pred_test.tolist())
        all_proba_test.extend(proba_test[:, 1].tolist())
        fold_details.append(test_metrics)
        print(f"    Fold {test_fold_idx+1} test_BA={test_metrics['balanced_accuracy']:.4f} "
              f"CI={ci}", flush=True)

    all_y_test = np.array(all_y_test)
    all_pred_test = np.array(all_pred_test)
    cm_total = confusion_matrix(all_y_test, all_pred_test, labels=[0, 1]).tolist()

    mean_test_ba = float(np.mean([m["balanced_accuracy"] for m in fold_details]))
    std_test_ba = float(np.std([m["balanced_accuracy"] for m in fold_details]))

    # CI bootstrap no nivel do trial sobre TODOS os trials de teste
    ci_global = bootstrap_ci_trial(all_y_test, all_pred_test, cfg["evaluation"]["bootstrap"], cfg["seed"])

    print(f"\n=== RESULTADO FINAL PILOTO (DADOS REAIS, 120 trials) ===")
    print(f"Estrategia: {best_strat}")
    print(f"BA media (LOFO CV): {mean_test_ba:.4f} ± {std_test_ba:.4f}")
    print(f"BA global (todos trials): {balanced_accuracy_score(all_y_test, all_pred_test):.4f}")
    print(f"IC95% bootstrap (trial-level): {ci_global}")
    print(f"Matriz confusao total: {cm_total}")
    print(f"Total trials teste: {len(all_y_test)}")
    print(f"Folds canônicos usados: True")
    print(f"Parametros treinaveis ({best_strat}): {fold_details[0].get('trainable_params', 'N/A')}")

    def make_serializable(obj):
        """Convert numpy/torch types to JSON-serializable types."""
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        elif isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        return obj

    # Salva resultado final
    final_result = {
        "strategy": best_strat,
        "mean_test_ba": float(mean_test_ba),
        "std_test_ba": float(std_test_ba),
        "global_ba": float(balanced_accuracy_score(all_y_test, all_pred_test)),
        "bootstrap_ci": tuple(float(x) for x in ci_global),
        "confusion_matrix": cm_total,
        "n_test_trials": int(len(all_y_test)),
        "n_trials_total": int(len(y_trial)),
        "using_canonical_folds": True,
        "fold_details": make_serializable(fold_details),
        "val_results": make_serializable(all_results),
        "params_total": int(count_parameters(build_model(cfg))),
        "params_trainable_strategy_A": int(all_results.get("strategy_A", {}).get("folds", [{}])[0].get("trainable_params", 0)),
        "params_trainable_strategy_B": int(all_results.get("strategy_B", {}).get("folds", [{}])[0].get("trainable_params", 0)),
    }

    (out / "results.json").write_text(json.dumps(final_result, indent=2), encoding="utf-8")
    print(f"\nResultado salvo em: {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()