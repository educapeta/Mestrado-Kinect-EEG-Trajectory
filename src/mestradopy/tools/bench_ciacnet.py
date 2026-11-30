#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark CIACNet: pre-treino LOSO no BCIC IV-2b + fine-tuning no piloto.

Uso:
    python -m mestradopy.tools.bench_ciacnet [--config PATH] [--device auto] [--skip-pretrain]

Etapas:
1. Pre-treino LOSO no BCIC IV-2b (9 sujeitos, treina 8 testa 1)
2. Fine-tuning no piloto com GroupKFold canonico (5 folds por trial)
3. Gera relatorio JSON e Markdown em outputs/eeg/ciacnet_out/
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, cwd=None):
    print(f">>> {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=cwd, capture_output=False)
    if result.returncode != 0:
        raise RuntimeError(f"Comando falhou: {' '.join(cmd)}")
    return result


def main():
    ap = argparse.ArgumentParser(description="Benchmark CIACNet completo")
    ap.add_argument("--config", type=Path,
                    default=Path("src/mestradopy/eeg/ciacnet/config.yaml"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-pretrain", action="store_true",
                    help="Pular pre-treino (usar modelo ja salvo)")
    ap.add_argument("--skip-finetune", action="store_true",
                    help="Pular fine-tuning (apenas pre-treino)")
    ap.add_argument("--epochs-pretrain", type=int, default=None)
    ap.add_argument("--epochs-finetune", type=int, default=None)
    args = ap.parse_args()

    base = Path.cwd()
    py = sys.executable

    # 1. Pre-treino LOSO 2b
    if not args.skip_pretrain:
        print("\n========== PRE-TREINO LOSO BCIC IV-2b ==========", flush=True)
        cmd = [py, "-m", "mestradopy.eeg.ciacnet.pretrain",
               "--config", str(args.config),
               "--device", args.device]
        if args.epochs_pretrain:
            cmd += ["--epochs", str(args.epochs_pretrain)]
        run_cmd(cmd, cwd=base)
    else:
        print("\n>>> Pulando pre-treino (--skip-pretrain)", flush=True)

    # 2. Fine-tuning piloto
    if not args.skip_finetune:
        print("\n========== FINE-TUNING PILOTO ==========", flush=True)
        cmd = [py, "-m", "mestradopy.eeg.ciacnet.finetune",
               "--config", str(args.config),
               "--device", args.device]
        if args.epochs_finetune:
            cmd += ["--epochs", str(args.epochs_finetune)]
        run_cmd(cmd, cwd=base)
    else:
        print("\n>>> Pulando fine-tuning (--skip-finetune)", flush=True)

    print("\n========== BENCHMARK CONCLUIDO ==========", flush=True)
    print("Resultados em: outputs/eeg/ciacnet_out/", flush=True)


if __name__ == "__main__":
    main()