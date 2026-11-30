#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Filtra uma sessao de captura HandMvNet e cria treino/val sem vazamento.

Entrada: pasta de `handmvnet_capture.py` com `frames/`, `labels.npz`, `meta.json`.

Saida:
    <saida>/
        treino/  frames/ labels.npz meta.json
        val/     frames/ labels.npz meta.json
        filtro.json

Filtros:
  1. 3D finito em todas as 21 juntas;
  2. raiz (wrist) a uma distancia plausivel do Kinect;
  3. todas as juntas a menos de `--max-extent-m` da raiz;
  4. comprimentos de osso dentro de uma faixa plausivel;
  5. erro mediano de reprojecao em cada vista abaixo de `--max-reproj-px`;
  6. sem salto temporal absurdo entre amostras consecutivas.

A lateralidade e' detectada com o MediaPipe no frame do Kinect e gravada em
`labels.npz["hand"]` (direita/esquerda/auto). O split treino/val e' TEMPORAL:
as ultimas amostras viram val, nunca um sorteio de frames vizinhos.

Uso:
    python src/mestradopy/tools/handmvnet_filter_dataset.py \
        --data F:\handmvnet\sessao_20261130_170120 \
        --saida F:\handmvnet\dataset_filtrado_20261130
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_SRC = Path(__file__).resolve().parents[1]
_ROOT = _SRC.parents[1]
for _p in (_SRC, _SRC / "core", _SRC / "vision"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Cadeia oficial MANO/MediaPipe (21 juntas).
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)
VIEW_NAMES = ("kinect", "aux0", "aux1")


def _carrega_sessao(data: Path):
    labels = np.load(data / "labels.npz", allow_pickle=True)
    meta = {}
    if (data / "meta.json").is_file():
        meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    return labels, meta


def _reproj_mediana(j3d_mm, j2d, intrinsics, extrinsics):
    """Erro de reprojecao mediano (px) por vista."""
    x = np.asarray(j3d_mm, np.float64) / 1000.0
    errs = []
    for v in range(int(np.asarray(intrinsics).shape[0])):
        k = np.asarray(intrinsics[v], np.float64)
        if v == 0:
            xc = x
        else:
            e = np.asarray(extrinsics[v], np.float64)
            xc = x @ e[:3, :3].T + e[:3, 3]
        z = xc[:, 2]
        if not np.isfinite(z).all() or np.any(np.abs(z) < 1e-6):
            errs.append(float("inf"))
            continue
        uv = (k @ xc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        d = np.linalg.norm(uv - np.asarray(j2d[v], np.float64), axis=1)
        errs.append(float(np.nanmedian(d)))
    return errs


def _bones_ok(j3d_m):
    comprimentos = np.linalg.norm(
        j3d_m[[b for b, _ in BONES], :] - j3d_m[[e for _, e in BONES], :],
        axis=1)
    return np.isfinite(comprimentos).all() and bool(
        ((comprimentos > 0.005) & (comprimentos < 0.16)).all())


def _detecta_lados(data: Path, n: int):
    """Lateralidade majoritaria por amostra, pelo frame RGB do Kinect."""
    from kinect_imu_groundtruth import (
        MEDIAPIPE_KINECT_HANDEDNESS_FLIP, KinectHandTracker,
        criar_hand_landmarker, ensure_hand_model)
    import mediapipe as mp

    detector, _ = criar_hand_landmarker(ensure_hand_model(), gpu=False)
    lados = []
    try:
        for i in range(n):
            img = cv2.imread(str(data / "frames" / f"{i:06d}_0.jpg"))
            if img is None:
                lados.append("")
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            imagem = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            resultado = detector.detect(imagem)
            lado = KinectHandTracker._handedness_of(
                resultado, 0, MEDIAPIPE_KINECT_HANDEDNESS_FLIP)
            lados.append(lado)
    finally:
        detector.close()
    nomes = {"right": "direita", "left": "esquerda", "": "auto"}
    return np.asarray([nomes.get(x, "auto") for x in lados], dtype=object)


def _copia_sessao(destino: Path, frames_origem: Path, labels, indices,
                  source_meta: dict):
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "frames").mkdir(exist_ok=True)
    for novo, origem in enumerate(indices):
        for v in range(int(labels["joints_2d"].shape[1])):
            shutil.copy2(frames_origem / f"{int(origem):06d}_{v}.jpg",
                         destino / "frames" / f"{novo:06d}_{v}.jpg")
    np.savez_compressed(
        destino / "labels.npz",
        joints_2d=labels["joints_2d"][indices],
        joints_3d=labels["joints_3d"][indices],
        bboxes=labels["bboxes"][indices],
        intrinsics=labels["intrinsics"],
        extrinsics=labels["extrinsics"],
        valid=labels["valid"][indices],
        hand=labels["hand"][indices],
        timestamps=labels["timestamps"][indices],
    )
    meta = dict(source_meta)
    meta["n_samples"] = int(len(indices))
    meta["source_indices"] = [int(i) for i in indices]
    meta["note"] = ("pseudo-label 3D por triangulacao MediaPipe; nao e' "
                    "ground truth absoluto")
    (destino / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-reproj-px", type=float, default=30.0)
    ap.add_argument("--min-root-m", type=float, default=0.15)
    ap.add_argument("--max-root-m", type=float, default=1.60)
    ap.add_argument("--max-extent-m", type=float, default=0.30)
    ap.add_argument("--max-jump-m", type=float, default=0.30)
    ap.add_argument("--sem-lado", action="store_true",
                    help="nao roda MediaPipe para detectar direita/esquerda")
    args = ap.parse_args()

    labels, source_meta = _carrega_sessao(args.data)
    j3 = np.asarray(labels["joints_3d"], np.float64)
    j2 = np.asarray(labels["joints_2d"], np.float64)
    k = np.asarray(labels["intrinsics"], np.float64)
    e = np.asarray(labels["extrinsics"], np.float64)
    ts = np.asarray(labels["timestamps"], np.float64)
    n = len(j3)
    if n == 0:
        raise SystemExit("sessao vazia")

    keep = np.ones(n, dtype=bool)
    motivos = Counter()
    for i in range(n):
        x = j3[i]
        if not np.isfinite(x).all():
            keep[i] = False; motivos["3d_nao_finito"] += 1; continue
        x_m = x / 1000.0
        raiz = x_m[0]
        dist_raiz = float(np.linalg.norm(raiz))
        if not (args.min_root_m <= dist_raiz <= args.max_root_m):
            keep[i] = False; motivos["raiz_fora_de_faixa"] += 1; continue
        extensao = float(np.nanmax(np.linalg.norm(x_m - raiz, axis=1)))
        if extensao > args.max_extent_m:
            keep[i] = False; motivos["extensao_da_mao"] += 1; continue
        if not _bones_ok(x_m):
            keep[i] = False; motivos["comprimento_de_osso"] += 1; continue
        erros = _reproj_mediana(x, j2[i], k, e)
        if not np.isfinite(erros).all() or max(erros) > args.max_reproj_px:
            keep[i] = False; motivos["reprojecao_alta"] += 1; continue

    # Salto temporal entre amostras consecutivas mantidas.
    idx = np.flatnonzero(keep)
    if len(idx) > 1:
        dt = np.diff(ts[idx])
        dist = np.linalg.norm(
            (j3[idx[1:], 0, :] - j3[idx[:-1], 0, :]) / 1000.0, axis=1)
        saltos = (dt < 0.5) & (dist > args.max_jump_m)
        for pos in np.flatnonzero(saltos):
            keep[idx[pos + 1]] = False
        motivos["salto_temporal"] += int(saltos.sum())

    idx = np.flatnonzero(keep)
    if len(idx) < 30:
        raise SystemExit(f"sobraram poucas amostras ({len(idx)}); "
                         f"motivos={dict(motivos)}")
    lado_fonte = str(source_meta.get("side", "auto")).strip().lower()
    if lado_fonte in ("direita", "esquerda"):
        # Captura com --lado explicito e' mais confiavel que o rotulo do
        # MediaPipe: quando a captura foi de UMA mao, todas as amostras sao
        # daquele lado (o detector erra por causa do espelhamento).
        lados = np.asarray([lado_fonte] * n, dtype=object)
    elif not args.sem_lado:
        lados = _detecta_lados(args.data, n)
    else:
        lados = np.asarray(["auto"] * n, dtype=object)
    labels_filtrado = {chave: np.asarray(labels[chave]) for chave in labels.files}
    labels_filtrado["hand"] = lados

    n_val = max(1, int(round(args.val_frac * len(idx))))
    idx_treino = idx[:-n_val]
    idx_val = idx[-n_val:]
    args.saida.mkdir(parents=True, exist_ok=True)
    _copia_sessao(args.saida / "treino", args.data / "frames",
                  labels_filtrado, idx_treino, source_meta)
    _copia_sessao(args.saida / "val", args.data / "frames",
                  labels_filtrado, idx_val, source_meta)
    relatorio = {
        "data_origem": str(args.data),
        "n_original": int(n),
        "n_mantidas": int(len(idx)),
        "n_removidas": int(n - len(idx)),
        "motivos": dict(motivos),
        "n_treino": int(len(idx_treino)),
        "n_val": int(len(idx_val)),
        "lado": dict(Counter(lados[idx].tolist())),
        "val_frac": float(args.val_frac),
        "split": "temporal (ultimas amostras = val)",
        "criterios": {
            "max_reproj_px": args.max_reproj_px,
            "raiz_m": [args.min_root_m, args.max_root_m],
            "max_extent_m": args.max_extent_m,
            "max_jump_m": args.max_jump_m,
        },
    }
    (args.saida / "filtro.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))
    print(f"\nOK: dataset filtrado em {args.saida}")


if __name__ == "__main__":
    main()
