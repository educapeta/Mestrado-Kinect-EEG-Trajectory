#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analisa a sincronizacao EEG <-> video <-> IMU pela fase de palmas.

Entrada:
  - JSON de eventos da sessao (marcadores 785 da fase de palmas);
  - CSV de movimento (t_mono_s + IMU_L/R_acc_*);
  - pasta de videos opcional (timestamps_*.csv escritos pelo VideoRecorder).

Para cada palma, mede:
  - t do marcador EEG;
  - t do pico de aceleracao do IMU em uma janela ao redor do marcador;
  - t do frame de video mais proximo em cada vista;
  - delta (video/IMU - EEG).

Uso:
    python src/mestradopy/tools/analisa_sincronia_palma.py \
        --events outputs/eeg/..._eventos.json \
        --motion outputs/eeg/..._movimento.csv \
        --videos-dir outputs/eeg/..._videos
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

CODE_SYNC_CLAP = 785
JANELA_S = 1.0


def _carrega_eventos(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    eventos = data.get("eventos") if isinstance(data, dict) else data
    if not isinstance(eventos, list):
        raise SystemExit(f"JSON sem lista de eventos: {path}")
    return [e for e in eventos if int(e.get("code", -1)) == CODE_SYNC_CLAP]


def _carrega_movimento(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["t_mono_s"])
            except (KeyError, ValueError):
                continue
            acc = {}
            for lado in ("L", "R"):
                try:
                    ax = float(r[f"IMU_{lado}_acc_x_g"])
                    ay = float(r[f"IMU_{lado}_acc_y_g"])
                    az = float(r[f"IMU_{lado}_acc_z_g"])
                except (KeyError, ValueError):
                    continue
                if np.isfinite([ax, ay, az]).all():
                    acc[lado] = (ax, ay, az)
            if acc:
                rows.append({"t": t, "acc": acc})
    return rows


def _pico_imu(rows, t_ref, janela=JANELA_S):
    """Pico de |acc| (norma) ao redor do marcador, por lado."""
    cand = [r for r in rows if abs(r["t"] - t_ref) <= janela]
    out = {}
    for lado in ("L", "R"):
        vals = [(r["t"], float(np.linalg.norm(r["acc"][lado])))
                for r in cand if lado in r["acc"]]
        if vals:
            t_pico, _ = max(vals, key=lambda item: item[1])
            out[lado] = t_pico
    return out


def _timestamps_video(videos_dir: Path) -> Dict[str, List[float]]:
    out = {}
    if not videos_dir.is_dir():
        return out
    for p in sorted(videos_dir.glob("timestamps_*.csv")):
        valores = []
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    valores.append(float(r["monotonic_s"]))
                except (KeyError, ValueError):
                    try:
                        valores.append(float(r.get("t_mono_s", "")))
                    except (TypeError, ValueError):
                        continue
        if valores:
            out[p.stem.replace("timestamps_", "")] = valores
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--motion", type=Path, required=True)
    ap.add_argument("--videos-dir", type=Path, default=None)
    ap.add_argument("--saida", type=Path, default=None)
    args = ap.parse_args()
    out = args.saida or args.events.with_name(args.events.stem + "_sync")
    out.mkdir(parents=True, exist_ok=True)

    eventos = _carrega_eventos(args.events)
    mov = _carrega_movimento(args.motion)
    videos = _timestamps_video(args.videos_dir) if args.videos_dir else {}
    resultado = []
    for i, ev in enumerate(eventos, start=1):
        t_eeg = float(ev.get("monotonic_s", float("nan")))
        item = {"palma": i, "t_eeg_s": t_eeg,
                "sample_index": ev.get("sample_index")}
        for lado, t_imu in _pico_imu(mov, t_eeg).items():
            item[f"delta_imu_{lado}_ms"] = round((t_imu - t_eeg) * 1000.0, 2)
        for vista, tempos in videos.items():
            if not tempos:
                continue
            arr = np.asarray(tempos, dtype=np.float64)
            idx = int(np.nanargmin(np.abs(arr - t_eeg)))
            item[f"frame_{vista}"] = idx
            item[f"delta_{vista}_ms"] = round((float(arr[idx]) - t_eeg) * 1000.0, 2)
        resultado.append(item)

    payload = {
        "events": str(args.events),
        "motion": str(args.motion),
        "videos_dir": str(args.videos_dir) if args.videos_dir else None,
        "n_palmas": len(resultado),
        "janela_imu_s": JANELA_S,
        "palmas": resultado,
        "nota": ("delta positivo = video/IMU depois do marcador EEG. "
                 "O video tem resolucao de 1/FPS; o IMU tem resolucao de "
                 "1/MOTION_HZ. Use o IMU para o offset fino."),
    }
    (out / "sync_palma.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nsaida: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
