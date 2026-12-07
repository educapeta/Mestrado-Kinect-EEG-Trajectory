"""Deteccao offline de maos (MediaPipe) nos videos auxiliares de uma sessao.

Analise independente da sessao teste de 01/12/2026 (Claude). Nao altera o
paradigma: so le os videos gravados (`aux0.mp4`, `aux1.mp4`) e os timestamps e
salva, por quadro, as ate' 2 maos detectadas (21 landmarks em px, lado, score).

Uso:
    .venv\\Scripts\\python.exe scripts\\analise_sessao_0112\\detecta_maos_videos.py \
        --videos gravacoes\\gravacao_MEMI_S01_s1_20261201_151734_videos --view aux0 \
        --out outputs\\visao\\avaliacao_151734_claude
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
MODELO = RAIZ / "assets" / "models" / "hand_landmarker.task"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--view", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.5,
                    help="mesmo limiar das auxiliares no tracking (0,5)")
    args = ap.parse_args()

    vdir = Path(args.videos)
    ts = pd.read_csv(vdir / f"timestamps_{args.view}.csv")
    cap = cv2.VideoCapture(str(vdir / f"{args.view}.mp4"))
    n = len(ts)
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODELO)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=args.conf,
        min_hand_presence_confidence=args.conf,
    )
    det = mp.tasks.vision.HandLandmarker.create_from_options(opts)
    lm = np.full((n, 2, 21, 2), np.nan, np.float32)
    lado = np.zeros((n, 2), np.int8)          # 1=Right, 2=Left (rotulo MediaPipe)
    score = np.zeros((n, 2), np.float32)
    nmaos = np.zeros(n, np.int8)
    ms = np.zeros(n, np.float32)
    h = w = None
    t0 = time.perf_counter()
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            print(f"fim do video em {i}/{n}")
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        a = time.perf_counter()
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        ms[i] = (time.perf_counter() - a) * 1e3
        k = 0
        for marcos, hand in zip(res.hand_landmarks or [], res.handedness or []):
            if k >= 2:
                break
            lm[i, k] = [(p.x * w, p.y * h) for p in marcos]
            lado[i, k] = 1 if hand[0].category_name == "Right" else 2
            score[i, k] = hand[0].score
            k += 1
        nmaos[i] = k
        if i % 1000 == 0:
            el = time.perf_counter() - t0
            print(f"{args.view}: {i}/{n} ({el:.0f} s; mediapipe {np.median(ms[:i+1]):.1f} ms)",
                  flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"maos_{args.view}.npz", t=ts.monotonic_s.values,
                        lm=lm, lado=lado, score=score, nmaos=nmaos, ms=ms,
                        size=np.array([w, h]))
    print(f"{args.view}: ok, {n} quadros em {time.perf_counter() - t0:.0f} s; "
          f">=1 mao em {np.mean(nmaos > 0):.1%}")


if __name__ == "__main__":
    main()
