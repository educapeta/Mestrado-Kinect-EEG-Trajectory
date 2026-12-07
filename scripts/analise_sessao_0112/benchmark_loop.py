"""Custo por etapa do loop de tracking (offline, com quadros reais da sessao).

Reproduz, em serie e no mesmo PC, as etapas pesadas que o TrackingThread faz
a cada iteracao: MediaPipe Hands nas 2 auxiliares (720p) e no Kinect (1080p),
Pose (gate ATHENA, 2 vistas a cada 3 quadros), flip, e a escrita mp4v dos 3
videos. Nao mede a leitura das webcams nem o Kinect SDK (hardware em uso).
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
VID = RAIZ / "gravacoes" / "gravacao_MEMI_S01_s1_20261201_151734_videos"
OUT = RAIZ / "outputs" / "visao" / "avaliacao_151734_claude"
HAND = RAIZ / "assets" / "models" / "hand_landmarker.task"
POSE = RAIZ / "assets" / "models" / "pose_landmarker_lite.task"
N = 150
INICIO = 9000           # quadros no meio da sessao (ME/MI com mao em cena)


def quadros(nome, n=N, ini=INICIO):
    cap = cv2.VideoCapture(str(VID / nome))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ini)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out


def hand(video=True):
    o = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND)),
        running_mode=(mp.tasks.vision.RunningMode.VIDEO if video
                      else mp.tasks.vision.RunningMode.IMAGE),
        num_hands=2, min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    return mp.tasks.vision.HandLandmarker.create_from_options(o)


def pose():
    o = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1)
    return mp.tasks.vision.PoseLandmarker.create_from_options(o)


def mede(fn, itens):
    ts = []
    for k, x in enumerate(itens):
        a = time.perf_counter()
        fn(k, x)
        ts.append((time.perf_counter() - a) * 1e3)
    return float(np.median(ts[5:])), float(np.percentile(ts[5:], 90))


def main():
    aux = quadros("aux0.mp4")
    kin = quadros("kinect_rgb.mp4")
    res = {}
    h = hand()
    res["hands_aux_720p"] = mede(lambda k, f: h.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB,
                 data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), 33 * k + 1), aux)
    h2 = hand()
    res["hands_kinect_1080p_quadro_cheio"] = mede(lambda k, f: h2.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB,
                 data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), 33 * k + 1), kin)
    h3 = hand()
    roi = [f[300:900, 500:1400].copy() for f in kin]
    res["hands_kinect_roi_900x600"] = mede(lambda k, f: h3.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB,
                 data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), 33 * k + 1), roi)
    p = pose()
    res["pose_aux_720p"] = mede(lambda k, f: p.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB,
                 data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), 33 * k + 1), aux)
    res["flip_720p"] = mede(lambda k, f: cv2.flip(f, 1), aux)
    tmp = Path(tempfile.mkdtemp())
    for nome, fr in (("mp4v_1080p", kin), ("mp4v_720p", aux)):
        hh, ww = fr[0].shape[:2]
        wr = cv2.VideoWriter(str(tmp / f"{nome}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (ww, hh))
        res[f"escrita_{nome}"] = mede(lambda k, f: wr.write(f), fr)
        wr.release()
        wr = cv2.VideoWriter(str(tmp / f"{nome}.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                             10.0, (ww, hh))
        res[f"escrita_mjpg_{nome[5:]}"] = mede(lambda k, f: wr.write(f), fr)
        wr.release()
    med = {k: v[0] for k, v in res.items()}
    total = (2 * med["hands_aux_720p"] + med["hands_kinect_roi_900x600"]
             + (2 / 3) * med["pose_aux_720p"] + 2 * med["flip_720p"]
             + med["escrita_mp4v_1080p"] + 2 * med["escrita_mp4v_720p"])
    sem_video = total - med["escrita_mp4v_1080p"] - 2 * med["escrita_mp4v_720p"]
    res["_soma_serial_ms"] = total
    res["_soma_sem_gravar_video_ms"] = sem_video
    res["_hz_serial"] = 1000 / total
    res["_hz_sem_video"] = 1000 / sem_video
    (OUT / "benchmark_loop.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
