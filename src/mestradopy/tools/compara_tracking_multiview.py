#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ferramenta de demonstração: Triangulação 3 vistas (Kinect RGB + Aux 0 + Aux 1).

Abre as 3 câmeras, detecta landmarks com MediaPipe, triangula em 3D
usando a nova função triangulate_three_views, e mostra:
- Janela do Kinect RGB com esqueletos projetados (verde=Kinect, vermelho=aux0, magenta=aux1)
- Métricas em tempo real: erro de reprojeção, método usado, pontos válidos
- Log CSV com métricas por frame

Uso:
    .venv\Scripts\python.exe tools/compara_tracking_multiview.py

Teclas:
    ESPAÇO - Pausa/continua
    Q/ESC - Sai
    S - Salva frame atual
"""

import os
import sys
import argparse
import time
import csv
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np

# Adiciona o diretório raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from kinect_imu_groundtruth import (
    KinectHandTracker,
    CameraAlignment,
    triangulate_three_views,
    AuxCameraView,
    desenhar_esqueleto_projetado,
    mascara_dentro_do_frame,
    transform_auxiliary_frame,
    AUXILIARY_MIRROR_HORIZONTAL,
    AUX_CAMERA_INDICES,
    indices_auxiliares_automaticos,
    nome_auxiliar,
)


# Configurações
WINDOW_NAME = "Triangulacao 3 Vistas - Kinect + Aux0 + Aux1"
CSV_LOG_PATH = Path(__file__).parent / "triangulacao_3view_log.csv"
MAX_FPS_HISTORY = 60
TARGET_AUX_INDICES = (0, 1)  # Índices das auxiliares a usar


class MetricsLogger:
    """Logger de métricas para CSV."""
    
    def __init__(self, path):
        self.path = path
        self.file = None
        self.writer = None
        self.frame_count = 0
    
    def open(self):
        self.file = open(self.path, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            'frame', 'timestamp', 'method', 'n_valid', 'views_used',
            'reproj_median_kin', 'reproj_median_aux0', 'reproj_median_aux1',
            'max_reproj_px', 'fps'
        ])
        self.file.flush()
    
    def log(self, frame_idx, timestamp, info, fps):
        if self.writer is None:
            return
        
        method = info.get('method', 'failed')
        n_valid = info.get('n_valid', 0)
        views_used = str(info.get('views_used', []))
        reproj = info.get('reproj_errors_median_px', [])
        max_reproj = info.get('max_reproj_error_px', 0.0)
        
        r_kin = reproj[0] if len(reproj) > 0 and not np.isnan(reproj[0]) else ''
        r_aux0 = reproj[1] if len(reproj) > 1 and not np.isnan(reproj[1]) else ''
        r_aux1 = reproj[2] if len(reproj) > 2 and not np.isnan(reproj[2]) else ''
        
        self.writer.writerow([
            frame_idx, f'{timestamp:.3f}', method, n_valid, views_used,
            r_kin, r_aux0, r_aux1,
            f'{max_reproj:.2f}' if max_reproj else '',
            f'{fps:.1f}'
        ])
        self.frame_count += 1
        if self.frame_count % 30 == 0:
            self.file.flush()
    
    def close(self):
        if self.file:
            self.file.flush()
            self.file.close()


def open_aux_cameras(indices, largura=1280, altura=720, fps=30):
    """Abre as câmeras auxiliares pelo índice."""
    caps = {}
    for idx in indices:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            # Configura resolução 1280x720 @ 30fps
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(largura))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(altura))
            cap.set(cv2.CAP_PROP_FPS, int(fps))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"  Aux {idx} ({nome_auxiliar(idx)}): {actual_w}x{actual_h} @ {cap.get(cv2.CAP_PROP_FPS):.0f}fps")
            caps[idx] = cap
        else:
            print(f"  AVISO: Não conseguiu abrir câmera auxiliar {idx}")
    return caps


class AuxDetectionWorker:
    """Thread propria para detectar uma camera auxiliar.

    Cada thread tem o SEU detector/timestamp do MediaPipe (o detector nao e'
    reentrante). O loop principal envia o frame mais novo; se ainda nao houver
    resultado, usa o ultimo disponivel (zero-order hold). O Kinect continua na
    thread principal, evitando disputa pelo mapper/depth.
    """

    def __init__(self, tracker, index):
        self.tracker = tracker
        self.index = int(index)
        self._frame = None
        self._latest = []
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._ready = threading.Event()
        self._running = True
        self._erro = None
        self.thread = threading.Thread(target=self._run, daemon=True,
                                       name=f"aux-detect-{self.index}")
        self.thread.start()

    def submit(self, frame):
        if frame is None:
            return
        with self._lock:
            self._frame = frame
        self._event.set()

    def _run(self):
        while self._running:
            self._event.wait(0.05)
            with self._lock:
                frame = self._frame
                self._frame = None
                self._event.clear()
            if frame is None:
                continue
            try:
                resultado = self.tracker.detect_auxiliary_hands(
                    frame, aux_index=self.index)
                with self._lock:
                    self._latest = list(resultado or [])
            except Exception as exc:
                self._erro = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._latest = []
            self._ready.set()

    def latest(self):
        with self._lock:
            return list(self._latest or [])

    def wait_ready(self, timeout=1.0):
        return self._ready.wait(timeout)

    def stop(self):
        self._running = False
        self._event.set()
        self.thread.join(timeout=1.0)


def read_aux_frames(caps):
    """Lê frames de todas as câmeras auxiliares."""
    frames = {}
    for idx, cap in caps.items():
        ret, frame = cap.read()
        if ret and frame is not None:
            if AUXILIARY_MIRROR_HORIZONTAL:
                frame = cv2.flip(frame, 1)
            frames[idx] = frame
        else:
            frames[idx] = None
    return frames




def _landmarks_de_entrada(entrada):
    """Aceita landmark list do MediaPipe OU dict {'landmarks': [...]}.

    `detect_hands_all` (Kinect) devolve dict com 'side'/'landmarks'; 
    `detect_auxiliary_hands_all` devolve diretamente listas de landmarks.
    O demo antigo assumia dict para as auxiliares e quebrava com 
    'list indices must be integers'.
    """
    if entrada is None:
        return None
    if isinstance(entrada, dict):
        return entrada.get('landmarks')
    return entrada


def get_landmarks_pixels(tracker, color_frame, depth_frame, aux_frames,
                         alignment, want_side=None, aux_hands_override=None):
    
    # Kinect
    kinect_color, kinect_hands = tracker.detect_hands_all(color_frame, depth_frame)
    
    # Escolhe a mão desejada (se want_side especificado). Com lado explicito
    # NAO cai para a primeira mao: se o detector viu so' a mao oposta, a
    # amostra deve ser descartada (senao as vistas triangulam maos diferentes).
    kinect_landmarks = None
    if kinect_hands:
        if want_side:
            for hand in kinect_hands:
                if hand['side'] == want_side:
                    kinect_landmarks = _landmarks_de_entrada(hand)
                    break
        else:
            kinect_landmarks = _landmarks_de_entrada(kinect_hands[0])
    
    kinect_pixels = None
    if kinect_landmarks:
        kinect_pixels = np.array([
            (lm.x * tracker.color_width, lm.y * tracker.color_height)
            for lm in kinect_landmarks
        ], dtype=np.float64)
    
    # Auxiliares
    aux_pixels = {}
    aux_hands_all = dict(aux_hands_override or {})
    if not aux_hands_all:
        for idx, frame in aux_frames.items():
            if frame is None:
                continue
            # `want_side` aqui e' essencial: detectar todas e pegar hands[0]
            # fazia cada vista escolher uma mao diferente quando as DUAS
            # apareciam, e a triangulacao virava lixo (dataset de 30/11/2026).
            hands = tracker.detect_auxiliary_hands(
                frame, aux_index=int(idx), want_side=want_side)
            aux_hands_all[idx] = list(hands or [])
    for idx, hands in aux_hands_all.items():
        if hands:
            landmarks = _landmarks_de_entrada(hands[0])
            view = alignment.aux_view(idx)
            if view and landmarks:
                aux_pixels[idx] = view.pixels(landmarks)
    return {
        'kinect': kinect_pixels,
        'aux': aux_pixels,
        'kinect_hands': kinect_hands,
        'aux_hands': aux_hands_all,
        'kinect_color': kinect_color,
    }


def draw_overlay(kinect_color, detections, triang_info, alignment, tracker, fps):
    """Desenha overlays na imagem do Kinect."""
    frame = kinect_color.copy()
    
    # Esqueleto do Kinect (verde)
    if detections['kinect_hands']:
        for hand in detections['kinect_hands']:
            landmarks = hand['landmarks']
            pixels = np.array([
                (lm.x * tracker.color_width, lm.y * tracker.color_height)
                for lm in landmarks
            ], dtype=np.float64)
            desenhar_esqueleto_projetado(frame, pixels, cor_nos=(0, 255, 0), cor_linhas=(0, 200, 0),
                                         rotulo="Kinect", raio=3, espessura=2)
    
    # Esqueletos das auxiliares projetados
    colors = {0: (0, 0, 255), 1: (255, 0, 255)}  # aux0=vermelho, aux1=magenta
    labels = {0: "Aux0", 1: "Aux1"}
    
    for idx, hands in detections['aux_hands'].items():
        if not hands:
            continue
        view = alignment.aux_view(idx)
        if view is None:
            continue
        
        landmarks = _landmarks_de_entrada(hands[0])
        aux_px = view.pixels(landmarks)
        
        # Projeta para Kinect usando a triangulação 3D se disponível
        if 'triang_3d' in triang_info and triang_info['triang_3d'] is not None:
            pts3d = triang_info['triang_3d']
            valid = triang_info['valid_mask']
            if valid.any():
                # Projeta pontos 3D para Kinect
                projected, _ = cv2.projectPoints(
                    np.nan_to_num(pts3d).reshape(-1, 1, 3),
                    np.zeros(3), np.zeros(3),
                    alignment.kinect_matrix, alignment.kinect_dist
                )
                kinect_proj = projected.reshape(-1, 2)
                kinect_proj[~valid] = np.nan
                desenhar_esqueleto_projetado(frame, kinect_proj, 
                                             cor_nos=colors.get(idx, (255, 255, 0)),
                                             cor_linhas=tuple(c//2 for c in colors.get(idx, (255, 255, 0))),
                                             rotulo=f"{labels.get(idx, f'Aux{idx}')} 3D", raio=3, espessura=2)
        else:
            # Fallback: projeção stereo simples com profundidade nominal
            depth_guess = 1.0
            if hasattr(tracker, 'last_hand_depth_m') and tracker.last_hand_depth_m:
                depth_guess = tracker.last_hand_depth_m
            kinect_proj = alignment.auxiliary_to_kinect_stereo(aux_px.reshape(-1, 2), [depth_guess])
            if kinect_proj is not None:
                desenhar_esqueleto_projetado(frame, kinect_proj,
                                             cor_nos=colors.get(idx, (255, 255, 0)),
                                             cor_linhas=tuple(c//2 for c in colors.get(idx, (255, 255, 0))),
                                             rotulo=f"{labels.get(idx, f'Aux{idx}')} 2D", raio=3, espessura=2)
    
    # Info de triangulação
    method = triang_info.get('method', 'failed')
    n_valid = triang_info.get('n_valid', 0)
    views = triang_info.get('views_used', [])
    max_reproj = triang_info.get('max_reproj_error_px', 0)
    
    y0 = 30
    cv2.putText(frame, f"Método: {method}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Pontos válidos: {n_valid}/21", (10, y0+25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Vistas: {views}", (10, y0+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    cv2.putText(frame, f"Max reproj: {max_reproj:.1f}px", (10, y0+75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, y0+100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Erros de reprojeção por vista
    reproj = triang_info.get('reproj_errors_median_px', [])
    if len(reproj) > 0:
        names = ['Kinect', 'Aux0', 'Aux1']
        for i, err in enumerate(reproj):
            if not np.isnan(err):
                cv2.putText(frame, f"  {names[i]}: {err:.1f}px", (10, y0+125+i*20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    
    return frame


def parse_args():
    ap = argparse.ArgumentParser(description="Demo triangulacao 3 vistas")
    ap.add_argument("--aux-width", type=int,
                    default=int(os.environ.get("DSH_AUX_WIDTH", "1280")))
    ap.add_argument("--aux-height", type=int,
                    default=int(os.environ.get("DSH_AUX_HEIGHT", "720")))
    ap.add_argument("--aux-fps", type=int,
                    default=int(os.environ.get("DSH_AUX_FPS", "30")))
    ap.add_argument("--duracao", type=float, default=0.0)
    ap.add_argument("--tri-iter", type=int, default=1,
                    help="iteracoes do refinamento Huber da triangulacao (0=DLT puro)")
    return ap.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("DEMONSTRAÇÃO: Triangulação 3 Vistas (Kinect + Aux0 + Aux1)")
    print("=" * 60)
    
    # 1. Inicializa Kinect e alinhamento
    print("\n[1/4] Inicializando Kinect...")
    aux_indices = indices_auxiliares_automaticos()
    if not aux_indices:
        print("  Usando índices padrão:", AUX_CAMERA_INDICES)
        aux_indices = AUX_CAMERA_INDICES
    else:
        print(f"  Câmeras auxiliares detectadas: {aux_indices}")
    
    # Usa apenas as 2 primeiras
    aux_indices = aux_indices[:2]
    print(f"  Usando auxiliares: {aux_indices} ({[nome_auxiliar(i) for i in aux_indices]})")
    
    tracker = KinectHandTracker(aux_indices=aux_indices)
    print("  Kinect OK")
    
    # 2. Carrega alinhamento (calibração estéreo)
    print("\n[2/4] Carregando calibração estéreo...")
    alignment = CameraAlignment(aux_indices=aux_indices)
    
    # Verifica calibrações
    for idx in aux_indices:
        view = alignment.aux_view(idx)
        if view and view.usable:
            print(f"  Aux {idx} ({nome_auxiliar(idx)}): RMS={view.rms:.2f}px - OK")
        else:
            print(f"  Aux {idx}: SEM CALIBRAÇÃO ESTÉREO USÁVEL")
    
    if alignment.kinect_matrix is None:
        print("  ERRO: Kinect sem matriz intrínseca!")
        return 1
    
    # 3. Abre câmeras auxiliares
    print(f"\n[3/4] Abrindo câmeras auxiliares ({args.aux_width}x{args.aux_height} @ {args.aux_fps} fps)...")
    aux_caps = open_aux_cameras(aux_indices, args.aux_width, args.aux_height, args.aux_fps)

    # Threads de deteccao das auxiliares: o Kinect fica no loop principal.
    aux_workers = {}
    if str(os.environ.get("DSH_DEMO_AUX_THREADS", "1")).strip().lower() not in ("0", "false", "no", "off"):
        for idx in aux_indices:
            aux_workers[int(idx)] = AuxDetectionWorker(tracker, int(idx))
        print(f"  Deteccao paralela: {len(aux_workers)} threads auxiliares", flush=True)
    if len(aux_caps) < 2:
        print("  AVISO: Menos de 2 auxiliares abertas - funcionalidade limitada")
    
    # 4. Prepara logger
    print("\n[4/4] Preparando log CSV...")
    logger = MetricsLogger(CSV_LOG_PATH)
    logger.open()
    print(f"  Log: {CSV_LOG_PATH}")
    
    print("\n" + "=" * 60)
    print("INICIANDO LOOP PRINCIPAL - Pressione Q/ESC para sair")
    print("=" * 60)
    
    # Loop principal
    paused = False
    frame_idx = 0
    fps_history = deque(maxlen=MAX_FPS_HISTORY)
    last_time = time.time()
    t_loop_start = time.perf_counter()
    
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)
    
    try:
        while True:
            loop_start = time.time()
            
            if not paused:
                # Captura frames
                t_cap0 = time.perf_counter()
                color_frame, depth_frame = tracker.frames()
                if color_frame is None:
                    time.sleep(0.01)
                    continue
                
                aux_frames = read_aux_frames(aux_caps)
                for idx, frame in aux_frames.items():
                    if idx in aux_workers:
                        aux_workers[idx].submit(frame)
                aux_hands_override = None
                if aux_workers:
                    for worker in aux_workers.values():
                        worker.wait_ready(0.5)
                    aux_hands_override = {i: w.latest() for i, w in aux_workers.items()}
                t_cap = time.perf_counter() - t_cap0
                
                # Detecta landmarks
                want_side = None  # None = primeira mão detectada
                t_det0 = time.perf_counter()
                detections = get_landmarks_pixels(
                    tracker, color_frame, depth_frame, aux_frames, alignment, want_side,
                    aux_hands_override=aux_hands_override
                )
                
                t_det = time.perf_counter() - t_det0
                # Prepara pixels para triangulação
                kinect_px = detections['kinect']
                aux0_px = detections['aux'].get(aux_indices[0]) if len(aux_indices) > 0 else None
                aux1_px = detections['aux'].get(aux_indices[1]) if len(aux_indices) > 1 else None
                
                # Triangulação 3 vistas
                triang_info = {'method': 'no_detection', 'n_valid': 0, 'views_used': []}
                
                t_tri0 = time.perf_counter()
                if kinect_px is not None or aux0_px is not None or aux1_px is not None:
                    pts3d, mask, info = triangulate_three_views(
                        alignment, kinect_px, aux0_px, aux1_px,
                        aux_indices=aux_indices,
                        min_valid_points=5,
                        max_reproj_error_px=15.0,
                        ransac_iters=args.tri_iter
                    )
                    triang_info = info
                    if pts3d is not None:
                        triang_info['triang_3d'] = pts3d
                        triang_info['valid_mask'] = mask
                t_tri = time.perf_counter() - t_tri0
                
                # Calcula FPS
                now = time.time()
                dt = now - last_time
                last_time = now
                fps = 1.0 / dt if dt > 0 else 0
                fps_history.append(fps)
                avg_fps = np.mean(fps_history) if fps_history else fps
                if frame_idx % 30 == 0:
                    rois = getattr(tracker, "_roi_mediapipe", {})
                    print(f"[demo] frame={frame_idx} fps_inst={fps:.1f} "
                          f"fps_medio={avg_fps:.1f} metodo={triang_info.get('method')} "
                          f"validos={triang_info.get('n_valid', 0)} "
                          f"cap={t_cap*1000:.1f}ms det={t_det*1000:.1f}ms "
                          f"tri={t_tri*1000:.1f}ms "
                          f"roi={ {k: (int(v[2]-v[0]), int(v[3]-v[1])) for k,v in rois.items()} }", flush=True)
                
                # Desenha overlay
                t_over0 = time.perf_counter()
                display_frame = draw_overlay(
                    detections['kinect_color'], detections, triang_info, alignment, tracker, avg_fps
                )
                t_over = time.perf_counter() - t_over0
                
                # Log
                t_log0 = time.perf_counter()
                logger.log(frame_idx, time.time(), triang_info, avg_fps)
                t_log = time.perf_counter() - t_log0
                frame_idx += 1
                if args.duracao > 0 and (time.perf_counter() - t_loop_start) >= args.duracao:
                    print(f"[demo] duracao {args.duracao:g}s atingida", flush=True)
                    break
            
            # Mostra frame
            t_show0 = time.perf_counter()
            cv2.imshow(WINDOW_NAME, display_frame)
            t_show = time.perf_counter() - t_show0
            
            # Teclas
            t_wait0 = time.perf_counter()
            key = cv2.waitKey(1 if not paused else 100) & 0xFF
            t_wait = time.perf_counter() - t_wait0
            if frame_idx % 30 == 0:
                print(f"[perf] cap={t_cap*1000:.1f} det={t_det*1000:.1f} "
                      f"tri={t_tri*1000:.1f} over={t_over*1000:.1f} "
                      f"log={t_log*1000:.1f} show={t_show*1000:.1f} "
                      f"wait={t_wait*1000:.1f}", flush=True)
            if key in (ord('q'), ord('Q'), 27):  # Q ou ESC
                break
            elif key == ord(' '):  # Espaço - pausa
                paused = not paused
                print(f"{'PAUSADO' if paused else 'CONTINUANDO'}")
            elif key == ord('s'):  # Salva frame
                fname = f"frame_{frame_idx:06d}.png"
                cv2.imwrite(fname, display_frame)
                print(f"Frame salvo: {fname}")
    
    finally:
        # Cleanup
        print("\nFinalizando...")
        for worker in aux_workers.values():
            worker.stop()
        tracker.close()
        for cap in aux_caps.values():
            cap.release()
        cv2.destroyAllWindows()
        logger.close()
        print(f"Log salvo em: {CSV_LOG_PATH}")
        print(f"Frames processados: {frame_idx}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
