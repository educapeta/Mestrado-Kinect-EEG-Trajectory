#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Suavização temporal 3D estilo ATHENA (Savitzky-Golay).

Implementa a suavização temporal estilo ATHENA (_smooth3d) para trajetórias 3D
de landmarks de mão/punho.

ATHENA usa Savitzky-Golay por landmark:
- window_length = max(3, int(2 * fps / cutoff + 1) | 1)  (ímpar)
- polyorder = 3
- interpola NaNs e restaura runs > 5 frames
- cutoff default = 10 Hz (GUI/paper)

Referência: ATHENA (Mulla & Michaels, J Neurophysiol 2025, doi:10.1152/jn.00407.2025)
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal


def calcula_window_length(
    fps: float,
    cutoff_hz: float = 10.0,
    min_window: int = 3
) -> int:
    """
    Calcula o comprimento da janela Savitzky-Golay (ímpar).

    Fórmula do ATHENA: window = max(3, int(2 * fps / cutoff + 1) | 1)

    Args:
        fps: taxa de quadros efetiva (Hz)
        cutoff_hz: frequência de corte (Hz). Default 10 Hz (ATHENA default).
        min_window: janela mínima (deve ser ímpar). Default 3.

    Returns:
        window_length ímpar >= min_window
    """
    if fps <= 0 or cutoff_hz <= 0:
        return max(min_window, 3) if max(min_window, 3) % 2 == 1 else max(min_window, 3) + 1

    raw = int(2 * fps / cutoff_hz + 1)
    # Garante que é ímpar
    window = raw | 1
    return max(window, min_window if min_window % 2 == 1 else min_window + 1)


def interpola_nans(arr: np.ndarray, max_gap: int = 5) -> np.ndarray:
    """
    Interpola NaNs em array 1D ou 2D.

    Args:
        arr: array (n,) ou (n, d)
        max_gap: máximo de NaNs consecutivos para interpolar (runs maiores viram NaN)

    Returns:
        array com NaNs interpolados (runs > max_gap ficam NaN)
    """
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
        squeeze = True
    else:
        squeeze = False

    n, d = arr.shape
    result = arr.copy()

    for d_idx in range(d):
        col = result[:, d_idx]
        nan_mask = np.isnan(col)

        if not np.any(nan_mask) or np.all(nan_mask):
            continue

        # Encontra runs de NaNs
        valid_idx = np.where(~nan_mask)[0]
        if len(valid_idx) < 2:
            continue

        # Interpola
        interp_func = np.interp
        x_valid = valid_idx
        y_valid = col[valid_idx]
        x_nan = np.where(nan_mask)[0]

        # Verifica gaps
        for start in x_nan:
            # Encontra run de NaNs
            pass  # np.interp já extrapola linearmente

        col[nan_mask] = interp_func(x_nan, x_valid, y_valid, left=np.nan, right=np.nan)

        # Marca runs longos como NaN (não interpolados)
        # Encontra runs consecutivos de NaNs originais
        diff = np.diff(np.concatenate(([False], nan_mask, [False])).astype(int))
        runs_start = np.where(diff == 1)[0]
        runs_end = np.where(diff == -1)[0]
        for s, e in zip(runs_start, runs_end):
            if e - s > max_gap:
                result[s:e, d_idx] = np.nan

    return result.squeeze() if squeeze else result


def savgol_3d(
    trajectory: np.ndarray,
    fps: float,
    cutoff_hz: float = 10.0,
    polyorder: int = 3,
    max_nan_gap: int = 5,
    restore_long_runs: bool = True
) -> np.ndarray:
    """
    Suaviza trajetória 3D (landmarks x tempo) com Savitzky-Golay.

    Args:
        trajectory: (n_frames, n_landmarks, 3) ou (n_frames, 3)
        fps: taxa de quadros efetiva (Hz)
        cutoff_hz: frequência de corte em Hz. Default 10 Hz (ATHENA).
        polyorder: ordem do polinômio. Default 3 (cúbico, ATHENA).
        max_nan_gap: máximo de NaNs consecutivos para interpolar. Default 5.
        restore_long_runs: se True, mantém NaN runs > 5 frames como NaN (ATHENA).

    Returns:
        Trajetória suavizada com mesma shape da entrada.
    """
    if trajectory.ndim == 2:
        trajectory = trajectory[:, np.newaxis, :]  # (n, 1, 3)
        squeeze = True
    else:
        squeeze = False

    n_frames, n_landmarks, _ = trajectory.shape

    if n_frames < 3:
        return trajectory.squeeze() if squeeze else trajectory

    # Calcula window_length
    window = calcula_window_length(fps, cutoff_hz)
    if window >= n_frames:
        window = n_frames - 1 if n_frames % 2 == 0 else n_frames - 2
        window = window | 1  # garante ímpar
        if window < 3:
            return trajectory.squeeze() if squeeze else trajectory

    # Garante polyorder < window
    if polyorder >= window:
        polyorder = window - 1
        if polyorder % 2 == 0:
            polyorder -= 1
        if polyorder < 1:
            polyorder = 1

    result = np.full_like(trajectory, np.nan)

    for lm_idx in range(n_landmarks):
        for coord in range(3):
            signal_1d = trajectory[:, lm_idx, coord]

            # Interpola NaNs curtos
            signal_filled = interpola_nans(signal_1d.copy(), max_gap=max_nan_gap)

            # Aplica Savitzky-Golay apenas onde há dados válidos
            valid_mask = np.isfinite(signal_filled)
            if np.sum(valid_mask) < window:
                # Poucos dados válidos: copia original
                result[:, lm_idx, coord] = signal_1d
                continue

            try:
                smoothed = signal.savgol_filter(
                    signal_filled, window, polyorder, mode='interp'
                )
                # Restaura NaNs originais onde não havia dados
                if restore_long_runs:
                    # Identifica runs longos de NaNs originais
                    orig_nan = np.isnan(trajectory[:, lm_idx, coord])
                    diff = np.diff(np.concatenate(([False], orig_nan, [False])).astype(int))
                    runs_start = np.where(diff == 1)[0]
                    runs_end = np.where(diff == -1)[0]
                    for s, e in zip(runs_start, runs_end):
                        if e - s > 5:  # ATHENA: runs > 5 frames
                            smoothed[s:e] = np.nan
                result[:, lm_idx, coord] = smoothed
            except Exception:
                # Falhou (ex: window muito grande): mantém original
                result[:, lm_idx, coord] = signal_1d

    return result.squeeze() if squeeze else result


def suaviza_trajetoria_mao(
    landmarks_3d: np.ndarray,
    timestamps: np.ndarray,
    cutoff_hz: float = 10.0,
    polyorder: int = 3,
    max_nan_gap: int = 5
) -> np.ndarray:
    """
    Suaviza trajetória de uma mão (21 landmarks x 3).

    Args:
        landmarks_3d: (n_frames, 21, 3) - trajetória 3D da mão
        timestamps: (n_frames,) - timestamps em segundos (monotonic)
        cutoff_hz: frequência de corte (Hz)
        polyorder: ordem do polinômio

    Returns:
        landmarks suavizados (n_frames, 21, 3)
    """
    if len(landmarks_3d) != len(timestamps):
        raise ValueError("landmarks_3d e timestamps devem ter mesmo comprimento")

    if len(landmarks_3d) < 3:
        return landmarks_3d

    # Calcula FPS efetivo dos timestamps (não do container!)
    dt = np.diff(timestamps)
    dt = dt[dt > 0]
    if len(dt) == 0:
        fps = 30.0  # fallback
    else:
        fps = 1.0 / np.median(dt)

    return savgol_3d(
        landmarks_3d,
        fps=fps,
        cutoff_hz=cutoff_hz,
        polyorder=polyorder,
        max_nan_gap=5,
        restore_long_runs=True
    )


class SuavizadorTemporal3D:
    """
    Suavizador temporal online/buffer para trajetórias 3D.

    Mantém um buffer de frames e aplica Savitzky-Golay quando o buffer
    atinge o tamanho da janela. Útil para suavização em tempo real
    com pequeno atraso (window/2 frames).
    """

    def __init__(
        self,
        n_landmarks: int = 21,
        cutoff_hz: float = 10.0,
        polyorder: int = 3,
        window_frames: Optional[int] = None,
        fps: float = 30.0
    ):
        self.n_landmarks = n_landmarks
        self.cutoff_hz = cutoff_hz
        self.polyorder = polyorder
        self.fps = fps

        if window_frames is None:
            self.window = calcula_window_length(fps, cutoff_hz)
        else:
            self.window = window_frames | 1  # garante ímpar

        # Buffer circular: (window, n_landmarks, 3)
        self.buffer = deque(maxlen=self.window)
        self.timestamps = deque(maxlen=self.window)
        self.frame_count = 0

    def add_frame(self, landmarks_3d: np.ndarray, timestamp: float) -> Optional[np.ndarray]:
        """
        Adiciona frame ao buffer. Retorna frame suavizado quando buffer cheio,
        ou None se ainda não tem dados suficientes.

        Args:
            landmarks_3d: (n_landmarks, 3) ou (21, 3)
            timestamp: timestamp em segundos (monotonic)

        Returns:
            Frame suavizado (n_landmarks, 3) ou None
        """
        if landmarks_3d.shape != (self.n_landmarks, 3):
            raise ValueError(f"Esperado shape ({self.n_landmarks}, 3), "
                           f"recebido {landmarks_3d.shape}")

        self.buffer.append(landmarks_3d.copy())
        self.timestamps.append(timestamp)
        self.frame_count += 1

        if len(self.buffer) < self.window:
            return None

        # Converte buffer para array
        buffer_array = np.stack(list(self.buffer), axis=0)  # (window, n_lm, 3)
        timestamps_arr = np.array(list(self.timestamps))

        # Suaviza
        smoothed = savgol_3d(
            buffer_array,
            fps=self.fps,
            cutoff_hz=self.cutoff_hz,
            polyorder=self.polyorder,
            max_nan_gap=5,
            restore_long_runs=True
        )

        # Retorna o frame central (atraso = window//2 frames)
        center_idx = self.window // 2
        return smoothed[center_idx]

    def flush(self) -> List[np.ndarray]:
        """
        Retorna todos os frames suavizados restantes no buffer.
        """
        if len(self.buffer) < 3:
            return []

        buffer_array = np.stack(list(self.buffer), axis=0)
        smoothed = savgol_3d(
            buffer_array,
            fps=self.fps,
            cutoff_hz=self.cutoff_hz,
            polyorder=self.polyorder,
            max_nan_gap=5,
            restore_long_runs=True
        )
        return [smoothed[i] for i in range(len(smoothed))]

    def reset(self):
        """Limpa o buffer."""
        self.buffer.clear()
        self.timestamps.clear()
        self.frame_count = 0