#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Carregamento de dados para CIACNet: BCIC-IV 2b e dataset proprio (piloto).

Reutiliza as funcoes de mi_eegnet.data e adiciona carregamento dos folds canonicos.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mestradopy.eeg.mi_eegnet.data import (carrega_bci2b, carrega_own,
                                            carrega_config, filt_resample)


def carrega_folds_piloto(path: Path) -> dict:
    """Carrega folds canonicos do piloto (GroupKFold por trial)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_piloto_folds_indices(folds_data: dict, fold_idx: int):
    """Retorna indices de treino e teste para um fold especifico."""
    fold = folds_data["folds"][fold_idx]
    return np.array(fold["train_trials"]), np.array(fold["test_trials"])


def prepare_piloto_data(own_path: Path, fs=128, l_freq=8.0, h_freq=32.0,
                        window_sec=2.0, step_sec=0.5, fase="MI"):
    """Carrega dados do piloto e retorna janelas, labels, grupos (trial), trial_labels."""
    Xw, yw, gw, y_trial = carrega_own(
        own_path, fs=fs, l_freq=l_freq, h_freq=h_freq,
        window_sec=window_sec, step_sec=step_sec, fase=fase)
    return Xw, yw, gw, y_trial


def prepare_piloto_combined(s01_path: Path, s02_path: Path, fs=128, l_freq=8.0,
                            h_freq=32.0, window_sec=2.0, step_sec=0.5, fase="MI"):
    """
    Carrega e combina os dados das duas sessoes do piloto real.

    Returns:
        Xw: (n_windows_total, n_channels, n_times) - all windows
        yw: (n_windows_total,) - window labels
        gw: (n_windows_total,) - trial indices 0..119 (combined)
        y_trial: (120,) - trial labels for all 120 trials
    """
    # Load session 1 (trials 0-59)
    Xw1, yw1, gw1, y_trial1 = carrega_own(
        s01_path, fs=fs, l_freq=l_freq, h_freq=h_freq,
        window_sec=window_sec, step_sec=step_sec, fase=fase)
    # gw1 has trials 0..59

    # Load session 2 (trials 60-119)
    Xw2, yw2, gw2, y_trial2 = carrega_own(
        s02_path, fs=fs, l_freq=l_freq, h_freq=h_freq,
        window_sec=window_sec, step_sec=step_sec, fase=fase)
    # gw2 has trials 0..59, need to offset by 60
    gw2 = gw2 + 60

    # Combine
    Xw = np.concatenate([Xw1, Xw2], axis=0)
    yw = np.concatenate([yw1, yw2], axis=0)
    gw = np.concatenate([gw1, gw2], axis=0)
    y_trial = np.concatenate([y_trial1, y_trial2], axis=0)

    print(f"Combined: Xw={Xw.shape}, yw={yw.shape}, gw={gw.shape}, y_trial={y_trial.shape}")
    print(f"Trial indices range: {gw.min()}..{gw.max()}, unique: {len(np.unique(gw))}")
    print(f"Classes per trial: {np.bincount(y_trial)}")

    return Xw, yw, gw, y_trial