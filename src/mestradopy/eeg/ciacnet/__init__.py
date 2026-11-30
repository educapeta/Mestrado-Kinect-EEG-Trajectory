#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CIACNet: Composite Improved Attention Convolutional Network for MI-EEG.

Based on: Liao et al. (2025) Frontiers in Neuroscience.
DOI: 10.3389/fnins.2025.1543508
"""
from .model import CIACNet, build_model, count_parameters
from .data import carrega_bci2b, carrega_own, carrega_folds_piloto
from .train_utils import train_model, predict_windows, trial_metrics

__all__ = [
    "CIACNet",
    "build_model",
    "count_parameters",
    "carrega_bci2b",
    "carrega_own",
    "carrega_folds_piloto",
    "train_model",
    "predict_windows",
    "trial_metrics",
]