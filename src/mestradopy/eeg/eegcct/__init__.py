"""EEGCCT - Compact Convolutional Transformer for MI EEG-based BCIs.

Implementation based on:
Keutayeva, A., Fakhrutdinov, N. & Abibullaev, B. Compact convolutional transformer
for subject-independent motor imagery EEG-based BCIs. Sci Rep 14, 25775 (2024).
https://doi.org/10.1038/s41598-024-73755-4

Original code: https://github.com/aikesha/EEGCCT
"""
from .model import CCT, EEGCCTConfig

__all__ = ["CCT", "EEGCCTConfig"]