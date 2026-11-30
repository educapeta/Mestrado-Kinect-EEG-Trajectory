"""FBCSP+LDA implementation for MI-EEG classification."""
from .fbcsp import FBCSP, CSP
from .filters import FilterBank

__all__ = ["FBCSP", "FilterBank", "CSP"]