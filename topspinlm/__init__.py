"""TopspinLM — tiny models learning to play table tennis on Topspin Court."""

from .court import (
    VecCourt,
    OBS_DIM,
    N_FEAT,
    HIST,
    N_ACTIONS,
    ACTIONS,
    build_serve_library,
)
from .agents import TopspinNano, TopspinLM, count_params, act

__all__ = [
    "VecCourt",
    "OBS_DIM",
    "N_FEAT",
    "HIST",
    "N_ACTIONS",
    "ACTIONS",
    "build_serve_library",
    "TopspinNano",
    "TopspinLM",
    "count_params",
    "act",
]

__version__ = "0.3.0"
