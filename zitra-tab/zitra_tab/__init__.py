"""Zitra-Tab-3.5: Commercially Permissive Multi-TFM Tabular Engine."""

from __future__ import annotations

from .ra_tabicl import ZitraTabTitan
from .zitra_tab_core import DEFAULT_Q_GRID, TAIL_DENSE_Q_GRID, quantile_expected_value
from .zitra_tab_v4 import (
    DEFAULT_ZITRA_TAB_EXPERTS,
    MITRA_HF_REPOS,
    UPSTREAM_HF_REPOS,
    ZitraTab,
    ZitraTab35,
    ZitraTabV4,
    prefetch_weights,
)

__all__ = [
    "DEFAULT_Q_GRID",
    "DEFAULT_ZITRA_TAB_EXPERTS",
    "MITRA_HF_REPOS",
    "TAIL_DENSE_Q_GRID",
    "UPSTREAM_HF_REPOS",
    "ZitraTab",
    "ZitraTab35",
    "ZitraTabTitan",
    "ZitraTabV4",
    "prefetch_weights",
    "quantile_expected_value",
]
