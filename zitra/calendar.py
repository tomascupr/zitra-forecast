"""Deterministic Causal Calendar Feature Extractor from Timestamps (Pure NumPy/Pandas, Apache-2.0).

Extracts strictly deterministic cyclic & indicator calendar features from known timestamps spanning
history + forecast horizon (`T + H`), gated by the series' own sampling interval and length so
meaningless constant or sub-period channels are never emitted:
  - Sub-hourly (`dt < 1H`): minute-of-hour `sin/cos`
  - Sub-daily (`dt < 1D` and span >= 2 days): hour-of-day `sin/cos`
  - Daily or faster (`dt <= 1D` and span >= 14 days): day-of-week `sin/cos` + `is_weekend`
  - Weekly or faster (`dt <= 7D` and span >= 300 days): day-of-year `sin/cos` (captures annual seasonality!)
  - Monthly/quarterly (`dt >= 25D` and span >= 2 years): month-of-year `sin/cos`
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def extract_calendar_features(
    timestamps: np.ndarray | list | pd.DatetimeIndex,
    t_hist: int | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return `(C, L)` float32 deterministic calendar feature matrix + feature names.

    Args:
        timestamps: Sequence of length `L = T + H` timestamps (datetime64, ISO strings, or pandas Timestamps).
        t_hist: Optional historical length `T` used strictly to judge observed span (defaults to `L`).
    """
    try:
        idx = pd.DatetimeIndex(timestamps)
    except Exception:
        return np.zeros((0, len(timestamps)), dtype=np.float32), []

    total = len(idx)
    if total < 8 or idx.isna().all():
        return np.zeros((0, total), dtype=np.float32), []

    n_hist = int(t_hist) if t_hist is not None else total
    hist_idx = idx[: min(n_hist, total)].dropna()
    if len(hist_idx) < 4:
        return np.zeros((0, total), dtype=np.float32), []

    diffs = np.diff(hist_idx.asi8)
    pos_diffs = diffs[diffs > 0]
    if pos_diffs.size == 0:
        return np.zeros((0, total), dtype=np.float32), []

    dt_sec = float(np.median(pos_diffs)) / 1e9
    span_days = float(hist_idx[-1].value - hist_idx[0].value) / (1e9 * 86400.0)

    feats: list[np.ndarray] = []
    names: list[str] = []

    def _add_cyc(vals: np.ndarray, period: float, name: str) -> None:
        ang = (2.0 * math.pi * vals.astype(np.float64)) / float(period)
        feats.append(np.sin(ang).astype(np.float32))
        names.append(f"{name}_sin")
        feats.append(np.cos(ang).astype(np.float32))
        names.append(f"{name}_cos")

    # Fill any NaT timestamps linearly via index position so calendar arrays are always 100% finite
    if idx.isna().any():
        idx = pd.DatetimeIndex(pd.Series(idx.asi8).replace(pd.NaT.value, np.nan).interpolate().ffill().bfill().astype("int64"))

    # Sub-hourly (< 55 min)
    if dt_sec < 3300.0 and span_days >= 0.5:
        _add_cyc(idx.minute.to_numpy(), 60.0, "cal_min")

    # Sub-daily (< 20 hours)
    if dt_sec < 72000.0 and span_days >= 2.0:
        hod = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
        _add_cyc(hod, 24.0, "cal_hod")

    # Daily or faster (<= 36 hours)
    if dt_sec <= 129600.0 and span_days >= 14.0:
        dow = idx.dayofweek.to_numpy()
        _add_cyc(dow, 7.0, "cal_dow")
        feats.append((dow >= 5).astype(np.float32))
        names.append("cal_wknd")
        # Day-of-month for payday / month-end surges (if >= 60 days observed)
        if span_days >= 60.0:
            _add_cyc(idx.day.to_numpy() - 1.0, 30.4375, "cal_dom")

    # Annual seasonality (weekly or faster with >= 300 days history; monthly/quarterly with >= 2 years)
    if dt_sec <= 8.0 * 86400.0 and span_days >= 300.0:
        doy = idx.dayofyear.to_numpy() - 1.0
        _add_cyc(doy, 365.25, "cal_doy")
    elif dt_sec > 8.0 * 86400.0 and dt_sec <= 100.0 * 86400.0 and span_days >= 700.0:
        moy = idx.month.to_numpy() - 1.0
        _add_cyc(moy, 12.0, "cal_moy")

    if not feats:
        return np.zeros((0, total), dtype=np.float32), []
    return np.stack(feats, axis=0), names
