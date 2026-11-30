"""Unified zero-friction user interface for Zitra 3.5 and legacy Zitra 3 (100% Pure Apache-2.0):
  - Zitra-Titan-3.5 (Flagship 3.52B multi-backbone 32K test-time adaptive forecaster)
  - Zitra-Core-3.5  (Compact 256M single-backbone distilled forecaster, 511 MB on disk)
  - Legacy Zitra-Titan-v3 & Zitra-Core-v3 checkpoints (full backwards compatibility)
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

EXPERT_NAMES_V3 = ("t0", "chronos2", "patchtst", "iamtime")
EXPERT_NAMES = EXPERT_NAMES_V3

SNAPSHOT_ALLOW_PATTERNS: list[str] = [
    "*.json",
    "*.safetensors",
    "*.py",
    "_iamtime/*.py",
    "_toto2/*.py",
    "_toto2/**/*.py",
]


@dataclass
class ZitraForecast:
    """Container returned by ``ZitraForecaster.forecast()``."""

    quantiles: torch.Tensor  # (B, V, H, Q)
    quantile_levels: tuple[float, ...]
    routing_weights: np.ndarray | None = None  # (B, V, M) on Zitra-Titan
    expert_medians: dict[str, np.ndarray] | None = None  # optional per-expert medians (B, V, H)
    expert_names: tuple[str, ...] | None = None

    @property
    def median(self) -> np.ndarray:
        return self.quantile(0.5)

    def quantile(self, level: float) -> np.ndarray:
        idx = min(range(len(self.quantile_levels)), key=lambda i: abs(self.quantile_levels[i] - level))
        if abs(self.quantile_levels[idx] - level) > 1e-4:
            raise KeyError(f"Quantile level {level} not in {self.quantile_levels}")
        return self.quantiles[..., idx].detach().cpu().float().numpy()

    def _resolved_expert_names(self, n_exp: int) -> tuple[str, ...]:
        if self.expert_names and len(self.expert_names) == n_exp:
            return tuple(self.expert_names)
        if self.expert_medians and len(self.expert_medians) == n_exp:
            return tuple(self.expert_medians.keys())
        if n_exp == len(EXPERT_NAMES_V3):
            return EXPERT_NAMES_V3
        return tuple(f"expert_{i}" for i in range(n_exp))

    def routing_summary(self) -> dict[str, float] | None:
        if self.routing_weights is None:
            return None
        w = np.asarray(self.routing_weights, dtype=np.float64)
        n_exp = int(w.shape[-1])
        names = self._resolved_expert_names(n_exp)
        avg = w.reshape(-1, n_exp).mean(axis=0)
        return {name: round(float(val), 4) for name, val in zip(names, avg)}


def _resolve_checkpoint_dir(
    repo_id_or_path: str | Path,
    revision: str | None = None,
    token: str | bool | None = None,
    cache_dir: str | Path | None = None,
    force_download: bool = False,
    local_files_only: bool = False,
    proxies: dict[str, str] | None = None,
) -> Path:
    p = Path(repo_id_or_path)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    from . import __version__

    dl_kwargs: dict[str, Any] = {
        "repo_id": str(repo_id_or_path),
        "revision": revision,
        "token": token,
        "cache_dir": cache_dir,
        "force_download": force_download,
        "local_files_only": local_files_only,
        "allow_patterns": list(SNAPSHOT_ALLOW_PATTERNS),
    }
    if proxies is not None:
        dl_kwargs["proxies"] = proxies
    try:
        sig = inspect.signature(snapshot_download)
        if "library_name" in sig.parameters:
            dl_kwargs["library_name"] = "zitra-forecast"
        if "library_version" in sig.parameters:
            dl_kwargs["library_version"] = __version__
    except Exception:
        pass
    local_dir = snapshot_download(**dl_kwargs)
    return Path(local_dir)


def _detect_variant(ckpt_dir: Path) -> str:
    # Check Zitra 3.5 checkpoints FIRST (Titan 3.5 also bundles zitra_v3_forecaster.py)
    if (ckpt_dir / "zitra_tab.py").exists() or (ckpt_dir / "zitra_tab_3_5.py").exists() or (ckpt_dir / "zitra_tab_v4.py").exists():
        raise ValueError(
            f"{ckpt_dir} is a Zitra-Tab tabular checkpoint, not a time-series forecaster. "
            'Use `from zitra_tab import ZitraTab; model = ZitraTab.from_pretrained("tomcupr/Zitra-Tab-3.5")`.'
        )
    if (
        (ckpt_dir / "zitra_titan_3_5_forecaster.py").exists()
        or (ckpt_dir / "zitra_v4_forecaster.py").exists()
        or (ckpt_dir / "toto2_config.json").exists()
    ):
        return "titan_35"
    if (ckpt_dir / "zitra_core_3_5_forecaster.py").exists() or (ckpt_dir / "zitra_core_v4_forecaster.py").exists():
        return "core_35"
    if (ckpt_dir / "patchtst_config.json").exists() or (ckpt_dir / "zitra_v3_forecaster.py").exists():
        return "titan_v3"
    if (ckpt_dir / "zitra_core_v3_forecaster.py").exists():
        return "core_v3"
    frozen_p = ckpt_dir / "frozen.json"
    if frozen_p.exists():
        meta = json.loads(frozen_p.read_text(encoding="utf-8"))
        name = str(meta.get("model", meta.get("name", ""))).lower()
        is_35 = ("3.5" in name) or ("v4" in name) or ("3_5" in name)
        if "core" in name:
            return "core_35" if is_35 else "core_v3"
        if "titan" in name:
            return "titan_35" if is_35 else "titan_v3"
        if "v3" in name:
            return "titan_v3"
    if (ckpt_dir / "t0_config.json").exists() and not (ckpt_dir / "chronos_config.json").exists():
        return "core_v3"
    raise ValueError(f"Unrecognized Zitra checkpoint directory: {ckpt_dir}")


def _load_snapshot_class(ckpt_dir: Path, module_name: str, class_name: str) -> Any:
    """Import a self-contained forecaster class bundled directly inside the checkpoint snapshot."""
    ckpt_str = str(ckpt_dir.resolve())
    if ckpt_str not in sys.path:
        sys.path.insert(0, ckpt_str)
    mod = importlib.import_module(module_name)
    return getattr(mod, class_name)


class ZitraForecaster:
    """Unified zero-friction loader and predictor for Zitra 3.5 and Zitra 3 (100% Pure Apache-2.0).

    Examples
    --------
    >>> from zitra import ZitraForecaster
    >>> model = ZitraForecaster.from_pretrained("tomcupr/Zitra-Titan-3.5")
    >>> fc = model.forecast(np.cumsum(np.random.randn(256)), prediction_length=48)
    >>> fc.median.shape
    (1, 1, 48)
    """

    def __init__(self, backend: Any, variant: str, model_id: str):
        self.backend = backend
        self.variant = variant
        self.model_id = model_id
        self.quantile_levels = tuple(float(q) for q in backend.quantile_levels)
        self.max_context = int(backend.max_context)

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str | Path = "tomcupr/Zitra-Titan-3.5",
        device: str | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        compile: bool = False,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        proxies: dict[str, str] | None = None,
    ) -> "ZitraForecaster":
        """Load a Zitra checkpoint from Hugging Face Hub or a local directory."""
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt_dir = _resolve_checkpoint_dir(
            repo_id_or_path,
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            force_download=force_download,
            local_files_only=local_files_only,
            proxies=proxies,
        )
        variant = _detect_variant(ckpt_dir)

        if variant == "titan_35":
            mod_name = "zitra_titan_3_5_forecaster" if (ckpt_dir / "zitra_titan_3_5_forecaster.py").exists() else "zitra_v4_forecaster"
            backend_cls = _load_snapshot_class(ckpt_dir, mod_name, "ZitraV4Forecaster")
            sig = inspect.signature(backend_cls.from_pretrained)
            kw: dict[str, Any] = {"device": device}
            if "compile" in sig.parameters:
                kw["compile"] = bool(compile)
            backend = backend_cls.from_pretrained(ckpt_dir, **kw)
        elif variant == "core_35":
            mod_name = "zitra_core_3_5_forecaster" if (ckpt_dir / "zitra_core_3_5_forecaster.py").exists() else "zitra_core_v4_forecaster"
            backend_cls = _load_snapshot_class(ckpt_dir, mod_name, "ZitraCoreV4Forecaster")
            sig = inspect.signature(backend_cls.from_pretrained)
            kw = {"device": device}
            if "compile" in sig.parameters:
                kw["compile"] = bool(compile)
            backend = backend_cls.from_pretrained(ckpt_dir, **kw)
        elif variant == "titan_v3":
            from .backends.titan_v3 import ZitraV3Forecaster

            backend = ZitraV3Forecaster.from_pretrained(ckpt_dir, device=device)
        elif variant == "core_v3":
            from .backends.core_v3 import ZitraCoreV3Forecaster

            backend = ZitraCoreV3Forecaster.from_pretrained(ckpt_dir, device=device)
        else:
            raise ValueError(f"Unsupported Zitra variant: {variant}")

        return cls(backend=backend, variant=variant, model_id=str(repo_id_or_path))

    def compile_models(self, mode: str = "reduce-overhead") -> None:
        """Apply opt-in torch.compile acceleration when supported by the loaded backend."""
        fn = getattr(self.backend, "compile_models", None)
        if callable(fn):
            fn(mode=mode)

    @torch.inference_mode()
    def forecast(
        self,
        context: np.ndarray | torch.Tensor | Sequence[float],
        prediction_length: int,
        *,
        observation_mask: np.ndarray | torch.Tensor | None = None,
        past_covariates: Any = None,
        known_covariates: Any = None,
        categorical_past_covariates: Any = None,
        categorical_known_covariates: Any = None,
        calendar_features: Any = None,
        static_covariates: Any = None,
        cross_learning: str | bool | None = None,
        fast: bool = False,
    ) -> ZitraForecast:
        """Forecast 1D ``(T,)``, 2D ``(B, T)``, or 3D ``(B, V, T)`` numeric context arrays."""
        arr = np.asarray(context, dtype=np.float32) if not isinstance(context, torch.Tensor) else context
        if arr.ndim == 1:
            arr = arr[None, None, :]
        elif arr.ndim == 2:
            arr = arr[:, None, :]
        elif arr.ndim != 3:
            raise ValueError(f"Expected 1D, 2D, or 3D context array, got shape {tuple(arr.shape)}")

        kwargs: dict[str, Any] = {}
        if observation_mask is not None:
            kwargs["observation_mask"] = observation_mask
        if past_covariates is not None:
            kwargs["past_covariates"] = past_covariates
        if known_covariates is not None:
            kwargs["known_covariates"] = known_covariates
        if categorical_past_covariates is not None:
            kwargs["categorical_past_covariates"] = categorical_past_covariates
        if categorical_known_covariates is not None:
            kwargs["categorical_known_covariates"] = categorical_known_covariates
        if calendar_features is not None and self.variant == "titan_35":
            kwargs["calendar_features"] = calendar_features
        if static_covariates is not None and self.variant == "titan_35":
            kwargs["static_covariates"] = static_covariates
        if cross_learning is not None:
            kwargs["cross_learning"] = cross_learning
        if fast:
            kwargs["fast"] = True

        out = self.backend.forecast(arr, prediction_length=int(prediction_length), **kwargs)
        routing_w = getattr(self.backend, "last_routing_weights", None)
        if routing_w is not None and routing_w.ndim == 2:
            routing_w = routing_w.reshape(arr.shape[0], arr.shape[1], routing_w.shape[-1])
        expert_med = getattr(self.backend, "last_expert_medians", None)
        raw_names = getattr(self.backend, "last_routing_names", None) or getattr(self.backend, "last_expert_names", None)
        exp_names = tuple(raw_names) if raw_names is not None else None
        return ZitraForecast(
            quantiles=out.quantiles,
            quantile_levels=tuple(float(q) for q in out.quantile_levels),
            routing_weights=routing_w,
            expert_medians=expert_med,
            expert_names=exp_names,
        )

    def predict_df(
        self,
        df: pd.DataFrame,
        prediction_length: int,
        *,
        id_column: str = "item_id",
        timestamp_column: str = "timestamp",
        target: str = "target",
        quantile_levels: Sequence[float] = (0.1, 0.5, 0.9),
        future_df: pd.DataFrame | None = None,
        past_covariate_columns: Sequence[str] | None = None,
        known_covariate_columns: Sequence[str] | None = None,
        static_covariate_columns: Sequence[str] | None = None,
        country: str | None = None,
        country_column: str | None = None,
        use_calendar: bool = True,
        cross_learning: str | bool | None = None,
        fast: bool = False,
        batch_size: int = 64,
    ) -> pd.DataFrame:
        """Chronos-2-style DataFrame API returning tidy predictions with timestamps and quantiles.

        Pass ``country="CZ"`` (or regional ISO codes like ``"DE-BY"``, ``"DE-BE"``, ``"US-CA"``)
        or ``country_column="region"`` to synthesize 5 known-future public holiday and calendar
        covariates across both history and horizon. On Zitra-Titan-3.5, ``use_calendar=True``
        automatically extracts zero-leakage cyclic calendar features from timestamps, and
        ``static_covariate_columns`` forwards item-level metadata to panel experts.
        """
        work = df.copy()
        if id_column not in work.columns:
            work[id_column] = "series_0"
        work[timestamp_column] = pd.to_datetime(work[timestamp_column])
        work = work.sort_values([id_column, timestamp_column])

        fwork = None
        if future_df is not None:
            fwork = future_df.copy()
            if id_column not in fwork.columns:
                fwork[id_column] = "series_0"
            fwork[timestamp_column] = pd.to_datetime(fwork[timestamp_column])
            fwork = fwork.sort_values([id_column, timestamp_column])

        past_cols = list(past_covariate_columns or [])
        known_cols = list(known_covariate_columns or [])
        static_cols = list(static_covariate_columns or [])
        if known_cols and fwork is None:
            raise ValueError("`future_df` must be provided when `known_covariate_columns` is specified.")

        use_holidays = (country is not None) or (country_column is not None)
        if use_holidays:
            from .holidays import build_holiday_covariates

        emit_cal = bool(use_calendar and self.variant == "titan_35")
        if emit_cal:
            from .calendar import extract_calendar_features

        # Encode static covariates consistently across all series in the DataFrame
        static_maps: dict[str, dict[Any, float]] = {}
        for col in static_cols:
            vals = work[col]
            if not pd.api.types.is_numeric_dtype(vals):
                uniq = list(dict.fromkeys(vals.astype(str).tolist()))
                static_maps[col] = {v: float(i) for i, v in enumerate(uniq)}

        grouped = list(work.groupby(id_column, sort=False))
        f_groups = dict(list(fwork.groupby(id_column, sort=False))) if fwork is not None else {}

        h_len = int(prediction_length)
        rows_out: list[pd.DataFrame] = []
        n_hol = 5 if use_holidays else 0
        n_known_total = len(known_cols) + n_hol

        for i0 in range(0, len(grouped), batch_size):
            chunk = grouped[i0 : i0 + batch_size]
            b_cnt = len(chunk)
            max_t = max(len(g) for _, g in chunk)
            ctx = np.full((b_cnt, 1, max_t), np.nan, dtype=np.float32)
            p_cov = np.full((b_cnt, len(past_cols), max_t), np.nan, dtype=np.float32) if past_cols else None
            k_cov = np.full((b_cnt, n_known_total, max_t + h_len), np.nan, dtype=np.float32) if n_known_total > 0 else None
            stat_mat = np.full((b_cnt, len(static_cols)), np.nan, dtype=np.float32) if static_cols else None

            future_ts_list: list[pd.DatetimeIndex] = []
            cal_per_series: list[tuple[int, np.ndarray]] = []
            item_ids: list[Any] = []

            for bi, (item_id, g) in enumerate(chunk):
                item_ids.append(item_id)
                t_len = len(g)
                off = max_t - t_len
                ctx[bi, 0, off:] = g[target].to_numpy(dtype=np.float32)
                if p_cov is not None:
                    for ci, col in enumerate(past_cols):
                        p_cov[bi, ci, off:] = g[col].to_numpy(dtype=np.float32)

                ts = pd.DatetimeIndex(g[timestamp_column])
                fg = f_groups.get(item_id)
                if fg is not None and len(fg) >= h_len:
                    fts = pd.DatetimeIndex(fg[timestamp_column].iloc[:h_len])
                else:
                    step = (ts[-1] - ts[-2]) if len(ts) >= 2 else pd.Timedelta(days=1)
                    fts = pd.date_range(start=ts[-1] + step, periods=h_len, freq=step)
                future_ts_list.append(fts)
                full_ts = ts.append(fts)

                if known_cols:
                    if fg is None or len(fg) < h_len:
                        raise ValueError(f"future_df missing {h_len} rows for {id_column}={item_id!r}")
                    for ci, col in enumerate(known_cols):
                        k_cov[bi, ci, off:max_t] = g[col].to_numpy(dtype=np.float32)
                        k_cov[bi, ci, max_t : max_t + h_len] = fg[col].iloc[:h_len].to_numpy(dtype=np.float32)

                if use_holidays:
                    c_val = str(g[country_column].iloc[-1]) if country_column is not None else str(country)
                    hol_mat = build_holiday_covariates(full_ts, c_val)
                    k_cov[bi, len(known_cols) :, off : max_t + h_len] = hol_mat

                if emit_cal:
                    cal_arr, _ = extract_calendar_features(full_ts, t_hist=t_len)
                    cal_per_series.append((off, cal_arr))

                if stat_mat is not None:
                    for ci, col in enumerate(static_cols):
                        raw_v = g[col].iloc[-1]
                        if col in static_maps:
                            stat_mat[bi, ci] = static_maps[col].get(str(raw_v), 0.0)
                        else:
                            stat_mat[bi, ci] = float(raw_v) if pd.notna(raw_v) else np.nan

            cal_batch: np.ndarray | None = None
            if emit_cal and cal_per_series:
                c_dim = max((a.shape[0] for _, a in cal_per_series), default=0)
                if c_dim > 0 and all(a.shape[0] == c_dim for _, a in cal_per_series):
                    cal_batch = np.zeros((b_cnt, c_dim, max_t + h_len), dtype=np.float32)
                    for bi, (off, arr_c) in enumerate(cal_per_series):
                        cal_batch[bi, :, off : max_t + h_len] = arr_c

            fc = self.forecast(
                ctx,
                prediction_length=h_len,
                past_covariates=p_cov,
                known_covariates=k_cov,
                calendar_features=cal_batch,
                static_covariates=stat_mat,
                cross_learning=cross_learning,
                fast=fast,
            )

            for bi, item_id in enumerate(item_ids):
                rec: dict[str, Any] = {
                    id_column: item_id,
                    timestamp_column: future_ts_list[bi],
                    "predictions": fc.median[bi, 0],
                }
                for q in quantile_levels:
                    rec[f"{q:g}"] = fc.quantile(float(q))[bi, 0]
                if fc.routing_weights is not None:
                    w = fc.routing_weights[bi, 0]
                    names = fc._resolved_expert_names(len(w))
                    for ei, ename in enumerate(names):
                        col_key = "weight_" + ename.replace("-", "_")
                        rec[col_key] = float(w[ei])
                rows_out.append(pd.DataFrame(rec))

        return pd.concat(rows_out, ignore_index=True) if rows_out else pd.DataFrame()
