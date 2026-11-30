"""User-friendly scikit-learn-style entry point for Zitra-Tab-3.5.

Works identically inside the `tomascupr/tsfm` repository and standalone from the
downloaded Hugging Face model snapshot (`tomcupr/Zitra-Tab-3.5`).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np

from .ra_tabicl import ZitraTabTitan
from .zitra_tab_core import TAIL_DENSE_Q_GRID, quantile_expected_value

DEFAULT_ZITRA_TAB_EXPERTS: tuple[str, ...] = (
    "kumo_large",
    "inpriora",
    "tabsil",
    "tabicl",
    "mitra_v2",
    "realmlp",
    "tabm",
    "catboost",
    "xgboost",
    "lightgbm",
)
DEFAULT_ZITRA_TAB_V4_EXPERTS = DEFAULT_ZITRA_TAB_EXPERTS

UPSTREAM_HF_REPOS: dict[str, tuple[str, str | None]] = {
    "kumo_tabular": ("nvidia/Kumo-Tabular", "b2f5a9d6404e3574df6c30cc6ae66a30b8e4f06f"),
    "inpriora": ("ai-for-data/inpriora", "f8638e834d9cb26d77c007c4125744fc6c88381e"),
    "tabsil": ("aiden-jeon/tabsil", "bc7c0d9b4970e010416408c51f8c4d1a2a66eccd"),
    "tabicl_v2": ("jingang/TabICL", None),
}

MITRA_HF_REPOS: dict[str, tuple[str, str]] = {
    "classifier": ("autogluon/mitra-classifier-2", "edada0d20759c58ada8c8605c25f22f6e98ea5f0"),
    "regressor": ("autogluon/mitra-regressor-2", "246c7d310fff04296a2388df5f448e3ffe809283"),
}


def prefetch_weights(repo_id: str = "tomcupr/Zitra-Tab-3.5", revision: str | None = None) -> list[Path]:
    """Download Zitra-Tab-3.5 and all upstream open-weight foundation backbones into the local HF cache."""
    from huggingface_hub import snapshot_download

    paths: list[Path] = [
        Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                ignore_patterns=["assets/*", "*.png", "*.gif"],
            )
        )
    ]
    for sub, (hf_repo, hf_rev) in UPSTREAM_HF_REPOS.items():
        if sub == "tabicl_v2":
            continue
        paths.append(Path(snapshot_download(repo_id=hf_repo, revision=hf_rev)))
    for hf_repo, hf_rev in MITRA_HF_REPOS.values():
        paths.append(Path(snapshot_download(repo_id=hf_repo, revision=hf_rev)))
    try:
        from tabicl import TabICLClassifier, TabICLRegressor

        for cls_t, ckpt in (
            (TabICLClassifier, "tabicl-classifier-v2-20260212.ckpt"),
            (TabICLRegressor, "tabicl-regressor-v2-20260212.ckpt"),
        ):
            est = cls_t(checkpoint_version=ckpt)
            est._load_model()
            if getattr(est, "model_path_", None):
                paths.append(Path(est.model_path_))
    except Exception:
        paths.append(Path(snapshot_download(repo_id=UPSTREAM_HF_REPOS["tabicl_v2"][0])))
    return paths


class ZitraTab:
    """Zero-shot tabular classification and probabilistic regression engine (Zitra-Tab-3.5).

    Uses 11 commercially permissive zero-revenue-cap experts (Apache-2.0,
    OpenMDW-1.1, BSD-3-Clause, and MIT) with split-aware OOF stacking, exact
    CDF-space quantile pooling, and Mondrian conformal spread calibration.
    """

    def __init__(
        self,
        task: str = "regression",
        *,
        preset: str = "frontier",
        eval_metric: str = "auto",
        experts: tuple[str, ...] = DEFAULT_ZITRA_TAB_EXPERTS,
        weights_root: str | Path | None = None,
        beyond_ckpt_path: str | Path | None = None,
        kumo_n_estimators: int | None = None,
        inpriora_n_estimators: int | None = None,
        tabsil_n_estimators: int | None = None,
        mitra_n_estimators: int = 8,
        n_splits: int | None = None,
        auto_download_experts: bool = True,
        local_files_only: bool = False,
        device: str = "cuda",
        seed: int = 42,
    ) -> None:
        self.task = str(task).lower()
        if self.task not in ("regression", "classification"):
            raise ValueError(f"task must be 'regression' or 'classification', got {task!r}")
        self.preset = str(preset).lower()
        if self.preset not in ("fast", "frontier", "max"):
            raise ValueError(f"preset must be 'fast', 'frontier', or 'max', got {preset!r}")
        self.eval_metric = eval_metric
        self.experts = tuple(experts)
        self.weights_root = Path(weights_root) if weights_root is not None else None
        self.auto_download_experts = bool(auto_download_experts)
        self.local_files_only = bool(local_files_only)
        if beyond_ckpt_path is not None:
            self.beyond_ckpt_path: str | None = str(beyond_ckpt_path)
        else:
            local_ckpt = Path(__file__).resolve().parent / "zitra-tab-beyond-a050.ckpt"
            self.beyond_ckpt_path = str(local_ckpt) if local_ckpt.exists() else None
        is_fast = self.preset == "fast"
        is_frontier = self.preset == "frontier"
        self.kumo_n_estimators = int(kumo_n_estimators if kumo_n_estimators is not None else (16 if is_fast else 32))
        self.inpriora_n_estimators = int(inpriora_n_estimators if inpriora_n_estimators is not None else (8 if is_fast else 16))
        self.tabsil_n_estimators = int(tabsil_n_estimators if tabsil_n_estimators is not None else (8 if is_fast else 16))
        self.mitra_n_estimators = int(mitra_n_estimators)
        self.n_splits = int(n_splits if n_splits is not None else (3 if (is_fast or is_frontier) else 5))
        self.device = device
        self.seed = int(seed)
        self._x_tr: Any = None
        self._y_tr: np.ndarray | None = None
        self._groups: np.ndarray | None = None
        self._timestamps: np.ndarray | None = None
        self._classes: np.ndarray | None = None
        self.q_levels: np.ndarray = TAIL_DENSE_Q_GRID.copy()
        self.last_weights: dict[str, float] = {}
        self.last_gamma: float = 1.0
        self.last_point_pred: np.ndarray | None = None
        self.failed_experts: list[str] = []

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_dir: str | Path = "tomcupr/Zitra-Tab-3.5",
        *,
        task: str = "regression",
        weights_root: str | Path | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        force_download: bool = False,
        local_files_only: bool = False,
        proxies: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> "ZitraTab":
        """Load Zitra-Tab-3.5 config and Beyond-IID checkpoint from Hugging Face Hub or a local folder."""
        p = Path(repo_id_or_dir)
        if not p.exists():
            from huggingface_hub import snapshot_download

            dl_kwargs: dict[str, Any] = {
                "repo_id": str(repo_id_or_dir),
                "revision": revision,
                "token": token,
                "cache_dir": cache_dir,
                "force_download": force_download,
                "local_files_only": local_files_only,
                "ignore_patterns": ["assets/*", "*.png", "*.gif"],
            }
            if proxies is not None:
                dl_kwargs["proxies"] = proxies
            try:
                sig = inspect.signature(snapshot_download)
                if "library_name" in sig.parameters:
                    dl_kwargs["library_name"] = "zitra-tab"
                if "library_version" in sig.parameters:
                    dl_kwargs["library_version"] = "3.5.0"
            except Exception:
                pass
            p = Path(snapshot_download(**dl_kwargs))
        cfg_path = p / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        ckpt_name = cfg.get("weights_file", "zitra-tab-beyond-a050.ckpt")
        ckpt_path = p / ckpt_name
        defaults: dict[str, Any] = {
            "preset": str(cfg.get("preset", "frontier")),
            "experts": tuple(cfg.get("experts", DEFAULT_ZITRA_TAB_EXPERTS)),
            "kumo_n_estimators": int(cfg.get("kumo_n_estimators", 32)),
            "inpriora_n_estimators": int(cfg.get("inpriora_n_estimators", 16)),
            "tabsil_n_estimators": int(cfg.get("tabsil_n_estimators", 16)),
            "mitra_n_estimators": int(cfg.get("mitra_n_estimators", 8)),
            "n_splits": int(cfg.get("n_splits", 3)),
            "beyond_ckpt_path": str(ckpt_path) if ckpt_path.exists() else None,
            "weights_root": weights_root,
            "local_files_only": bool(local_files_only),
        }
        defaults.update(kwargs)
        return cls(task=task, **defaults)

    def _dir_for(self, sub: str, fallback: str) -> str:
        if self.weights_root is not None:
            cand = self.weights_root / sub
            if cand.exists():
                return str(cand)
        if Path(fallback).exists():
            return fallback
        if sub in UPSTREAM_HF_REPOS:
            hf_repo, hf_rev = UPSTREAM_HF_REPOS[sub]
            try:
                from huggingface_hub import snapshot_download

                return str(snapshot_download(repo_id=hf_repo, revision=hf_rev, local_files_only=True))
            except Exception:
                if self.auto_download_experts and not self.local_files_only:
                    try:
                        from huggingface_hub import snapshot_download

                        return str(snapshot_download(repo_id=hf_repo, revision=hf_rev))
                    except Exception:
                        pass
        return fallback

    def _build_engine(self) -> ZitraTabTitan:
        is_fast = self.preset == "fast"
        is_frontier = self.preset == "frontier"
        use_speed = is_fast or is_frontier
        return ZitraTabTitan(
            task_type=self.task,
            q_levels=self.q_levels,
            ckpt_dir=self._dir_for("tabicl_v2", "/tab/weights/tabicl_v2"),
            beyond_ckpt_path=self.beyond_ckpt_path,
            inpriora_dir=self._dir_for("inpriora", "/tab/weights/inpriora"),
            tabsil_dir=self._dir_for("tabsil", "/tab/weights/tabsil"),
            mitra_dir=self._dir_for("mitra_v2", "/tab/weights/mitra_v2"),
            kumo_dir=self._dir_for("kumo_tabular", "/tab/weights/kumo_tabular"),
            experts=self.experts,
            use_ra_tabicl=True,
            use_ra_inpriora=False,
            use_ra_kumo=True,
            use_thinking_view=False,
            use_multi_warp=(not use_speed),
            use_discrete_pmf=True,
            use_l2_meta=False,
            use_conformal=True,
            eval_metric=self.eval_metric,
            inpriora_n_estimators=self.inpriora_n_estimators,
            tabsil_n_estimators=self.tabsil_n_estimators,
            kumo_n_estimators=self.kumo_n_estimators,
            mitra_n_estimators=self.mitra_n_estimators,
            n_splits=self.n_splits,
            oof_mode=("adaptive" if use_speed else "cv"),
            lazy_test=use_speed,
            oof_kumo_n_estimators=(4 if is_fast else (8 if is_frontier else None)),
            oof_inpriora_n_estimators=(2 if is_fast else (4 if is_frontier else None)),
            oof_tabsil_n_estimators=(2 if is_fast else (4 if is_frontier else None)),
            oof_tabicl_n_estimators=(2 if is_fast else (4 if is_frontier else None)),
            min_test_weight=(0.05 if is_fast else (0.04 if is_frontier else 0.0)),
            dominance_snap_weight=(0.82 if is_fast else (0.86 if is_frontier else 1.0)),
            parallel_cpu_experts=use_speed,
            adaptive_gate_slow=use_speed,
            device=self.device,
            seed=self.seed,
        )

    def fit(
        self,
        X: Any,
        y: Any,
        *,
        groups: np.ndarray | None = None,
        timestamps: np.ndarray | None = None,
    ) -> "ZitraTab":
        """Store training table for split-aware in-context inference and stacking."""
        self._x_tr = X.copy() if hasattr(X, "copy") else np.asarray(X)
        y_raw = np.asarray(y)
        if self.task == "classification":
            classes, y_enc = np.unique(y_raw, return_inverse=True)
            self._classes = classes
            self._y_tr = y_enc.astype(np.int64)
        else:
            self._classes = None
            self._y_tr = y_raw.astype(np.float64)
        self._groups = np.asarray(groups) if groups is not None else None
        self._timestamps = np.asarray(timestamps) if timestamps is not None else None
        return self

    def predict_quantiles(self, X: Any, quantiles: list[float] | np.ndarray | None = None) -> np.ndarray:
        """Predict calibrated conditional quantiles for regression tasks."""
        if self.task != "regression":
            raise ValueError("predict_quantiles is only available when task='regression'")
        if self._x_tr is None or self._y_tr is None:
            raise RuntimeError("Call fit(X, y) before predict_quantiles(X)")
        eng = self._build_engine()
        q_full = eng.fit_predict(self._x_tr, self._y_tr, X, groups=self._groups, timestamps=self._timestamps)
        self.last_weights = dict(eng.last_weights)
        self.last_gamma = float(eng.last_gamma)
        self.last_point_pred = eng.last_point_pred
        self.failed_experts = list(eng.failed_experts)
        if quantiles is None:
            return q_full
        req = np.asarray(quantiles, dtype=np.float64)
        out = np.empty((len(q_full), len(req)), dtype=np.float64)
        for i in range(len(q_full)):
            out[i] = np.interp(req, self.q_levels, q_full[i])
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict calibrated class probabilities for classification tasks."""
        if self.task != "classification":
            raise ValueError("predict_proba is only available when task='classification'")
        if self._x_tr is None or self._y_tr is None:
            raise RuntimeError("Call fit(X, y) before predict_proba(X)")
        eng = self._build_engine()
        probs = eng.fit_predict(self._x_tr, self._y_tr, X, groups=self._groups, timestamps=self._timestamps)
        self.last_weights = dict(eng.last_weights)
        self.failed_experts = list(eng.failed_experts)
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        """Predict point estimates (expected value for regression, top class for classification)."""
        if self.task == "classification":
            probs = self.predict_proba(X)
            idx = np.argmax(probs, axis=-1)
            return self._classes[idx] if self._classes is not None else idx
        q_full = self.predict_quantiles(X)
        if self.last_point_pred is not None:
            return self.last_point_pred
        return quantile_expected_value(q_full, self.q_levels)


# Backwards-compatible aliases
ZitraTabV4 = ZitraTab
ZitraTab35 = ZitraTab
