"""Zitra-Tab Orthogonal Commercially Permissive Experts (100% Apache-2.0 / BSD-3 / MIT).

Every regression expert natively outputs a full monotone quantile distribution on `q_levels`
(optimizing CRPS / multi-quantile pinball loss rather than point MSE!), and every classification
expert outputs calibrated class probabilities:

  1. `TabICLv2Expert` (BSD-3-Clause, soda-inria/tabicl) — In-context tabular transformer
  2. `TabMCRPSExpert` (Pure PyTorch, Apache-2.0) — Rank-1 BatchEnsemble MLP + Piecewise-Linear
     Numerical Embeddings trained directly on exact 99-quantile CRPS / Cross-Entropy on GPU
  3. `CatBoostDistExpert` (Apache-2.0) — Oblivious trees with native simultaneous `MultiQuantile`
  4. `XGBoostDistExpert` (Apache-2.0) — GPU histogram trees with native vector-leaf `reg:quantileerror`
  5. `LightGBMDistExpert` (MIT) — Leaf-wise trees with multi-quantile heads (scales to 1M+ rows)
"""

from __future__ import annotations

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANCHOR_QS_7 = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float64)


def interp_quantiles_grid(q_src: np.ndarray, src_levels: np.ndarray, dst_levels: np.ndarray) -> np.ndarray:
    """Monotone vectorized interpolation from `(N, Q_src)` at `src_levels` to `(N, Q_dst)` at `dst_levels`."""
    qs = np.sort(np.asarray(q_src, dtype=np.float64), axis=-1)
    src = np.asarray(src_levels, dtype=np.float64)
    dst = np.asarray(dst_levels, dtype=np.float64)
    if len(src) == len(dst) and np.allclose(src, dst, atol=1e-6):
        return qs
    n_rows = qs.shape[0]
    out = np.empty((n_rows, len(dst)), dtype=np.float64)
    # Extrapolate extreme tails gently using inner slope so 0.01/0.99 stay calibrated
    slope_l = (qs[:, 1] - qs[:, 0]) / max(float(src[1] - src[0]), 1e-6)
    slope_r = (qs[:, -1] - qs[:, -2]) / max(float(src[-1] - src[-2]), 1e-6)
    for j, t in enumerate(dst):
        if t <= src[0]:
            out[:, j] = qs[:, 0] - slope_l * (src[0] - t)
        elif t >= src[-1]:
            out[:, j] = qs[:, -1] + slope_r * (t - src[-1])
        else:
            hi = int(np.searchsorted(src, t, side="right"))
            lo = hi - 1
            w = (t - src[lo]) / max(float(src[hi] - src[lo]), 1e-12)
            out[:, j] = (1.0 - w) * qs[:, lo] + w * qs[:, hi]
    return np.sort(out, axis=-1)


def _preprocess_numeric_clean(x_tr: np.ndarray, x_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit strictly on `x_tr`: robust median imputation + z-score clip + missingness indicators."""
    xtr = np.asarray(x_tr, dtype=np.float32)
    xte = np.asarray(x_te, dtype=np.float32)
    fin = np.isfinite(xtr)
    med = np.where(fin.any(axis=0), np.nanmedian(np.where(fin, xtr, np.nan), axis=0), 0.0).astype(np.float32)
    xtr_f = np.where(fin, xtr, med[None, :])
    xte_f = np.where(np.isfinite(xte), xte, med[None, :])
    mu = xtr_f.mean(axis=0, keepdims=True)
    sd = np.maximum(xtr_f.std(axis=0, keepdims=True), 1e-5)
    z_tr = np.clip((xtr_f - mu) / sd, -8.0, 8.0)
    z_te = np.clip((xte_f - mu) / sd, -8.0, 8.0)
    # Add binary missing indicators for columns with >= 1% NaNs in train
    miss_cols = np.where((~fin).mean(axis=0) >= 0.01)[0]
    if len(miss_cols) > 0:
        z_tr = np.concatenate([z_tr, (~fin[:, miss_cols]).astype(np.float32)], axis=1)
        z_te = np.concatenate([z_te, (~np.isfinite(xte[:, miss_cols])).astype(np.float32)], axis=1)
    return z_tr.astype(np.float32), z_te.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Pure PyTorch Distributional TabM-CRPS (Apache-2.0, Rank-1 BatchEnsemble + PLE!)
# ---------------------------------------------------------------------------
class _Rank1Linear(nn.Module):
    """TabM-style Rank-1 BatchEnsemble linear layer (`k` parallel ensemble members at ~1x params)."""

    def __init__(self, in_f: int, out_f: int, k: int = 16):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.r = nn.Parameter(torch.ones(k, in_f))
        self.s = nn.Parameter(torch.ones(k, out_f))
        self.b = nn.Parameter(torch.zeros(k, out_f))
        nn.init.normal_(self.r, mean=1.0, std=0.15)
        nn.init.normal_(self.s, mean=1.0, std=0.15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, K, in_f)
        h = self.linear(x * self.r[None, :, :])
        return h * self.s[None, :, :] + self.b[None, :, :]


class _PLEEmbedding(nn.Module):
    """Piecewise-Linear Numerical Embeddings (Gorishniy et al. NeurIPS 2022 / TabM ICLR 2025)."""

    def __init__(self, bins: torch.Tensor):
        super().__init__()
        # bins: (D, B_edges) sorted strictly per feature
        self.register_buffer("left", bins[:, :-1])  # (D, B-1)
        self.register_buffer("width", (bins[:, 1:] - bins[:, :-1]).clamp_min(1e-5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D) -> (N, D * (B-1))
        enc = ((x[:, :, None] - self.left[None, :, :]) / self.width[None, :, :]).clamp(0.0, 1.0)
        return enc.reshape(x.shape[0], -1)


class _PeriodicEmbedding(nn.Module):
    """Learnable Periodic Numerical Embeddings (Gorishniy et al. NeurIPS 2022 / TabM ICLR 2025)."""

    def __init__(self, d_in: int, n_freq: int = 12, sigma: float = 0.25):
        super().__init__()
        self.coeff = nn.Parameter(torch.randn(d_in, n_freq) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, D) -> (N, D * 2 * n_freq)
        proj = 2.0 * np.pi * x[:, :, None] * self.coeff[None, :, :]
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1).reshape(x.shape[0], -1)


class _TabMNet(nn.Module):
    def __init__(self, bins: torch.Tensor, d_in_raw: int, out_dim: int, k: int = 16, d_hid: int = 256, n_layers: int = 3):
        super().__init__()
        self.k = k
        self.ple = _PLEEmbedding(bins)
        n_freq = 12 if d_in_raw <= 64 else 6
        self.per = _PeriodicEmbedding(d_in_raw, n_freq=n_freq, sigma=0.25)
        ple_dim = bins.shape[0] * (bins.shape[1] - 1)
        per_dim = d_in_raw * 2 * n_freq
        self.in_proj = nn.Sequential(nn.Linear(ple_dim + per_dim + d_in_raw, d_hid), nn.LayerNorm(d_hid), nn.SiLU())
        self.blocks = nn.ModuleList([_Rank1Linear(d_hid, d_hid, k=k) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(n_layers)])
        self.drop = nn.Dropout(0.12)
        self.head = _Rank1Linear(d_hid, out_dim, k=k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(torch.cat([self.ple(x), self.per(x), x], dim=-1))  # (B, H)
        h = h0[:, None, :].expand(-1, self.k, -1)  # (B, K, H)
        for blk, ln in zip(self.blocks, self.norms):
            h = h + self.drop(F.silu(blk(ln(h))))
        return self.head(h)  # (B, K, out_dim)


def fit_predict_tabm_crps(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    n_classes: int = 2,
    device: str = "cuda",
    epochs: int = 45,
    k_ens: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Train pure PyTorch TabM (Rank-1 BatchEnsemble + PLE) directly on exact CRPS or Log-Loss!"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    z_tr, z_te = _preprocess_numeric_clean(x_tr, x_te)
    n_tr, d_in = z_tr.shape

    # Build strictly causal quantile PLE bins on `z_tr` (16 bins per feature)
    n_bins = 16
    q_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins_np = np.quantile(z_tr, q_edges, axis=0).T.astype(np.float32)  # (D, 17)
    # Ensure strictly increasing edges for constant/binary features
    for di in range(d_in):
        if bins_np[di, -1] - bins_np[di, 0] < 1e-5:
            bins_np[di] = np.linspace(-1.0, 1.0, n_bins + 1, dtype=np.float32)
        else:
            bins_np[di] = np.maximum.accumulate(bins_np[di] + np.linspace(0.0, 1e-4, n_bins + 1, dtype=np.float32))
    bins_t = torch.from_numpy(bins_np).to(dev)

    # Internal 12% early-stopping split strictly inside `x_tr`
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tr)
    n_val = max(16, min(4096, int(0.12 * n_tr)))
    va_idx, tr_idx = perm[:n_val], perm[n_val:]
    if len(tr_idx) < 32:
        tr_idx, va_idx = perm, perm[: max(8, n_tr // 5)]

    x_tr_t = torch.from_numpy(np.ascontiguousarray(z_tr[tr_idx])).to(dev)
    x_va_t = torch.from_numpy(np.ascontiguousarray(z_tr[va_idx])).to(dev)
    x_te_t = torch.from_numpy(np.ascontiguousarray(z_te)).to(dev)

    if task_type == "regression":
        assert q_levels is not None
        y_f = np.asarray(y_tr, dtype=np.float64)
        y_mu = float(np.mean(y_f[tr_idx]))
        y_sd = max(float(np.std(y_f[tr_idx])), 1e-5)
        y_tr_t = torch.from_numpy(((y_f[tr_idx] - y_mu) / y_sd).astype(np.float32)).to(dev)
        y_va_t = torch.from_numpy(((y_f[va_idx] - y_mu) / y_sd).astype(np.float32)).to(dev)
        tau_t = torch.tensor(q_levels, device=dev, dtype=torch.float32).view(1, 1, -1)
        out_dim = len(q_levels)
    else:
        y_tr_t = torch.from_numpy(np.asarray(y_tr[tr_idx], dtype=np.int64)).to(dev)
        y_va_t = torch.from_numpy(np.asarray(y_tr[va_idx], dtype=np.int64)).to(dev)
        out_dim = int(n_classes)

    d_hid = 256 if n_tr >= 500 else 128
    model = _TabMNet(bins_t, d_in, out_dim, k=k_ens, d_hid=d_hid, n_layers=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    bs = min(512, max(32, len(tr_idx) // 12))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-4)

    best_va = float("inf")
    best_sd = None
    bad = 0
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(tr_idx), device=dev)
        for i0 in range(0, len(tr_idx), bs):
            idx = order[i0 : i0 + bs]
            xb, yb = x_tr_t[idx], y_tr_t[idx]
            opt.zero_grad(set_to_none=True)
            out = model(xb)  # (B, K, out_dim)
            if task_type == "regression":
                err = yb[:, None, None] - out
                pb = 2.0 * torch.maximum(tau_t * err, (tau_t - 1.0) * err).mean()
                cross = F.relu(out[..., :-1] - out[..., 1:]).mean()
                loss = pb + 0.05 * cross
            else:
                # Joint Rank-1 BatchEnsemble cross-entropy across all K heads
                loss = F.cross_entropy(out.reshape(-1, out_dim), yb[:, None].expand(-1, k_ens).reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) % 3 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                v_out = model(x_va_t)
                if task_type == "regression":
                    v_q = torch.sort(v_out.mean(dim=1), dim=-1).values
                    v_err = y_va_t[:, None] - v_q
                    v_loss = float((2.0 * torch.maximum(tau_t[0] * v_err, (tau_t[0] - 1.0) * v_err)).mean().item())
                else:
                    v_p = F.softmax(v_out, dim=-1).mean(dim=1).clamp(1e-7, 1.0)
                    v_loss = float(F.nll_loss(v_p.log(), y_va_t).item())
            if v_loss < best_va - 1e-5:
                best_va = v_loss
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= 5:
                    break

    if best_sd is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    model.eval()
    preds = []
    with torch.no_grad():
        for i0 in range(0, len(z_te), 2048):
            out = model(x_te_t[i0 : i0 + 2048])
            if task_type == "regression":
                # Average K heads across quantiles (and sort for strict monotonicity)
                q_n = torch.sort(out.mean(dim=1), dim=-1).values.cpu().numpy()
                preds.append(q_n * y_sd + y_mu)
            else:
                p_b = F.softmax(out, dim=-1).mean(dim=1).cpu().numpy()
                preds.append(p_b)
    return np.concatenate(preds, axis=0)


def _internal_val_split(
    n_rows: int, y_tr: np.ndarray, task_type: str, val_frac: float = 0.12, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic internal train/val indices strictly inside `x_tr` for early stopping."""
    rng = np.random.default_rng(seed)
    n_val = max(24, min(4096, int(val_frac * n_rows)))
    if n_rows < 80:
        return np.arange(n_rows), np.array([], dtype=np.int64)
    if task_type == "classification":
        y_int = np.asarray(y_tr, dtype=np.int64)
        tr_list, va_list = [], []
        for c in np.unique(y_int):
            idx = np.where(y_int == c)[0]
            rng.shuffle(idx)
            k = max(1, int(round(len(idx) * val_frac))) if len(idx) >= 4 else 0
            va_list.append(idx[:k])
            tr_list.append(idx[k:])
        tr_i = np.concatenate(tr_list)
        va_i = np.concatenate(va_list) if va_list else np.array([], dtype=np.int64)
        if len(va_i) >= 8 and len(np.unique(y_int[tr_i])) == len(np.unique(y_int)):
            return tr_i, va_i
    perm = rng.permutation(n_rows)
    return perm[n_val:], perm[:n_val]


# ---------------------------------------------------------------------------
# 2. Native Multi-Quantile CatBoost (Apache-2.0, Internal Early Stopping)
# ---------------------------------------------------------------------------
def fit_predict_catboost(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    n_classes: int = 2,
    iterations: int = 1400,
    depth: int = 6,
    seed: int = 42,
) -> np.ndarray:
    from catboost import CatBoostClassifier, CatBoostRegressor

    tr_i, va_i = _internal_val_split(len(x_tr), y_tr, task_type, seed=seed)
    use_es = len(va_i) >= 16

    if task_type == "regression":
        assert q_levels is not None
        alpha_str = ",".join(f"{q:.2f}" for q in ANCHOR_QS_7)
        reg = CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={alpha_str}",
            iterations=iterations,
            learning_rate=0.045,
            depth=depth,
            l2_leaf_reg=3.0,
            random_seed=seed,
            thread_count=4,
            verbose=0,
        )
        if use_es:
            reg.fit(x_tr[tr_i], y_tr[tr_i], eval_set=(x_tr[va_i], y_tr[va_i]), early_stopping_rounds=60, verbose=False)
        else:
            reg.fit(x_tr, y_tr)
        q7 = np.asarray(reg.predict(x_te), dtype=np.float64)
        return interp_quantiles_grid(q7, ANCHOR_QS_7, q_levels)
    clf = CatBoostClassifier(
        loss_function=("Logloss" if n_classes == 2 else "MultiClass"),
        iterations=iterations,
        learning_rate=0.045,
        depth=depth,
        l2_leaf_reg=3.0,
        random_seed=seed,
        thread_count=4,
        verbose=0,
    )
    if use_es:
        clf.fit(x_tr[tr_i], y_tr[tr_i], eval_set=(x_tr[va_i], y_tr[va_i]), early_stopping_rounds=60, verbose=False)
    else:
        clf.fit(x_tr, y_tr)
    return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Native GPU Vector-Leaf Multi-Quantile XGBoost (Apache-2.0, Internal Early Stopping)
# ---------------------------------------------------------------------------
def fit_predict_xgboost(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    n_classes: int = 2,
    n_estimators: int = 1200,
    max_depth: int = 6,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    import xgboost as xgb

    dev_str = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    tr_i, va_i = _internal_val_split(len(x_tr), y_tr, task_type, seed=seed)
    use_es = len(va_i) >= 16

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task_type == "regression":
            assert q_levels is not None
            yf = np.asarray(y_tr, dtype=np.float64)
            y_mu = float(np.mean(yf[tr_i]))
            y_sd = max(float(np.std(yf[tr_i])), 1e-5)
            yn = ((yf - y_mu) / y_sd).astype(np.float32)
            reg = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=ANCHOR_QS_7,
                tree_method="hist",
                device=dev_str,
                n_estimators=n_estimators,
                learning_rate=0.04,
                max_depth=max_depth,
                min_child_weight=5.0,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=3.0,
                early_stopping_rounds=(50 if use_es else None),
                random_state=seed,
                n_jobs=4,
            )
            if use_es:
                reg.fit(x_tr[tr_i], yn[tr_i], eval_set=[(x_tr[va_i], yn[va_i])], verbose=False)
            else:
                reg.fit(x_tr, yn)
            reg.set_params(device="cpu")
            q7 = np.asarray(reg.predict(x_te), dtype=np.float64) * y_sd + y_mu
            return interp_quantiles_grid(q7, ANCHOR_QS_7, q_levels)
        clf = xgb.XGBClassifier(
            objective=("binary:logistic" if n_classes == 2 else "multi:softprob"),
            num_class=(None if n_classes == 2 else n_classes),
            eval_metric=("logloss" if n_classes == 2 else "mlogloss"),
            tree_method="hist",
            device=dev_str,
            n_estimators=n_estimators,
            learning_rate=0.04,
            max_depth=max_depth,
            min_child_weight=3.0,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            early_stopping_rounds=(50 if use_es else None),
            random_state=seed,
            n_jobs=4,
        )
        if use_es:
            clf.fit(x_tr[tr_i], y_tr[tr_i], eval_set=[(x_tr[va_i], y_tr[va_i])], verbose=False)
        else:
            clf.fit(x_tr, y_tr)
        clf.set_params(device="cpu")
        return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Multi-Quantile LightGBM (MIT, Internal Early Stopping)
# ---------------------------------------------------------------------------
def fit_predict_lightgbm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    n_classes: int = 2,
    n_estimators: int = 1200,
    seed: int = 42,
) -> np.ndarray:
    import lightgbm as lgb

    tr_i, va_i = _internal_val_split(len(x_tr), y_tr, task_type, seed=seed)
    use_es = len(va_i) >= 16
    es_cb = [lgb.early_stopping(50, verbose=False)] if use_es else None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task_type == "regression":
            assert q_levels is not None
            yf = np.asarray(y_tr, dtype=np.float64)
            y_mu = float(np.mean(yf[tr_i]))
            y_sd = max(float(np.std(yf[tr_i])), 1e-5)
            yn = ((yf - y_mu) / y_sd).astype(np.float32)
            q7 = np.empty((len(x_te), len(ANCHOR_QS_7)), dtype=np.float64)
            for qi, alpha in enumerate(ANCHOR_QS_7):
                reg = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=float(alpha),
                    n_estimators=n_estimators,
                    learning_rate=0.045,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=3.0,
                    min_child_samples=20,
                    random_state=seed + qi,
                    n_jobs=4,
                    verbose=-1,
                )
                if use_es:
                    reg.fit(x_tr[tr_i], yn[tr_i], eval_set=[(x_tr[va_i], yn[va_i])], callbacks=es_cb)
                else:
                    reg.fit(x_tr, yn)
                q7[:, qi] = reg.predict(x_te) * y_sd + y_mu
            return interp_quantiles_grid(q7, ANCHOR_QS_7, q_levels)
        clf = lgb.LGBMClassifier(
            objective=("binary" if n_classes == 2 else "multiclass"),
            num_class=(None if n_classes == 2 else n_classes),
            n_estimators=n_estimators,
            learning_rate=0.045,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            min_child_samples=20,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        if use_es:
            clf.fit(x_tr[tr_i], y_tr[tr_i], eval_set=[(x_tr[va_i], y_tr[va_i])], callbacks=es_cb)
        else:
            clf.fit(x_tr, y_tr)
        return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. BSD-3 TabICLv2 In-Context Tabular Foundation Expert (soda-inria/tabicl)
# ---------------------------------------------------------------------------
def _slice_rows(x: object, idx: np.ndarray) -> object:
    """Slice rows cleanly for either `pd.DataFrame` (preserving native categoricals!) or `np.ndarray`."""
    if hasattr(x, "iloc"):
        return x.iloc[idx].reset_index(drop=True)
    return x[idx]


_TABICL_CACHE: dict[tuple[str, str], tuple] = {}
_INPRIORA_CACHE: dict[tuple[str, str, str], tuple] = {}


def _attach_tabicl_cache(est: object, ckpt_path: str, kind: str) -> None:
    """Cache loaded TabICLv2 weights in-process so multi-fold OOF never reloads from disk."""
    key = (ckpt_path, kind)
    orig_load = est._load_model

    def _cached_load() -> None:
        if key in _TABICL_CACHE:
            est.model_, est.model_config_, est.model_path_ = _TABICL_CACHE[key]
            return
        orig_load()
        _TABICL_CACHE[key] = (est.model_, est.model_config_, est.model_path_)

    est._load_model = _cached_load


def _attach_inpriora_cache(est: object, weights_dir: str, kind: str) -> None:
    """Cache loaded Inpriora weights on GPU in-process so multi-fold OOF never reloads from disk."""
    orig_load = est._load_model

    def _cached_load(k: str | None = None) -> None:
        eff_k = k or kind
        dev_str = str(getattr(est, "device_", getattr(est, "device", "cuda")))
        key = (weights_dir, eff_k, dev_str)
        if key in _INPRIORA_CACHE:
            est.model_, est.model_config_, est.model_paths_ = _INPRIORA_CACHE[key]
            return
        orig_load(k)
        _INPRIORA_CACHE[key] = (est.model_, est.model_config_, est.model_paths_)

    est._load_model = _cached_load


def fit_predict_tabicl_v2(
    x_tr: np.ndarray | object,
    y_tr: np.ndarray,
    x_te: np.ndarray | object,
    task_type: str,
    q_levels: np.ndarray | None = None,
    ckpt_dir: str = "/tab/weights/tabicl_v2",
    reg_ckpt_path: str | None = None,
    n_estimators: int = 8,
    max_context_rows: int = 16384,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run BSD-3 TabICLv2 Classifier or Regressor with clean row subsampling cap when N > max_context_rows."""
    from tabicl import TabICLClassifier, TabICLRegressor

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_context_rows:
        idx = rng.choice(n_tr, size=max_context_rows, replace=False)
        x_ctx, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    from pathlib import Path

    if task_type == "regression":
        assert q_levels is not None
        cand_path = reg_ckpt_path if reg_ckpt_path else f"{ckpt_dir}/tabicl-regressor-v2-20260212.ckpt"
        use_path = cand_path if Path(cand_path).is_file() else None
        reg = TabICLRegressor(
            model_path=use_path,
            checkpoint_version="tabicl-regressor-v2-20260212.ckpt",
            n_estimators=n_estimators,
            device=device,
            random_state=seed,
            verbose=False,
        )
        _attach_tabicl_cache(reg, use_path or "tabicl-regressor-v2-20260212.ckpt", "regression")
        reg.fit(x_ctx, y_ctx)
        # TabICLv2 native quantile output (9 deciles 0.1..0.9 by default, or exact requested grid!)
        try:
            q_raw = np.asarray(reg.predict(x_te, output_type="quantiles", alphas=list(q_levels)), dtype=np.float64)
            if q_raw.ndim == 2 and q_raw.shape[1] == len(q_levels):
                return np.sort(q_raw, axis=-1)
        except TypeError:
            pass
        q9 = np.asarray(reg.predict(x_te, output_type="quantiles"), dtype=np.float64)
        dec9 = np.linspace(0.1, 0.9, q9.shape[1], dtype=np.float64)
        return interp_quantiles_grid(q9, dec9, q_levels)

    cand_c_path = f"{ckpt_dir}/tabicl-classifier-v2-20260212.ckpt"
    use_c_path = cand_c_path if Path(cand_c_path).is_file() else None
    clf = TabICLClassifier(
        model_path=use_c_path,
        checkpoint_version="tabicl-classifier-v2-20260212.ckpt",
        n_estimators=n_estimators,
        device=device,
        random_state=seed,
        verbose=False,
    )
    _attach_tabicl_cache(clf, use_c_path or "tabicl-classifier-v2-20260212.ckpt", "classification")
    clf.fit(x_ctx, y_ctx)
    return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. BSD-3 Native Fine-Tuned TabICLv2 (`TabICLv2-FT` / Zitra-Tab-TTT!)
# ---------------------------------------------------------------------------
def fit_predict_tabicl_ft(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    ckpt_dir: str = "/tab/weights/tabicl_v2",
    epochs: int = 20,
    time_limit: float = 45.0,
    max_data_size: int = 8192,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Per-dataset fine-tuned BSD-3 TabICLv2 directly optimizing quantile pinball / cross-entropy!"""
    from tabicl import FinetunedTabICLClassifier, FinetunedTabICLRegressor

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_data_size:
        idx = rng.choice(n_tr, size=max_data_size, replace=False)
        x_ctx, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    if task_type == "regression":
        assert q_levels is not None
        reg = FinetunedTabICLRegressor(
            model_path=f"{ckpt_dir}/tabicl-regressor-v2-20260212.ckpt",
            epochs=epochs,
            learning_rate=1e-5,
            n_estimators_finetune=2,
            n_estimators_validation=2,
            n_estimators_inference=8,
            max_data_size=max_data_size,
            early_stopping=True,
            patience=5,
            time_limit=time_limit,
            device=device,
            random_state=seed,
            verbose=False,
        )
        reg.fit(x_ctx, y_ctx)
        try:
            q_raw = np.asarray(reg.predict(x_te, output_type="quantiles", alphas=list(q_levels)), dtype=np.float64)
            if q_raw.ndim == 2 and q_raw.shape[1] == len(q_levels):
                return np.sort(q_raw, axis=-1)
        except TypeError:
            pass
        q9 = np.asarray(reg.predict(x_te, output_type="quantiles"), dtype=np.float64)
        dec9 = np.linspace(0.1, 0.9, q9.shape[1], dtype=np.float64)
        return interp_quantiles_grid(q9, dec9, q_levels)

    clf = FinetunedTabICLClassifier(
        model_path=f"{ckpt_dir}/tabicl-classifier-v2-20260212.ckpt",
        epochs=epochs,
        learning_rate=1e-5,
        n_estimators_finetune=2,
        n_estimators_validation=2,
        n_estimators_inference=8,
        max_data_size=max_data_size,
        early_stopping=True,
        patience=5,
        eval_metric="log_loss",
        time_limit=time_limit,
        device=device,
        random_state=seed,
        verbose=False,
    )
    clf.fit(x_ctx, y_ctx)
    return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 7. Apache-2.0 Inpriora (Ant Group, Nov 2026 — 150K Context Rows, 100% Synthetic!)
# ---------------------------------------------------------------------------
def fit_predict_inpriora(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    weights_dir: str = "/tab/weights/inpriora",
    n_estimators: int = 8,
    max_context_rows: int = 100000,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run Apache-2.0 Inpriora (Adaptive Fourier + column rank + dual-branch ICL, up to 150K rows!)."""
    from inpriora import InprioraClassifier, InprioraRegressor

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_context_rows:
        idx = rng.choice(n_tr, size=max_context_rows, replace=False)
        x_ctx, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    if task_type == "regression":
        assert q_levels is not None
        reg = InprioraRegressor(
            model_path=f"{weights_dir}/regressor",
            n_estimators=n_estimators,
            device=device,
            random_seed=seed,
            offline=True,
            verbose=False,
        )
        _attach_inpriora_cache(reg, weights_dir, "regression")
        reg.fit(x_ctx, y_ctx)
        q_raw = np.asarray(reg.predict(x_te, output_type="quantiles", alphas=list(q_levels)), dtype=np.float64)
        return np.sort(q_raw, axis=-1)

    clf = InprioraClassifier(
        model_path=f"{weights_dir}/classifier",
        n_estimators=n_estimators,
        device=device,
        random_seed=seed,
        offline=True,
        verbose=False,
    )
    _attach_inpriora_cache(clf, weights_dir, "classification")
    clf.fit(x_ctx, y_ctx)
    return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 8. Apache-2.0 RealMLP_TD (pytabkit — Native Multi-Pinball Quantile MLP!)
# ---------------------------------------------------------------------------
def fit_predict_realmlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run Apache-2.0 pytabkit RealMLP_TD with native multi-pinball quantiles (regression) or probs."""
    from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor

    # RealMLP continuous columns require finite inputs; clean + append NaN indicators strictly on train
    z_tr, z_te = _preprocess_numeric_clean(x_tr, x_te)
    dev_str = "cuda:0" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    large_kw = {"n_epochs": 96, "batch_size": 1024} if len(z_tr) >= 25000 else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task_type == "regression":
            assert q_levels is not None
            qs_25 = np.linspace(0.02, 0.98, 25, dtype=np.float64)
            q_str = ",".join(f"{q:.2f}" for q in qs_25)
            metric = f"multi_pinball({q_str})"
            reg = RealMLP_TD_Regressor(
                device=dev_str,
                random_state=seed,
                verbosity=0,
                n_cv=1,
                n_refit=0,
                val_fraction=0.15,
                train_metric_name=metric,
                val_metric_name=metric,
                sort_quantile_predictions=True,
                **large_kw,
            )
            reg.fit(z_tr, y_tr)
            q_raw = np.asarray(reg.predict(z_te), dtype=np.float64)
            if q_raw.ndim == 1:
                q_raw = q_raw[:, None]
            return interp_quantiles_grid(q_raw, qs_25, q_levels)

        clf = RealMLP_TD_Classifier(
            device=dev_str,
            random_state=seed,
            verbosity=0,
            n_cv=1,
            n_refit=0,
            val_fraction=0.15,
            **large_kw,
        )
        clf.fit(z_tr, y_tr)
        return np.asarray(clf.predict_proba(z_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 9. Apache-2.0 TabSil (221.5M Multitask Column-Row Transformer, 999q, 100% Synthetic!)
# ---------------------------------------------------------------------------
_TABSIL_CACHE: dict[str, tuple] = {}


def bar_probs_to_quantiles(log_probs: np.ndarray, borders: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """Convert bar-distribution `(N, B)` log-probs + `(B+1,)` borders to exact `(N, Q)` quantiles."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lp = lp - np.max(lp, axis=-1, keepdims=True)
    probs = np.exp(lp)
    probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    b = np.asarray(borders, dtype=np.float64).copy()
    if len(b) >= 4:
        # Guard extreme unbounded half-normal outer edges if non-finite or wildly extrapolated
        inner_span = max(float(b[-2] - b[1]), 1e-6)
        if not np.isfinite(b[0]) or (b[1] - b[0]) > 5.0 * inner_span:
            b[0] = b[1] - 0.5 * inner_span
        if not np.isfinite(b[-1]) or (b[-1] - b[-2]) > 5.0 * inner_span:
            b[-1] = b[-2] + 0.5 * inner_span
    cdf = np.concatenate([np.zeros((len(probs), 1), dtype=np.float64), np.cumsum(probs, axis=-1)], axis=-1)
    cdf[:, -1] = 1.0
    n_rows = len(probs)
    tau = np.asarray(q_levels, dtype=np.float64)
    out = np.empty((n_rows, len(tau)), dtype=np.float64)
    # Vectorized per-row searchsorted on monotone CDF (fast even for 100K rows!)
    for i in range(n_rows):
        ci = cdf[i]
        idx = np.clip(np.searchsorted(ci, tau, side="right") - 1, 0, len(b) - 2)
        c0 = ci[idx]
        c1 = ci[idx + 1]
        frac = np.clip((tau - c0) / np.maximum(c1 - c0, 1e-12), 0.0, 1.0)
        out[i] = b[idx] + frac * (b[idx + 1] - b[idx])
    return np.sort(out, axis=-1)


def fit_predict_tabsil(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    weights_dir: str = "/tab/weights/tabsil",
    n_estimators: int = 8,
    max_context_rows: int = 32768,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run Apache-2.0 TabSil (221.5M Fourier+ECDF + 6 ISAB + 24 ICL layers, 999 quantiles!)."""
    import tabsil

    if weights_dir not in _TABSIL_CACHE:
        model, borders = tabsil.from_pretrained(weights_dir)
        _TABSIL_CACHE[weights_dir] = (model, borders)
    model, borders = _TABSIL_CACHE[weights_dir]

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_context_rows:
        idx = rng.choice(n_tr, size=max_context_rows, replace=False)
        x_ctx, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    tabsil.set_seed(seed)
    cat_idx = None
    if hasattr(x_ctx, "select_dtypes"):
        cat_cols = x_ctx.select_dtypes(include=["category"]).columns
        if len(cat_cols) > 0:
            cat_idx = [int(x_ctx.columns.get_loc(c)) for c in cat_cols]
    if task_type == "regression":
        assert q_levels is not None
        reg = tabsil.TabSilRegressor(
            model, borders, n_estimators=n_estimators, device=device, categorical_features_indices=cat_idx
        )
        reg.fit(x_ctx, y_ctx)
        log_p, b_orig = reg.predict_distribution(x_te)
        lp_np = log_p.detach().cpu().numpy() if hasattr(log_p, "detach") else np.asarray(log_p)
        b_np = b_orig.detach().cpu().numpy() if hasattr(b_orig, "detach") else np.asarray(b_orig)
        return bar_probs_to_quantiles(lp_np, b_np, q_levels)

    clf = tabsil.TabSilClassifier(model, n_estimators=n_estimators, device=device, categorical_features_indices=cat_idx)
    clf.fit(x_ctx, y_ctx)
    return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 10. Apache-2.0 Mitra-v2 (Amazon, 76.7M 2D Dual-Axis Transformer, 1,000-bin Head!)
# ---------------------------------------------------------------------------
_MITRA_PATCHED = False
_MITRA_VIEW_INSTALLED = False


def fit_predict_mitra_v2(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    task_type: str,
    q_levels: np.ndarray | None = None,
    weights_dir: str = "/tab/weights/mitra_v2",
    n_estimators: int = 1,
    fine_tune: bool = False,
    fine_tune_steps: int = 50,
    max_context_rows: int = 16384,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run Apache-2.0 Amazon Mitra-v2 (100% synthetic Hybrid SCM prior, 1,000-bin distributional head)."""
    global _MITRA_PATCHED, _MITRA_VIEW_INSTALLED
    from pathlib import Path
    import sys

    for cand in (
        "/tab/repos/mitra-finetune/src",
        "/tab/ag_pylib",
        str(Path(weights_dir).parents[1] / "repos/mitra-finetune/src"),
        str(Path(weights_dir).parents[1] / "ag_pylib"),
    ):
        if Path(cand).is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)
    from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier, MitraRegressor
    from mitra_finetune.distribution import RegressionDistribution
    from mitra_finetune.hooks import install_view
    from mitra_finetune.modes import BASELINE
    from mitra_finetune.patches import (
        capture_regression_distribution,
        install_d2h_sync_patch,
        install_reg_ce_patches,
        install_use_hf_patch,
    )

    if not _MITRA_PATCHED:
        install_use_hf_patch()
        install_d2h_sync_patch()
        install_reg_ce_patches(n_bins=1000)
        _MITRA_PATCHED = True
    if fine_tune and not _MITRA_VIEW_INSTALLED:
        # Activates the verified frozen Mitra-v2 FT recipe (lr=1e-5, warmup_steps=10, weight_decay=0.3, fast GPU loop!)
        # Guard _create_config so fine_tune=False calls stay strictly zero-shot (max_epochs=0) in the same process!
        install_view(BASELINE)
        import autogluon.tabular.models.mitra.sklearn_interface as _m_sk

        _hooked_create_cfg = _m_sk.MitraBase._create_config

        def _safe_create_cfg(self_m, *a, **kw):
            cfg, m_cls = _hooked_create_cfg(self_m, *a, **kw)
            if not getattr(self_m, "fine_tune", False):
                cfg.hyperparams["max_epochs"] = 0
            else:
                cfg.hyperparams["max_epochs"] = int(getattr(self_m, "fine_tune_steps", 50))
            return cfg, m_cls

        _m_sk.MitraBase._create_config = _safe_create_cfg
        _MITRA_VIEW_INSTALLED = True

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    # 2D dual-axis attention scales O(N*D); cap context rows adaptively by feature count to avoid CUDA OOM retries.
    d_cols = max(1, int(x_tr.shape[1]) if x_tr.ndim == 2 else 1)
    cell_budget = 200_000 if fine_tune else 400_000
    eff_max_rows = min(max_context_rows, max(1024, cell_budget // d_cols))
    if n_tr > eff_max_rows:
        idx = rng.choice(n_tr, size=eff_max_rows, replace=False)
        x_ctx, y_ctx = x_tr[idx], y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    # Mitra-v2 expects finite float32 arrays (handles clean numeric + NaN indicators)
    z_tr, z_te = _preprocess_numeric_clean(x_ctx, x_te)

    def _resolve_mitra_model(sub: str, repo_id: str, revision: str) -> str:
        local = Path(weights_dir) / sub
        if local.is_dir():
            return str(local)
        from huggingface_hub import snapshot_download

        try:
            return snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
        except Exception:
            return snapshot_download(repo_id=repo_id, revision=revision)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task_type == "regression":
            assert q_levels is not None
            reg_model = _resolve_mitra_model("regressor", "autogluon/mitra-regressor-2", "246c7d310fff04296a2388df5f448e3ffe809283")
            reg = MitraRegressor(
                hf_model=reg_model,
                n_estimators=max(1, int(n_estimators)),
                device=device,
                fine_tune=fine_tune,
                fine_tune_steps=(fine_tune_steps if fine_tune else 0),
                lr=1e-5,
                warmup_steps=5,
                patience=12,
                seed=seed,
                verbose=False,
            )
            reg.fit(z_tr, np.asarray(y_ctx, dtype=np.float32))
            with capture_regression_distribution() as col:
                _ = reg.predict(z_te)
            edges, probs, _ = col.stacked()
            dist = RegressionDistribution(bin_edges=edges, probabilities=probs)
            q_out = np.asarray(dist.quantile(q_levels), dtype=np.float64)
            return np.sort(q_out, axis=-1)

        clf_model = _resolve_mitra_model("classifier", "autogluon/mitra-classifier-2", "edada0d20759c58ada8c8605c25f22f6e98ea5f0")
        clf = MitraClassifier(
            hf_model=clf_model,
            n_estimators=max(1, int(n_estimators)),
            device=device,
            fine_tune=fine_tune,
            fine_tune_steps=(fine_tune_steps if fine_tune else 0),
            lr=1e-5,
            warmup_steps=5,
            patience=12,
            seed=seed,
            verbose=False,
        )
        clf.fit(z_tr, np.asarray(y_ctx, dtype=np.int64))
        return np.asarray(clf.predict_proba(z_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 11. Pure Apache-2.0 Xiaomi-TabLDM (Sparse MoE + Attention Residual SCM TFM!)
# ---------------------------------------------------------------------------
def fit_predict_xiaomi_tabldm(
    x_tr: np.ndarray | object,
    y_tr: np.ndarray,
    x_te: np.ndarray | object,
    task_type: str,
    q_levels: np.ndarray | None = None,
    weights_dir: str = "/tab/weights/xiaomi_tabldm",
    n_estimators: int = 8,
    max_context_rows: int = 16384,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run Pure Apache-2.0 Xiaomi-TabLDM (100% synthetic SCM, native DataFrame & quantile output!)."""
    from pathlib import Path
    import sys

    for cand in ("/tab/repos/xiaomi-tabldm", str(Path(weights_dir).parents[1] / "repos/xiaomi-tabldm")):
        if Path(cand).is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)
    from tabldm import TabLDMClassifier, TabLDMRegressor

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_context_rows:
        idx = rng.choice(n_tr, size=max_context_rows, replace=False)
        x_ctx, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx, y_ctx = x_tr, y_tr

    dev_str = "cuda:0" if (device == "cuda" and torch.cuda.is_available()) else device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if task_type == "regression":
            assert q_levels is not None
            reg = TabLDMRegressor(
                model_path=f"{weights_dir}/checkpoints/reg_default.ckpt",
                n_estimators=max(1, int(n_estimators)),
                enhance_candidates=False,
                device=dev_str,
                random_state=seed,
                verbose=False,
            )
            reg.fit(x_ctx, np.asarray(y_ctx, dtype=np.float32))
            q_raw = np.asarray(reg.predict(x_te, output_type="quantiles", alphas=list(q_levels)), dtype=np.float64)
            return np.sort(q_raw, axis=-1)

        clf = TabLDMClassifier(
            model_path=f"{weights_dir}/checkpoints/clf_default.ckpt",
            n_estimators=max(1, int(n_estimators)),
            enhance_candidates=False,
            device=dev_str,
            random_state=seed,
            verbose=False,
        )
        clf.fit(x_ctx, np.asarray(y_ctx, dtype=np.int64))
        return np.asarray(clf.predict_proba(x_te), dtype=np.float64)


# ---------------------------------------------------------------------------
# 12. NVIDIA Kumo-Tabular Large (OpenMDW-1.1 Commercial Weights + Apache-2.0 Code!)
#     #1 Commercially Usable on TabArena (2,075.3 Elo) & 999 Exact Quantiles (0.001..0.999)!
# ---------------------------------------------------------------------------
_KUMO_CACHE: dict[tuple[str, str, str], object] = {}


def _to_signed_integers_df(df):
    """Cast uint16/uint32/uint64 columns to signed int64/float64 cleanly for `sdm.TableTensor`."""
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        return df
    casts = {}
    for col, dtype in df.dtypes.items():
        if dtype.kind == "u" and dtype.itemsize > 1:
            fits = dtype.itemsize < 8 or df[col].max() <= np.iinfo(np.int64).max
            casts[col] = "int64" if fits else "float64"
    return df.astype(casts) if casts else df


def fit_predict_kumo_tabular(
    x_tr: np.ndarray | object,
    y_tr: np.ndarray,
    x_te: np.ndarray | object,
    task_type: str,
    q_levels: np.ndarray | None = None,
    weights_dir: str = "/tab/weights/kumo_tabular",
    size: str = "large",
    n_estimators: int = 16,
    max_context_rows: int = 100000,
    device: str = "cuda",
    seed: int = 42,
) -> np.ndarray:
    """Run NVIDIA Kumo-Tabular Large (100% synthetic prior, OpenMDW-1.1 commercial weights, 999 quantiles!)."""
    from pathlib import Path
    import sys

    import pandas as pd

    for cand in ("/tab/sdm_pylib", str(Path(weights_dir).parents[1] / "sdm_pylib")):
        if Path(cand).is_dir() and cand not in sys.path:
            sys.path.insert(0, cand)
    import sdm

    task = "regression" if task_type == "regression" else "classification"
    dev = torch.device("cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    cache_key = (weights_dir, size, task)
    if cache_key not in _KUMO_CACHE:
        ckpt_name = "regressor.pt" if task == "regression" else "classifier.pt"
        ckpt_path = Path(weights_dir) / size / ckpt_name
        net = sdm.models.KumoTabular(task=task, size=size, pretrained=False, device="meta").models[task]
        state = torch.load(ckpt_path, map_location=dev, weights_only=True)
        net.load_state_dict(state, assign=True)
        net.eval()
        _KUMO_CACHE[cache_key] = net
    net = _KUMO_CACHE[cache_key]

    est = sdm.models.KumoTabular(task=task, size=size, pretrained=False, device="meta")
    est.models[task] = net
    est.eval()

    rng = np.random.default_rng(seed)
    n_tr = len(x_tr)
    if n_tr > max_context_rows:
        idx = rng.choice(n_tr, size=max_context_rows, replace=False)
        x_ctx_raw, y_ctx = _slice_rows(x_tr, idx), y_tr[idx]
    else:
        x_ctx_raw, y_ctx = x_tr, y_tr

    # Convert to clean DataFrame preserving integer & categorical dtypes for sdm.infer_stypes!
    if isinstance(x_ctx_raw, pd.DataFrame):
        df_tr = _to_signed_integers_df(x_ctx_raw.reset_index(drop=True))
        df_te = _to_signed_integers_df(x_te.reset_index(drop=True))
    else:
        arr_tr = np.asarray(x_ctx_raw, dtype=np.float32)
        arr_te = np.asarray(x_te, dtype=np.float32)
        cols = [f"f{i}" for i in range(arr_tr.shape[1])]
        df_tr = pd.DataFrame(arr_tr, columns=cols)
        df_te = pd.DataFrame(arr_te, columns=cols)

    # Replace inf/-inf in numeric columns cleanly so Kumo float64 stats never see inf
    for c in df_tr.select_dtypes(include="number").columns:
        v_tr = df_tr[c].to_numpy(dtype=np.float64)
        if np.isinf(v_tr).any():
            df_tr = df_tr.copy()
            df_tr[c] = df_tr[c].replace([np.inf, -np.inf], np.nan)
        v_te = df_te[c].to_numpy(dtype=np.float64)
        if np.isinf(v_te).any():
            df_te = df_te.copy()
            df_te[c] = df_te[c].replace([np.inf, -np.inf], np.nan)

    stypes = sdm.infer_stypes(df_tr, unsupported="drop")
    # Build separate TableTensors matching NVIDIA's official TabArena Kumo wrapper (zero test-dict contamination!)
    x_ctx_tt = sdm.TableTensor.from_pandas(df=df_tr, stypes=stypes).to(dev)
    x_qry_tt = sdm.TableTensor.from_pandas(df=df_te, stypes=stypes)

    t_col = "__target__"
    if task == "regression":
        y_df = pd.DataFrame({t_col: np.asarray(y_ctx, dtype=np.float64)})
        y_ctx_tt = sdm.TableTensor.from_pandas(df=y_df, stypes={t_col: "numerical"}).to(dev)
    else:
        y_int = np.asarray(y_ctx, dtype=np.int64)
        y_df = pd.DataFrame({t_col: pd.Categorical(y_int, categories=sorted(np.unique(y_int).tolist()))})
        y_ctx_tt = sdm.TableTensor.from_pandas(df=y_df, stypes={t_col: "categorical"}).to(dev)

    n_est_use = max(1, int(n_estimators))
    # Compute official SDM memory-aware estimator_batch_size capped safely so multi-worker GPUs NEVER OOM!
    # Fast-path for small/medium tables (< 8K rows, <= 128 cols): fits cleanly in < 4 GB without probe overhead!
    est_bs: int | None = None
    if dev.type == "cuda":
        if len(df_tr) <= 8192 and df_tr.shape[1] <= 128:
            est_bs = n_est_use
        else:
            torch.cuda.empty_cache()
            try:
                from sdm.models.kumo.tabular import estimate_fit_batch_size

                free_bytes = int(torch.cuda.mem_get_info(dev)[0])
                mem_budget = min(int(free_bytes * 0.35), 36 * 1024**3)
                est_bs = max(
                    1,
                    int(
                        estimate_fit_batch_size(
                            model=est,
                            x=x_ctx_tt,
                            y=y_ctx_tt[:0],
                            num_estimators=n_est_use,
                            memory_budget=mem_budget,
                        )
                    ),
                )
            except Exception:
                est_bs = min(n_est_use, 4 if len(df_tr) >= 15000 else n_est_use)

    gen = torch.Generator(device=dev).manual_seed(int(seed))
    n_te = len(df_te)
    # Chunked query prediction with automatic OOM halving for BOTH fit & predict!
    q_batch = min(n_te, 2048)
    outs = []
    col_names_cls = None
    # Match official TabArena KumoTabularModel float16 autocast on CUDA!
    amp_dtype = torch.float16
    with (
        warnings.catch_warnings(),
        torch.inference_mode(),
        torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")),
    ):
        warnings.simplefilter("ignore")
        # Fit context KV cache with OOM-safe estimator_batch_size halving + transient retry!
        cur_ebs = est_bs if est_bs is not None else n_est_use
        oom_retries = 0
        while True:
            try:
                est.fit(
                    x=x_ctx_tt,
                    y=y_ctx_tt,
                    num_estimators=n_est_use,
                    estimator_batch_size=cur_ebs,
                    generator=gen,
                )
                break
            except torch.cuda.OutOfMemoryError:
                est._cache = None
                torch.cuda.empty_cache()
                if cur_ebs > 1:
                    cur_ebs = max(1, cur_ebs // 2)
                elif oom_retries < 2:
                    import gc
                    import time

                    oom_retries += 1
                    gc.collect()
                    torch.cuda.empty_cache()
                    time.sleep(2.0)
                else:
                    raise
        start = 0
        while start < n_te:
            end = min(n_te, start + q_batch)
            try:
                out_b = est.predict(x_qry_tt[start:end].to(dev))
                arr_b = out_b.numerical.float().cpu().numpy()
                if task == "classification" and col_names_cls is None:
                    col_names_cls = list(out_b.columns[sdm.Stype.numerical])
                outs.append(arr_b)
                start = end
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if q_batch <= 128:
                    raise
                q_batch = max(128, q_batch // 2)

    raw_out = np.concatenate(outs, axis=0)
    est._cache = None
    del est, x_ctx_tt, x_qry_tt, y_ctx_tt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if task == "regression":
        assert q_levels is not None
        # Kumo-Tabular outputs exact 999 quantiles q001..q999 (0.001..0.999)!
        q999 = np.sort(np.asarray(raw_out, dtype=np.float64), axis=-1)
        src_grid = np.linspace(0.001, 0.999, q999.shape[1], dtype=np.float64)
        return interp_quantiles_grid(q999, src_grid, q_levels)

    # Classification: align output columns strictly to sorted integer labels 0..K-1
    probs = np.asarray(raw_out, dtype=np.float64)
    uniq_cls = sorted(int(c) for c in np.unique(y_ctx))
    k_cls = len(uniq_cls)
    if col_names_cls is not None and len(col_names_cls) == probs.shape[1]:
        # Column names are typically int class labels or strings like "0", "1", "__target__=0"
        parsed = []
        for cn in col_names_cls:
            s_cn = str(cn).split("=")[-1]
            try:
                parsed.append(int(float(s_cn)))
            except Exception:
                parsed.append(-1)
        if set(parsed) == set(uniq_cls):
            order = [parsed.index(c) for c in uniq_cls]
            probs = probs[:, order]
    probs = np.clip(probs, 1e-12, 1.0)
    if probs.shape[1] != k_cls:
        probs = probs[:, :k_cls]
    return probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
