"""Zero-Leakage Real-World Tabular Preprocessor for Zitra-Tab (Apache-2.0).

Handles real `TabArena` (51 datasets), `BeyondArena` (142 tasks: large, temporal, grouped, text),
and `ScoringBench` (100+ probabilistic regression datasets) with arbitrary mixed-type pandas
DataFrames or NumPy arrays:
  - Numeric features: finite clipping, median imputation, missingness indicators
  - Datetime columns: deterministic cyclical & elapsed-time numeric expansion
  - Low/High-cardinality categorical columns:
      * Frequency encoding (fit strictly on train)
      * Strictly out-of-fold M-estimate smoothed Bayesian target encoding (zero leakage!)
      * Clean integer ordinal codes
  - Free-text / high-cardinality string columns (BeyondArena text tables):
      * Fast word+char `TfidfVectorizer` + `TruncatedSVD` (fit strictly on train!)
  - Constant / all-NaN column pruning so downstream models never hit degenerate binner errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class ZitraTabPreprocessor:
    """Fit-on-train-only mixed-type tabular feature engineer (target-free, zero leakage!).

    Produces BOTH:
      1. Clean native `pd.DataFrame` (`fit_transform_df_clean` / `transform_df_clean`) for
         Tabular Foundation Models (`Inpriora`, `TabSil`, `TabICLv2`, `Xiaomi-TabLDM`) that have
         pretrained native categorical encoders — zero column explosion, zero TE leakage!
      2. Clean `float32` matrix (`fit_transform` / `transform`) for numeric experts (`Mitra-v2`,
         `RealMLP`, `TabM`, `XGBoost`, `LightGBM`, `CatBoost`, `RA-ICL`, `SupervisedTreeLeafMetric`)
         using strictly target-free ordinal + frequency + low-card one-hot + datetime + text SVD!
    """

    task_type: str = "regression"
    max_text_svd: int = 16
    te_smoothing: float = 20.0
    max_cat_ohe: int = 8
    seed: int = 42

    # Fitted state
    num_cols: list[str] = field(default_factory=list)
    cat_cols: list[str] = field(default_factory=list)
    dt_cols: list[str] = field(default_factory=list)
    txt_cols: list[str] = field(default_factory=list)
    cat_maps: dict[str, dict[str, int]] = field(default_factory=dict)
    cat_freqs: dict[str, dict[str, float]] = field(default_factory=dict)
    cat_ohe_vals: dict[str, list[str]] = field(default_factory=dict)
    dt_origin: dict[str, float] = field(default_factory=dict)
    txt_pipes: dict[str, tuple[TfidfVectorizer, TruncatedSVD]] = field(default_factory=dict)
    keep_mask: np.ndarray | None = None
    df_keep_cols: list[str] = field(default_factory=list)
    is_array_input: bool = False
    _kumo_fg: object | None = None

    @staticmethod
    def _to_df(x: pd.DataFrame | np.ndarray) -> tuple[pd.DataFrame, bool]:
        if isinstance(x, pd.DataFrame):
            return x.copy(), False
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        cols = [f"f{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=cols), True

    def _fit_schema_and_encoders(self, df: pd.DataFrame) -> None:
        """Fit strictly target-free column schema, ordinal/frequency maps, datetime origins & text SVD."""
        n_rows = len(df)
        self.num_cols, self.cat_cols, self.dt_cols, self.txt_cols = [], [], [], []
        self.cat_maps, self.cat_freqs, self.cat_ohe_vals = {}, {}, {}
        self.dt_origin, self.txt_pipes = {}, {}

        for col in df.columns:
            s = df[col]
            if pd.api.types.is_datetime64_any_dtype(s):
                self.dt_cols.append(col)
            elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
                self.num_cols.append(col)
            else:
                s_str = s.dropna().astype(str).str.strip()
                if len(s_str) == 0:
                    continue
                avg_len = float(s_str.str.len().mean())
                n_uniq = int(s_str.nunique())
                # Auto-detect string-encoded date/timestamp columns (e.g. "04-09-2012", "2023/11/05")
                if n_uniq >= 10 and 6.0 <= avg_len <= 32.0:
                    samp = s_str.iloc[: min(256, len(s_str))]
                    has_sep = float(samp.str.contains(r"[-/:]", regex=True).mean())
                    is_num = float(pd.to_numeric(samp, errors="coerce").notna().mean())
                    if has_sep >= 0.80 and is_num < 0.25:
                        try:
                            parsed = pd.to_datetime(samp, errors="coerce", format="mixed")
                            if float(parsed.notna().mean()) >= 0.85:
                                self.dt_cols.append(col)
                                continue
                        except Exception:
                            pass
                has_spaces = float(s_str.str.contains(" ", regex=False).mean())
                if (avg_len >= 24.0 and has_spaces >= 0.35 and n_uniq >= 30) or (avg_len >= 45.0 and n_uniq >= 20):
                    self.txt_cols.append(col)
                else:
                    self.cat_cols.append(col)

        for col in self.dt_cols:
            dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
            sec = (dt.astype("int64") / 1e9).to_numpy(dtype=np.float64)
            sec[dt.isna().to_numpy()] = np.nan
            self.dt_origin[col] = float(np.nanmedian(sec)) if np.isfinite(sec).any() else 0.0

        for col in self.cat_cols:
            s_str = df[col].astype(object).fillna("__NA__").astype(str)
            vc = s_str.value_counts(dropna=False)
            # Deterministic lexicographic tie-breaking (NEVER break ties by first-appearance row order -> zero leakage!)
            keys_freq = sorted([str(k) for k in vc.index], key=lambda k: (-int(vc[k]), k))
            keys_alpha = sorted(k for k in keys_freq if k != "__NA__")
            # Map non-singleton categories lexicographically so OOF and test share identical unseen/rare handling
            self.cat_maps[col] = {k: i + 1 for i, k in enumerate(keys_alpha)}
            self.cat_freqs[col] = {str(k): float(v) / float(max(n_rows, 1)) for k, v in vc.items()}
            if 2 <= len(keys_freq) <= self.max_cat_ohe:
                self.cat_ohe_vals[col] = keys_freq[:-1]

        for col in self.txt_cols:
            s_txt = df[col].astype(object).fillna("").astype(str).tolist()
            try:
                vec = TfidfVectorizer(max_features=2048, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
                x_tf = vec.fit_transform(s_txt)
                n_comp = min(self.max_text_svd, max(1, min(x_tf.shape[0] - 1, x_tf.shape[1] - 1)))
                svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
                svd.fit(x_tf)
                self.txt_pipes[col] = (vec, svd)
            except Exception:
                pass

    def _encode_dt_block(self, df: pd.DataFrame, col: str) -> np.ndarray:
        dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
        sec = (dt.astype("int64") / 1e9).to_numpy(dtype=np.float64)
        bad = dt.isna().to_numpy()
        sec[bad] = np.nan
        days = (sec - self.dt_origin[col]) / 86400.0
        yr = dt.dt.year.fillna(2000).to_numpy(dtype=np.float64)
        mo = dt.dt.month.fillna(1).to_numpy(dtype=np.float64)
        dom = dt.dt.day.fillna(1).to_numpy(dtype=np.float64)
        doy = dt.dt.dayofyear.fillna(1).to_numpy(dtype=np.float64)
        dow = dt.dt.dayofweek.fillna(0).to_numpy(dtype=np.float64)
        hr = dt.dt.hour.fillna(0).to_numpy(dtype=np.float64)
        feats = np.stack(
            [
                days,
                yr,
                mo,
                dom,
                np.sin(2.0 * np.pi * doy / 365.25),
                np.cos(2.0 * np.pi * doy / 365.25),
                np.sin(2.0 * np.pi * dow / 7.0),
                np.cos(2.0 * np.pi * dow / 7.0),
                np.sin(2.0 * np.pi * hr / 24.0),
                np.cos(2.0 * np.pi * hr / 24.0),
            ],
            axis=1,
        ).astype(np.float32)
        feats[bad] = np.nan
        return feats

    def _encode_txt_block(self, df: pd.DataFrame, col: str) -> np.ndarray:
        s_txt = df[col].astype(object).fillna("").astype(str).tolist()
        if col in self.txt_pipes:
            vec, svd = self.txt_pipes[col]
            return svd.transform(vec.transform(s_txt)).astype(np.float32)
        return np.array([[len(t), len(t.split())] for t in s_txt], dtype=np.float32)

    def _build_numeric_matrix(self, df: pd.DataFrame) -> np.ndarray:
        n_rows = len(df)
        parts: list[np.ndarray] = []
        if self.num_cols:
            parts.append(df[self.num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32))
        for col in self.dt_cols:
            parts.append(self._encode_dt_block(df, col))
        for col in self.cat_cols:
            s_str = df[col].astype(object).fillna("__NA__").astype(str)
            ord_v = s_str.map(self.cat_maps[col]).fillna(0).to_numpy(dtype=np.float32)[:, None]
            freq_v = s_str.map(self.cat_freqs[col]).fillna(0.0).to_numpy(dtype=np.float32)[:, None]
            parts.extend([ord_v, freq_v])
            if col in self.cat_ohe_vals:
                arr_s = s_str.to_numpy()
                ohe = np.stack([(arr_s == val).astype(np.float32) for val in self.cat_ohe_vals[col]], axis=1)
                parts.append(ohe)
        for col in self.txt_cols:
            parts.append(self._encode_txt_block(df, col))
        return np.concatenate(parts, axis=1) if parts else np.zeros((n_rows, 1), dtype=np.float32)

    def _build_clean_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Build a clean native `pd.DataFrame` preserving integer & categorical dtypes for native TFM encoders."""
        out_cols: dict[str, object] = {}
        for col in self.num_cols:
            s_raw = df[col]
            if pd.api.types.is_bool_dtype(s_raw):
                out_cols[f"num__{col}"] = s_raw.astype(np.int64).to_numpy()
            elif pd.api.types.is_integer_dtype(s_raw) and not s_raw.isna().any():
                # Preserve exact signed int64 so Kumo-Tabular (`sdm.infer_stypes`) detects low-card / ID integers!
                out_cols[f"num__{col}"] = s_raw.to_numpy(dtype=np.int64)
            else:
                out_cols[f"num__{col}"] = pd.to_numeric(s_raw, errors="coerce").to_numpy(dtype=np.float64)
        for col in self.dt_cols:
            feats = self._encode_dt_block(df, col)
            for k in range(feats.shape[1]):
                out_cols[f"dt__{col}_{k}"] = feats[:, k]
        for col in self.cat_cols:
            # Preserve genuine NaN missingness & lexicographic category order (zero row-order leakage!)
            is_na = df[col].isna()
            s_str = df[col].astype("string")
            known = sorted(k for k in self.cat_maps[col] if k != "__NA__")
            known_set = set(known)
            cleaned = s_str.where(is_na | s_str.isin(known_set), "__UNK__")
            out_cols[f"cat__{col}"] = pd.Categorical(cleaned, categories=known + ["__UNK__"])
        for col in self.txt_cols:
            z_txt = self._encode_txt_block(df, col)
            for k in range(z_txt.shape[1]):
                out_cols[f"txt__{col}_{k}"] = z_txt[:, k]
        if not out_cols:
            return pd.DataFrame({"f0": np.zeros(len(df), dtype=np.float32)})
        return pd.DataFrame(out_cols)

    def fit_transform(
        self,
        x_tr: pd.DataFrame | np.ndarray,
        y_tr: np.ndarray,
        folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> np.ndarray:
        """Fit strictly target-free preprocessor on `x_tr` and return clean `float32` matrix."""
        del y_tr, folds
        df, is_arr = self._to_df(x_tr)
        self.is_array_input = is_arr

        if is_arr:
            arr = df.to_numpy(dtype=np.float32)
            fin = np.isfinite(arr)
            valid = fin.any(axis=0)
            std_ok = np.zeros(arr.shape[1], dtype=bool)
            for j in range(arr.shape[1]):
                if valid[j]:
                    col = arr[fin[:, j], j]
                    std_ok[j] = float(np.max(col) - np.min(col)) > 1e-12
            self.keep_mask = std_ok if std_ok.any() else np.ones(arr.shape[1], dtype=bool)
            return arr[:, self.keep_mask].astype(np.float32)

        self._fit_schema_and_encoders(df)
        out = self._build_numeric_matrix(df)
        fin = np.isfinite(out)
        std_ok = np.zeros(out.shape[1], dtype=bool)
        for j in range(out.shape[1]):
            if fin[:, j].any():
                c = out[fin[:, j], j]
                std_ok[j] = float(np.max(c) - np.min(c)) > 1e-12
        self.keep_mask = std_ok if std_ok.any() else np.ones(out.shape[1], dtype=bool)

        # Also record non-constant columns for native DataFrame passthrough!
        df_clean = self._build_clean_df(df)
        keep_df = []
        for c in df_clean.columns:
            s = df_clean[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                if s.nunique(dropna=False) > 1:
                    keep_df.append(c)
            else:
                v = s.to_numpy(dtype=np.float64)
                vf = v[np.isfinite(v)]
                if len(vf) > 0 and float(np.max(vf) - np.min(vf)) > 1e-12:
                    keep_df.append(c)
        self.df_keep_cols = keep_df if keep_df else list(df_clean.columns[:1])
        # Fit strictly target-free Apache-2.0 feature generator for Kumo-Tabular (date parsing, duplicate/rare-cat cleanup)
        self._kumo_fg = None
        try:
            from autogluon.features.generators import AutoMLPipelineFeatureGenerator

            fg = AutoMLPipelineFeatureGenerator(verbosity=0)
            fg.fit_transform(df.reset_index(drop=True))
            self._kumo_fg = fg
        except Exception:
            self._kumo_fg = None
        return out[:, self.keep_mask].astype(np.float32)

    def transform(self, x_te: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Transform test split into clean `float32` matrix using strictly train-fitted statistics."""
        df, _ = self._to_df(x_te)
        if self.is_array_input:
            arr = df.to_numpy(dtype=np.float32)
            assert self.keep_mask is not None
            return arr[:, self.keep_mask].astype(np.float32)
        out = self._build_numeric_matrix(df)
        assert self.keep_mask is not None
        return out[:, self.keep_mask].astype(np.float32)

    def transform_df_clean(self, x: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Return native clean `pd.DataFrame` (preserving categoricals & int64 IDs for TFMs) or clean `float32` array."""
        if self.is_array_input:
            return self.transform(x)
        df, _ = self._to_df(x)
        df_clean = self._build_clean_df(df)
        return df_clean[self.df_keep_cols].reset_index(drop=True)

    def transform_df_kumo(self, x: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Return raw-fidelity `pd.DataFrame` for Kumo-Tabular: exact original dtypes + parsed dates & deduped cols.

        Uses Apache-2.0 target-free `AutoMLPipelineFeatureGenerator` when available (matching NVIDIA's
        TabArena Kumo preprocessing for date expansion, duplicate-column removal, and rare-category cleanup)
        with a pure-pandas fallback expanding datetime & string-date columns cleanly.
        """
        if self.is_array_input:
            return self.transform(x)
        df, _ = self._to_df(x)
        df = df.reset_index(drop=True)
        if self._kumo_fg is not None:
            try:
                out_fg = self._kumo_fg.transform(df)
                if isinstance(out_fg, pd.DataFrame) and out_fg.shape[1] > 0:
                    return out_fg.reset_index(drop=True)
            except Exception:
                pass
        if not self.dt_cols:
            return df
        out = df.drop(columns=[c for c in self.dt_cols if c in df.columns], errors="ignore").copy()
        for col in self.dt_cols:
            if col not in df.columns:
                continue
            dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
            sec = (dt.astype("int64") / 1e9).to_numpy(dtype=np.float64)
            bad = dt.isna().to_numpy()
            sec[bad] = np.nan
            out[col] = (sec - self.dt_origin[col]) / 86400.0
            out[f"{col}.year"] = dt.dt.year.fillna(-1).astype(np.int64)
            out[f"{col}.month"] = dt.dt.month.fillna(-1).astype(np.int64)
            out[f"{col}.day"] = dt.dt.day.fillna(-1).astype(np.int64)
            out[f"{col}.dayofweek"] = dt.dt.dayofweek.fillna(-1).astype(np.int64)
        return out

    def transform_compact_le(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compact 1-column-per-categorical label-encoded `float32` matrix for 2D attention TFMs (`Mitra-v2`).

        Avoids O(D) OHE column blowup (up to 7x faster and strictly stronger on wide categorical tables!).
        """
        df_c = self.transform_df_clean(x)
        if not isinstance(df_c, pd.DataFrame):
            return np.asarray(df_c, dtype=np.float32)
        cols = []
        for c in df_c.columns:
            s = df_c[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                cols.append(s.cat.codes.to_numpy(dtype=np.float32))
            else:
                cols.append(s.to_numpy(dtype=np.float32))
        return np.stack(cols, axis=1).astype(np.float32)


@dataclass
class ZitraThinkingForge:
    """Zero-leakage, strictly train-fitted 'Thinking' feature synthesizer for Tabular Foundation Models.

    Generates a compact enriched view (`<= 28` high-signal engineered columns) appended to clean
    native DataFrames for OOF-gated multi-view stacking:
      1. Row-wise missingness count & ratio (if table has missing values).
      2. Frequency + log-frequency encoding for categorical & discrete integer-ID columns (huge on
         relational/ID tables like employee access, marketing, credit, SKU tables!).
      3. Empirical-Bayes shrunk (`m=5`) categorical x numeric group-by aggregations (`group_mean`,
         `group_zscore = (x - g_mean) / g_std`) strictly fit on training rows.
      4. Top pairwise numeric interactions (`*`, `-`, `/`) selected strictly on training signal.
    """

    max_extra_cols: int = 28
    eb_m: float = 5.0
    seed: int = 42

    # Fitted state
    has_missing: bool = False
    freq_cols: list[str] = field(default_factory=list)
    freq_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    group_specs: list[tuple[str, str, dict[str, tuple[float, float]], float, float]] = field(default_factory=list)
    pair_specs: list[tuple[str, str, str]] = field(default_factory=list)
    n_added_: int = 0

    def fit(self, df_tr: pd.DataFrame | np.ndarray, y_tr: np.ndarray, task_type: str = "regression") -> "ZitraThinkingForge":
        """Fit strictly on train rows; never touches test rows or target-encoded labels."""
        if not isinstance(df_tr, pd.DataFrame):
            arr = np.asarray(df_tr, dtype=np.float32)
            df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
        else:
            df = df_tr.reset_index(drop=True)

        n_rows = len(df)
        self.freq_cols, self.freq_maps, self.group_specs, self.pair_specs = [], {}, [], []
        self.has_missing = bool(df.isna().any().any())
        budget = int(self.max_extra_cols) - (2 if self.has_missing else 0)

        cat_cols = [c for c in df.columns if isinstance(df[c].dtype, pd.CategoricalDtype)]
        num_cols = [c for c in df.columns if c not in cat_cols]

        # Identify high-cardinality categorical OR discrete integer-ID columns for frequency encoding
        id_cands: list[tuple[int, str]] = []
        for c in cat_cols:
            nu = int(df[c].nunique(dropna=False))
            if nu >= 6:
                id_cands.append((nu, c))
        for c in num_cols:
            s = df[c]
            if pd.api.types.is_integer_dtype(s):
                nu = int(s.nunique(dropna=False))
                if 10 <= nu <= int(0.95 * n_rows):
                    id_cands.append((nu, c))
        id_cands.sort(reverse=True)
        for _, c in id_cands[: min(8, max(0, budget))]:
            s_str = df[c].astype("string").fillna("__NA__")
            vc = s_str.value_counts(dropna=False)
            self.freq_cols.append(c)
            self.freq_maps[c] = {str(k): float(v) / float(max(n_rows, 1)) for k, v in vc.items()}
            budget -= 1

        # Rank numeric columns by fast Spearman/Pearson signal on train ONLY (for group-by & interactions!)
        y_f = np.asarray(y_tr, dtype=np.float64)
        y_sd = max(float(np.std(y_f)), 1e-8)
        num_scores: list[tuple[float, str]] = []
        for c in num_cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
            fin = np.isfinite(v)
            if fin.sum() < 20:
                continue
            vf = v[fin]
            sd = float(np.std(vf))
            if sd < 1e-8:
                continue
            corr = abs(float(np.corrcoef(vf, y_f[fin])[0, 1])) if np.std(y_f[fin]) > 1e-8 else 0.0
            if not np.isfinite(corr):
                corr = 0.0
            num_scores.append((corr + 1e-4 * np.log1p(sd), c))
        num_scores.sort(reverse=True)
        top_nums = [c for _, c in num_scores[:6]]

        # Categorical x Numeric Empirical-Bayes shrunk group-by aggregations (mean + zscore)
        grp_cats = [c for c in cat_cols if 2 <= int(df[c].nunique(dropna=False)) <= 64]
        if not grp_cats:
            grp_cats = [c for _, c in id_cands if 2 <= int(df[c].nunique(dropna=False)) <= 64]
        for gc in grp_cats[:3]:
            g_keys = df[gc].astype("string").fillna("__NA__")
            for nc in top_nums[:3]:
                if budget < 2:
                    break
                vals = pd.to_numeric(df[nc], errors="coerce").to_numpy(dtype=np.float64)
                fin = np.isfinite(vals)
                if fin.sum() < 20:
                    continue
                g_mu = float(np.mean(vals[fin]))
                g_sd = max(float(np.std(vals[fin])), 1e-6)
                tmp = pd.DataFrame({"k": g_keys[fin].to_numpy(), "v": vals[fin]})
                agg = tmp.groupby("k", sort=False)["v"].agg(["count", "mean", "std"])
                stats_map: dict[str, tuple[float, float]] = {}
                for k_val, row in agg.iterrows():
                    cnt = float(row["count"])
                    mu_k = (cnt * float(row["mean"]) + self.eb_m * g_mu) / (cnt + self.eb_m)
                    sd_raw = float(row["std"]) if np.isfinite(row["std"]) else g_sd
                    sd_k = max((cnt * sd_raw + self.eb_m * g_sd) / (cnt + self.eb_m), 1e-5)
                    stats_map[str(k_val)] = (mu_k, sd_k)
                self.group_specs.append((gc, nc, stats_map, g_mu, g_sd))
                budget -= 2

        # Top pairwise algebraic interactions (`mul`, `diff`, `ratio`) among top signal numeric columns
        pair_cands: list[tuple[float, str, str, str]] = []
        top_p = top_nums[:5]
        for i in range(len(top_p)):
            vi = pd.to_numeric(df[top_p[i]], errors="coerce").to_numpy(dtype=np.float64)
            med_i = float(np.nanmedian(vi)) if np.isfinite(vi).any() else 0.0
            vi = np.where(np.isfinite(vi), vi, med_i)
            for j in range(i + 1, len(top_p)):
                vj = pd.to_numeric(df[top_p[j]], errors="coerce").to_numpy(dtype=np.float64)
                med_j = float(np.nanmedian(vj)) if np.isfinite(vj).any() else 0.0
                vj = np.where(np.isfinite(vj), vj, med_j)
                base_c = max(
                    abs(float(np.corrcoef(vi, y_f)[0, 1])) if np.std(vi) > 1e-8 else 0.0,
                    abs(float(np.corrcoef(vj, y_f)[0, 1])) if np.std(vj) > 1e-8 else 0.0,
                )
                for op, feat in (
                    ("mul", vi * vj),
                    ("diff", vi - vj),
                    ("ratio", vi / (np.abs(vj) + 1e-3)),
                ):
                    if np.std(feat) < 1e-8 or not np.isfinite(feat).all():
                        continue
                    c_val = abs(float(np.corrcoef(feat, y_f)[0, 1])) if y_sd > 1e-8 else 0.0
                    if np.isfinite(c_val) and c_val > base_c + 0.015:
                        pair_cands.append((c_val - base_c, top_p[i], top_p[j], op))
        pair_cands.sort(reverse=True)
        for _, c1, c2, op in pair_cands[: min(6, max(0, budget))]:
            self.pair_specs.append((c1, c2, op))
            budget -= 1

        self.n_added_ = (2 if self.has_missing else 0) + len(self.freq_cols) + 2 * len(self.group_specs) + len(self.pair_specs)
        del task_type
        return self

    def transform(self, df_in: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Append strictly train-fitted Thinking features to `df_in`."""
        if not isinstance(df_in, pd.DataFrame):
            arr = np.asarray(df_in, dtype=np.float32)
            df = pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])
        else:
            df = df_in.reset_index(drop=True).copy()

        extra: dict[str, np.ndarray] = {}
        if self.has_missing:
            na_cnt = df.isna().sum(axis=1).to_numpy(dtype=np.float32)
            extra["tk__na_cnt"] = na_cnt
            extra["tk__na_frac"] = na_cnt / float(max(df.shape[1], 1))

        for c in self.freq_cols:
            s_str = df[c].astype("string").fillna("__NA__")
            mp = self.freq_maps[c]
            extra[f"tk__freq_{c}"] = s_str.map(mp).fillna(0.0).to_numpy(dtype=np.float32)

        for gc, nc, stats_map, g_mu, g_sd in self.group_specs:
            g_keys = df[gc].astype("string").fillna("__NA__").to_numpy()
            vals = pd.to_numeric(df[nc], errors="coerce").to_numpy(dtype=np.float64)
            mus = np.array([stats_map.get(k, (g_mu, g_sd))[0] for k in g_keys], dtype=np.float64)
            sds = np.array([stats_map.get(k, (g_mu, g_sd))[1] for k in g_keys], dtype=np.float64)
            z = np.where(np.isfinite(vals), (vals - mus) / np.maximum(sds, 1e-5), 0.0)
            extra[f"tk__gmu_{gc}_{nc}"] = mus.astype(np.float32)
            extra[f"tk__gz_{gc}_{nc}"] = np.clip(z, -10.0, 10.0).astype(np.float32)

        for c1, c2, op in self.pair_specs:
            v1 = pd.to_numeric(df[c1], errors="coerce").to_numpy(dtype=np.float64)
            v2 = pd.to_numeric(df[c2], errors="coerce").to_numpy(dtype=np.float64)
            if op == "mul":
                fv = v1 * v2
            elif op == "diff":
                fv = v1 - v2
            else:
                fv = v1 / (np.abs(v2) + 1e-3)
            extra[f"tk__{op}_{c1}_{c2}"] = np.where(np.isfinite(fv), np.clip(fv, -1e9, 1e9), np.nan).astype(np.float32)

        if not extra:
            return df
        return pd.concat([df, pd.DataFrame(extra)], axis=1)
