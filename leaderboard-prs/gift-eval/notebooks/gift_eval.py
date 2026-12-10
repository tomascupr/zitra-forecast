"""GIFT-Eval replication script for the submitted Zitra results.

Reproduces the harness that wrote the Zitra-Titan-3.5, Zitra-Core-3.5, and
Zitra-Core-v3 leaderboard CSVs:

- multivariate series stay joint (``to_univariate=False``)
- ``past_feat_dynamic_real`` is passed as past covariates when the dataset has it
- rolling windows are partitioned by forecast start before batching, then each
  partition is sorted by length and packed under the same row / token budget

Usage:
    pip install "zitra-forecast @ git+https://github.com/tomascupr/zitra-forecast.git" gift-eval
    GIFT_EVAL=/path/to/gift_eval python gift_eval.py --model tomcupr/Zitra-Titan-3.5 --dataset bizitobs_application --term medium
    GIFT_EVAL=/path/to/gift_eval python gift_eval.py --model tomcupr/Zitra-Core-3.5 --dataset bizitobs_application --term medium
    GIFT_EVAL=/path/to/gift_eval python gift_eval.py --model tomcupr/Zitra-Core-v3 --dataset bizitobs_application --term medium
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence

import numpy as np
from gluonts.ev.metrics import MAE, MAPE, MASE, MSE, MSIS, ND, NRMSE, RMSE, SMAPE, MeanWeightedSumQuantileLoss
from gluonts.model.evaluation import evaluate_model
from gluonts.model.forecast import QuantileForecast
from gluonts.time_feature import get_seasonality
from gift_eval.data import Dataset
from zitra import ZitraForecaster

DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# Same batch budget as the submitted worker: at most 64 series, 1024 rows
# (variates + past-covariate channels), and 2**24 row-steps including the horizon.
MAX_BATCH = 64
MAX_ROWS = 1024
MAX_TOKENS = 2**24
METRICS = [
    MSE(forecast_type="mean"),
    MSE(forecast_type=0.5),
    MAE(),
    MASE(),
    MAPE(),
    SMAPE(),
    MSIS(),
    RMSE(),
    NRMSE(),
    ND(),
    MeanWeightedSumQuantileLoss(quantile_levels=DECILES),
]
FORECAST_KEYS = [str(q) for q in DECILES] + ["mean"]


def series_matrix(values: np.ndarray) -> np.ndarray:
    """``(T,)`` or ``(C, T)`` history as a float32 ``(C, T)`` matrix."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        return arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected a 1D or 2D series, got shape {tuple(arr.shape)}")
    return arr


def left_pad(values: np.ndarray, length: int) -> np.ndarray:
    """Left-pad ``(C, T)`` with NaN so the observed steps stay right-aligned."""
    pad = length - values.shape[-1]
    if pad < 0:
        raise ValueError(f"Cannot left-pad length {values.shape[-1]} into {length}")
    if pad == 0:
        return values
    missing = np.full((values.shape[0], pad), np.nan, dtype=np.float32)
    return np.concatenate([missing, values], axis=-1)


def align_history(values: np.ndarray, length: int) -> np.ndarray:
    """Right-align a covariate onto the target history, then match its length."""
    arr = series_matrix(values)
    if arr.shape[-1] > length:
        return arr[:, -length:]
    return left_pad(arr, length)


def partition_by_forecast_start(item_ids: Sequence[object], forecast_starts: Sequence[object]) -> list[list[int]]:
    """Group rolling windows by forecast start.

    A single window per series (unique ``item_id``) stays one partition, matching
    the submitted worker. Repeated or missing ids are rolling windows, and each
    forecast start is packed into its own batches.
    """
    if len(item_ids) != len(forecast_starts):
        raise ValueError("item_ids and forecast_starts must have the same length")
    has_rolling = len(set(item_ids)) < len(item_ids) or any(item_id is None for item_id in item_ids)
    if not has_rolling:
        return [list(range(len(item_ids)))] if item_ids else []
    groups: dict[str, list[int]] = {}
    for index, forecast_start in enumerate(forecast_starts):
        groups.setdefault(str(forecast_start), []).append(index)
    return list(groups.values())


def iter_length_batches(
    indices: Sequence[int],
    lengths: Sequence[int],
    prediction_length: int,
    n_rows: int,
    max_batch: int,
    max_rows: int,
    max_tokens: int,
) -> Iterator[list[int]]:
    """Pack indices shortest-first while the padded batch stays inside the budget."""
    order = sorted(indices, key=lambda index: lengths[index])
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order):
            count = end + 1 - start
            length = lengths[order[end]] + prediction_length
            if count > max_batch or count * n_rows > max_rows or count * n_rows * length > max_tokens:
                break
            end += 1
        yield order[start:end]
        start = end


class ZitraGluonTSPredictor:
    def __init__(
        self,
        forecaster: ZitraForecaster,
        prediction_length: int,
        use_past_covariates: bool,
        batch_size: int = MAX_BATCH,
        max_rows: int = MAX_ROWS,
        max_tokens: int = MAX_TOKENS,
    ):
        self.forecaster = forecaster
        self.prediction_length = int(prediction_length)
        self.use_past_covariates = bool(use_past_covariates)
        self.batch_size = int(batch_size)
        self.max_rows = int(max_rows)
        self.max_tokens = int(max_tokens)

    def predict(self, dataset):
        entries = list(dataset)
        if not entries:
            return
        max_ctx = int(getattr(self.forecaster, "max_context", 0) or 0)
        targets: list[np.ndarray] = []
        covariates: list[np.ndarray | None] = []
        forecast_starts = []
        univariate: list[bool] = []
        for entry in entries:
            target = series_matrix(entry["target"])
            history = target.shape[-1]
            covariate = None
            if self.use_past_covariates:
                raw = entry.get("past_feat_dynamic_real")
                if raw is None:
                    raise ValueError("Dataset has past_feat_dynamic_real but an entry did not include it")
                covariate = align_history(raw, history)
            if max_ctx:
                target = target[:, -max_ctx:]
                if covariate is not None:
                    covariate = covariate[:, -max_ctx:]
            targets.append(target)
            covariates.append(covariate)
            forecast_starts.append(entry["start"] + history)
            univariate.append(np.asarray(entry["target"]).ndim == 1)

        n_rows = targets[0].shape[0] + (0 if covariates[0] is None else covariates[0].shape[0])
        lengths = [target.shape[-1] for target in targets]
        outputs: list[np.ndarray | None] = [None] * len(entries)
        partitions = partition_by_forecast_start([entry.get("item_id") for entry in entries], forecast_starts)
        for partition in partitions:
            for batch in iter_length_batches(
                partition,
                lengths,
                self.prediction_length,
                n_rows,
                self.batch_size,
                self.max_rows,
                self.max_tokens,
            ):
                self._predict_batch(batch, targets, covariates, outputs)

        for index, entry in enumerate(entries):
            stacked = outputs[index]
            if stacked is None:
                raise RuntimeError(f"No forecast was produced for entry {index}")
            arr = stacked[:, 0, :] if univariate[index] else np.transpose(stacked, (0, 2, 1))
            yield QuantileForecast(
                forecast_arrays=arr,
                forecast_keys=FORECAST_KEYS,
                start_date=forecast_starts[index],
                item_id=entry.get("item_id"),
            )

    def _predict_batch(
        self,
        indices: Sequence[int],
        targets: Sequence[np.ndarray],
        covariates: Sequence[np.ndarray | None],
        outputs: list[np.ndarray | None],
    ) -> None:
        length = max(targets[index].shape[-1] for index in indices)
        context = np.stack([left_pad(targets[index], length) for index in indices])
        past = None
        if covariates[indices[0]] is not None:
            past = np.stack([left_pad(covariates[index], length) for index in indices])
        forecast = self.forecaster.forecast(context, prediction_length=self.prediction_length, past_covariates=past)
        quantiles = np.stack([forecast.quantile(level) for level in DECILES], axis=0)
        median = quantiles[DECILES.index(0.5)]
        stacked = np.concatenate([quantiles, median[None]], axis=0)
        for position, index in enumerate(indices):
            outputs[index] = stacked[:, position]


def main():
    ap = argparse.ArgumentParser(description="Replicate a submitted Zitra GIFT-Eval config.")
    ap.add_argument("--model", default="tomcupr/Zitra-Titan-3.5")
    ap.add_argument("--batch-size", type=int, default=MAX_BATCH, help="Max series per batch (submitted worker uses 64).")
    ap.add_argument("--dataset", default="m4_hourly")
    ap.add_argument("--term", default="short")
    args = ap.parse_args()

    forecaster = ZitraForecaster.from_pretrained(args.model)
    ds = Dataset(name=args.dataset, term=args.term, to_univariate=False)
    use_past = bool(ds.past_feat_dynamic_real_dim)
    pred = ZitraGluonTSPredictor(
        forecaster,
        ds.prediction_length,
        use_past_covariates=use_past,
        batch_size=args.batch_size,
    )
    res = evaluate_model(
        pred,
        test_data=ds.test_data,
        metrics=METRICS,
        axis=None,
        mask_invalid_label=True,
        allow_nan_forecast=False,
        seasonality=get_seasonality(ds.freq),
    )
    past_dim = int(ds.past_feat_dynamic_real_dim)
    print(
        f"{args.dataset}/{args.term}: MASE={res['MASE[0.5]'].iloc[0]:.4f} "
        f"CRPS={res['mean_weighted_sum_quantile_loss'].iloc[0]:.4f} "
        f"past_covariates={past_dim}"
    )


if __name__ == "__main__":
    main()
