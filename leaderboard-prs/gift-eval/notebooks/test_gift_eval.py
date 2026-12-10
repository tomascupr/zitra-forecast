"""Data-path tests for the GIFT-Eval replication script. No model weights."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

import numpy as np


def _install_import_stubs() -> None:
    class _Metric:
        def __init__(self, *args, **kwargs):
            del args, kwargs

    class QuantileForecast:
        def __init__(self, forecast_arrays, forecast_keys, start_date, item_id=None):
            self.forecast_arrays = forecast_arrays
            self.forecast_keys = forecast_keys
            self.start_date = start_date
            self.item_id = item_id

    def _module(name: str, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[name] = module
        return module

    _module("gluonts")
    _module("gluonts.ev")
    _module(
        "gluonts.ev.metrics",
        MAE=_Metric,
        MAPE=_Metric,
        MASE=_Metric,
        MSE=_Metric,
        MSIS=_Metric,
        ND=_Metric,
        NRMSE=_Metric,
        RMSE=_Metric,
        SMAPE=_Metric,
        MeanWeightedSumQuantileLoss=_Metric,
    )
    _module("gluonts.model")
    _module("gluonts.model.evaluation", evaluate_model=lambda *args, **kwargs: None)
    _module("gluonts.model.forecast", QuantileForecast=QuantileForecast)
    _module("gluonts.time_feature", get_seasonality=lambda freq: 1)
    _module("gift_eval")
    _module("gift_eval.data", Dataset=object)
    _module("zitra", ZitraForecaster=object)


_install_import_stubs()
_SCRIPT = Path(__file__).resolve().with_name("gift_eval.py")
_spec = importlib.util.spec_from_file_location("zitra_gift_replication", _SCRIPT)
gift_eval = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(gift_eval)


class _Start:
    def __init__(self, value: int):
        self.value = value

    def __add__(self, steps: int) -> "_Start":
        return _Start(self.value + steps)

    def __str__(self) -> str:
        return f"t{self.value}"


class _Forecast:
    def __init__(self, context: np.ndarray, past, prediction_length: int):
        self.context = context
        self.past = past
        self.prediction_length = prediction_length

    def quantile(self, level: float) -> np.ndarray:
        del level
        batch, variates, _time = self.context.shape
        return np.zeros((batch, variates, self.prediction_length), dtype=np.float32)


class _Forecaster:
    def __init__(self, max_context: int):
        self.max_context = max_context
        self.calls: list[_Forecast] = []

    def forecast(self, context, prediction_length, past_covariates=None):
        call = _Forecast(np.array(context, copy=True), None if past_covariates is None else np.array(past_covariates, copy=True), prediction_length)
        self.calls.append(call)
        return call


def _entry(item_id, start: int, target, cov=None):
    entry = {"item_id": item_id, "start": _Start(start), "target": np.asarray(target, dtype=np.float32)}
    if cov is not None:
        entry["past_feat_dynamic_real"] = np.asarray(cov, dtype=np.float32)
    return entry


class GiftEvalBatchingTest(unittest.TestCase):
    def test_past_covariates_are_right_aligned_and_context_truncated(self):
        forecaster = _Forecaster(max_context=3)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=2, use_past_covariates=True, batch_size=8)
        entries = [
            _entry("a", 0, [1, 2, 3, 4, 5], [10, 20, 30, 40, 50]),
            _entry("b", 0, [9], [8]),
        ]
        forecasts = list(predictor.predict(entries))

        self.assertEqual([forecast.item_id for forecast in forecasts], ["a", "b"])
        self.assertEqual(len(forecaster.calls), 1)
        context, past = forecaster.calls[0].context, forecaster.calls[0].past
        # Shortest series is first. Both histories end on the right; the long one keeps its last 3 steps.
        np.testing.assert_allclose(context[:, 0, :], [[np.nan, np.nan, 9], [3, 4, 5]], equal_nan=True)
        np.testing.assert_allclose(past[:, 0, :], [[np.nan, np.nan, 8], [30, 40, 50]], equal_nan=True)
        self.assertEqual(forecasts[0].forecast_keys, [str(q) for q in gift_eval.DECILES] + ["mean"])

    def test_covariates_stay_off_when_the_dataset_has_none(self):
        forecaster = _Forecaster(max_context=32)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=1, use_past_covariates=False)
        list(predictor.predict([_entry("a", 0, [1, 2, 3], [4, 5, 6])]))
        self.assertIsNone(forecaster.calls[0].past)

    def test_missing_covariate_field_is_an_error(self):
        predictor = gift_eval.ZitraGluonTSPredictor(_Forecaster(8), prediction_length=1, use_past_covariates=True)
        with self.assertRaises(ValueError):
            list(predictor.predict([_entry("a", 0, [1, 2, 3])]))

    def test_rolling_windows_are_split_by_forecast_start(self):
        forecaster = _Forecaster(max_context=32)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=1, use_past_covariates=True, batch_size=64)
        entries = [
            _entry("a", 0, [1, 2], [3, 4]),
            _entry("a", 2, [1, 2, 3, 4], [5, 6, 7, 8]),
            _entry("b", 0, [9, 8], [7, 6]),
        ]
        list(predictor.predict(entries))
        batches = [call.context.shape[0] for call in forecaster.calls]
        self.assertEqual(sorted(batches), [1, 2])
        paired = next(call for call in forecaster.calls if call.context.shape[0] == 2)
        # The two length-2 windows share a forecast start and stay paired; their covariates come along.
        self.assertEqual(paired.past.shape, (2, 1, 2))

    def test_single_window_series_stay_one_partition_packed_by_length(self):
        forecaster = _Forecaster(max_context=32)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=1, use_past_covariates=False, batch_size=2)
        entries = [
            _entry("a", 0, [1]),
            _entry("b", 5, [1, 2, 3, 4, 5]),
            _entry("c", 3, [1, 2, 3]),
        ]
        list(predictor.predict(entries))
        lengths = [int(np.isfinite(call.context).sum()) for call in forecaster.calls]
        self.assertEqual(lengths, [1 + 3, 5])

    def test_longer_covariate_keeps_the_recent_steps(self):
        forecaster = _Forecaster(max_context=32)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=1, use_past_covariates=True)
        list(predictor.predict([_entry("a", 0, [1, 2, 3], [10, 20, 30, 40, 50])]))
        np.testing.assert_allclose(forecaster.calls[0].past[0, 0], [30, 40, 50])

    def test_multivariate_forecast_layout(self):
        forecaster = _Forecaster(max_context=8)
        predictor = gift_eval.ZitraGluonTSPredictor(forecaster, prediction_length=5, use_past_covariates=True)
        target = np.arange(8, dtype=np.float32).reshape(2, 4)
        cov = np.arange(12, dtype=np.float32).reshape(3, 4)
        forecasts = list(predictor.predict([_entry("a", 0, target, cov)]))
        self.assertEqual(forecasts[0].forecast_arrays.shape, (10, 5, 2))
        self.assertEqual(forecaster.calls[0].past.shape, (1, 3, 4))

    def test_token_budget_splits_a_batch(self):
        forecaster = _Forecaster(max_context=32)
        predictor = gift_eval.ZitraGluonTSPredictor(
            forecaster,
            prediction_length=1,
            use_past_covariates=False,
            batch_size=64,
            max_rows=1024,
            max_tokens=15,
        )
        list(predictor.predict([_entry("a", 0, np.ones(10)), _entry("b", 0, np.ones(10))]))
        self.assertEqual([call.context.shape[0] for call in forecaster.calls], [1, 1])


if __name__ == "__main__":
    unittest.main()
