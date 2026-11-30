"""Zitra 3.5: 100% Apache-2.0 Probabilistic Time-Series Foundation Models (Zitra-Titan-3.5 & Zitra-Core-3.5)."""

from .calendar import extract_calendar_features
from .forecaster import ZitraForecast, ZitraForecaster
from .holidays import HOLIDAY_COVARIATE_NAMES, build_holiday_covariates

__version__ = "0.3.5"
__all__ = [
    "ZitraForecaster",
    "ZitraForecast",
    "HOLIDAY_COVARIATE_NAMES",
    "build_holiday_covariates",
    "extract_calendar_features",
    "__version__",
]
