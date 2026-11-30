# zitra-forecast (v0.3.5)

**Apache-2.0 zero-shot probabilistic time-series forecasting in Python. Zero commercial restrictions.**

`zitra-forecast` provides one unified API for the Zitra 3.5 time-series foundation models (and backwards-compatible Zitra 3 checkpoints):

- **[Zitra-Titan-3.5](https://huggingface.co/tomcupr/Zitra-Titan-3.5)** (3.52B, 7.03 GB, Apache-2.0): **#1 Zero-Shot Forecaster on fev-bench (85.9%)** and **#1 Apache-2.0 on TIME**, with 32K context, future drivers, and built-in public holidays for 240+ countries on one 16 GB GPU.
- **[Zitra-Core-3.5](https://huggingface.co/tomcupr/Zitra-Core-3.5)** (256M, 511 MB, Apache-2.0): Compact single-backbone distilled forecaster delivering **27 ms** single-series latency and **2,255 series/s** batched throughput in 1.20 GB peak VRAM.
- **[Live Browser Demo](https://huggingface.co/spaces/tomcupr/zitra-demo)**: Try both models interactively on your own CSVs. Also see **[Zitra-Tab-3.5](https://huggingface.co/tomcupr/Zitra-Tab-3.5)** for tabular prediction (#1 open-weight on TabArena Lite, #1 average rank on ScoringBench).

## Installation

```bash
pip install "zitra-forecast @ git+https://github.com/tomascupr/zitra-forecast.git@v0.3.5"
```

Optional fast panel boosting extras:

```bash
pip install "zitra-forecast[fast] @ git+https://github.com/tomascupr/zitra-forecast.git@v0.3.5"
```

## Quickstart

```python
import numpy as np
from zitra import ZitraForecaster

model = ZitraForecaster.from_pretrained("tomcupr/Zitra-Titan-3.5")
ctx = 100.0 + np.cumsum(np.random.default_rng(42).normal(0, 1.5, size=512))

fc = model.forecast(ctx, prediction_length=24)
median, q10, q90 = fc.median, fc.quantile(0.1), fc.quantile(0.9)
```

For DataFrame panels with known future covariates, static attributes, cyclic calendar features, and built-in public holidays:

```python
pred_df = model.predict_df(
    df,
    future_df=future_df,
    prediction_length=14,
    id_column="series_id",
    timestamp_column="timestamp",
    target="value",
    known_covariate_columns=["driver"],
    country="US",
    use_calendar=True,
    quantile_levels=[0.1, 0.5, 0.9],
)
```

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
