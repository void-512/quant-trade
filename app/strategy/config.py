"""Strategy paths, hyperparameters, and feature matrix helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

PROJECT_ROOT = Path.cwd().resolve()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ENSEMBLE_DIR = MODELS_DIR / "ensemble"
ENSEMBLE_CHECKPOINTS_DIR = ENSEMBLE_DIR / "checkpoints"
BASE_DIR = MODELS_DIR / "base"
BASE_CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

STRATEGY_CONFIG_PATH = ENSEMBLE_DIR / "strategy_config.json"
FEATURE_CONFIG_PATH = ENSEMBLE_DIR / "feature_config.json"
BASE_CONFIG_PATH = BASE_DIR / "base_config.json"
FEATURE_SCHEMA_PATH = DATA_DIR / "feature_schema.json"
UNIVERSE_META_PATH = DATA_DIR / "universe_meta.parquet"
TRADABLE_UNIVERSE_PATH = ENSEMBLE_DIR / "tradable_universe.parquet"
WARM_HISTORY_PATH = DATA_DIR / "warm_history.parquet"
LATEST_SCORES_PATH = ENSEMBLE_DIR / "latest_eod_scores.parquet"
SAMPLE_PANEL_PATH = DATA_DIR / "sample_feature_panel.parquet"

HORIZONS = [20, 40, 60, 100]
CASH_ETF = "SGOV"

GICS_TO_ETF = {
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Energy": "XLE",
    "Industrials": "XLI",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Utilities": "XLU",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

SECTOR_ETFS = list(GICS_TO_ETF.values())
BENCHMARK_ETFS = ["SPY", *SECTOR_ETFS, "VNQ", "VOX"]

BASE_FEATURE_NAMES = [
    "cgo_60d", "cgo_126d", "cgo_252d", "cgo_504d", "cgo_term_slope",
    "dist_to_poc_252d", "overhead_dvol_frac_252d", "poc_concentration_252d",
    "dist_avwap_peak_126d", "dist_avwap_peak_252d", "days_since_high_252d",
    "reject_count_20d", "reject_count_60d", "upper_wick_near_high_20d",
    "dd_60d", "dd_126d", "dd_252d", "dd_zscore_60d", "dd_zscore_126d", "dd_zscore_252d",
    "vol_rel_60d", "days_since_cap_spike", "cap_spike_intensity_60d",
    "atr_ratio_10_40", "park_ratio_10_40", "clv_mean_10d", "clv_trend_10_40",
    "obv_div_20d", "hold_above_cap_low",
    "dist_avwap_bot_126d", "dist_avwap_bot_252d",
    "slope_avwap_bot_126d", "slope_avwap_bot_252d", "days_since_low_252d",
    "resid_mom_20d", "resid_mom_60d", "resid_mom_126d", "resid_mom_252_20d",
    "amihud_20d", "gk_vol_20d", "gk_vol_60d", "log_adv_dollar_20d",
    "dilution_252d", "beta_mkt_126d", "beta_sec_126d",
]

ENSEMBLE_MODEL_NAMES = [
    "xgb_ndcg", "xgb_huber", "xgb_q80", "lgbm_xendcg",
    "cuml_enet", "bayes_ridge", "pls", "cuml_rf",
    "ft_transformer", "gru", "svgp_mu",
]

BASE_MODEL_NAMES = [
    "base_ft_score", "base_xgb_score", "base_mlp_score", "base_gru_score",
]


def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_strategy_config() -> dict:
    return _read_json(STRATEGY_CONFIG_PATH)


def load_strategy_limits() -> dict[str, int]:
    """Return active runtime tranche, per-set symbol, and holding-horizon limits."""
    cfg = load_strategy_config()
    return {
        "k_tranches": int(cfg.get("k_tranches", 16)),
        "n_max": int(cfg.get("n_max", 20)),
        "h_star": int(cfg.get("h_star", 40)),
    }


def load_feature_config() -> dict:
    return _read_json(FEATURE_CONFIG_PATH)


def load_base_config() -> dict:
    return _read_json(BASE_CONFIG_PATH)


def load_feature_schema() -> dict:
    return _read_json(FEATURE_SCHEMA_PATH)


def extract_feature_matrix(df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    """Fill missing/NaN/inf standardized features with 0.0 and return contiguous float32 matrix."""
    import numpy as np
    import pandas as pd

    n = len(df)
    mat = np.zeros((n, len(feature_cols)), dtype=np.float32)
    for j, col in enumerate(feature_cols):
        if col not in df.columns:
            continue
        series = df[col]
        if np.issubdtype(series.dtype, np.floating):
            arr = series.to_numpy(dtype=np.float32, copy=False)
        else:
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float32, copy=False)
        bad = ~np.isfinite(arr)
        if bad.any():
            arr = arr.copy()
            arr[bad] = 0.0
        mat[:, j] = arr
    return mat
