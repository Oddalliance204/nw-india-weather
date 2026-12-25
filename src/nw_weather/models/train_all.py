"""Phase 1C: ECMWF-Anchored Skill-Weighted Multi-Family Stack + CQR Calibration.

Upgrades over Phase 1B:
  - Learns optimal non-negative raw NWP anchor weights per horizon bucket strictly on the
    training fold across [ecmwf_ifs, icon, gfs, gem] (putting highest weight on ECMWF IFS,
    our verified #1 raw global model, instead of equal-weight averaging with biased models).
  - Trains LightGBM + XGBoost + HistGB residual models relative to the ECMWF-anchored
    skill-weighted baseline (instead of equal-weight mean) for sharper Days 4-7 skill.
  - Adds skill-weighted precipitation anchor (ECMWF IFS + DWD ICON weighted) into the
    2-stage calibrated hurdle model.
  - Preserves exact Dec 7-23 2026 holdout window (7-day purge gap) for apples-to-apples scoring.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, root_mean_squared_error

from nw_weather.config import ARTIFACTS_DIR, DATA_DIR, ensure_dirs, load_stations_df
from nw_weather.features.build_features import CORE_ARCHIVE_MODELS, build_feature_matrix, get_feature_columns

logger = logging.getLogger(__name__)

ANCHOR_MODELS = ["ecmwf_ifs", "icon", "gfs", "gem"]
PRECIP_ANCHOR_WEIGHTS = [0.45, 0.30, 0.15, 0.10]  # ECMWF IFS + high-res ICON anchored

HORIZON_BUCKETS = {
    "short": (3, 48),
    "medium": (51, 108),
    "extended": (111, 168),
}


def _lgb_params(objective: str, alpha: float | None = None, seed: int = 42) -> dict[str, Any]:
    params: dict[str, Any] = {
        "objective": objective,
        "n_estimators": 520,
        "learning_rate": 0.04,
        "num_leaves": 54,
        "min_child_samples": 60,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.78,
        "reg_alpha": 0.5,
        "reg_lambda": 2.5,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    return params


def _xgb_reg_params(seed: int = 42) -> dict[str, Any]:
    return {
        "n_estimators": 460,
        "learning_rate": 0.04,
        "max_depth": 6,
        "min_child_weight": 30,
        "subsample": 0.8,
        "colsample_bytree": 0.78,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "tree_method": "hist",
        "early_stopping_rounds": 35,
        "random_state": seed,
        "n_jobs": -1,
    }


def _xgb_clf_params(seed: int = 42) -> dict[str, Any]:
    return {
        "n_estimators": 400,
        "learning_rate": 0.04,
        "max_depth": 5,
        "min_child_weight": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.78,
        "reg_alpha": 0.5,
        "reg_lambda": 3.0,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "random_state": seed,
        "n_jobs": -1,
    }


def _fit_convex_weights(preds_list: list[np.ndarray], y_true: np.ndarray, metric: str = "rmse") -> list[float]:
    """Find optimal non-negative simplex weights blending multiple predictors."""
    k = len(preds_list)
    M = np.vstack(preds_list)
    valid = (~np.isnan(y_true)) & (~np.any(np.isnan(M), axis=0))
    if valid.sum() < 20:
        return [round(1.0 / k, 4)] * k
    Mv = M[:, valid]
    yv = y_true[valid]

    def obj(w: np.ndarray) -> float:
        blend = np.dot(w, Mv)
        if metric == "logloss":
            blend = np.clip(blend, 1e-6, 1.0 - 1e-6)
            return float(log_loss(yv, blend))
        return float(np.sqrt(np.mean((blend - yv) ** 2)))

    res = minimize(
        obj,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / np.sum(w) if np.sum(w) > 0 else np.ones(k) / k
    return [round(float(x), 4) for x in w]


def _apply_weighted_anchor(df: pd.DataFrame, var_suffix: str, weights: list[float], fallback_col: str) -> np.ndarray:
    """Compute missing-safe weighted average across ANCHOR_MODELS with fallback."""
    cols = [f"{m}_{var_suffix}" for m in ANCHOR_MODELS]
    mat = np.column_stack([df[c].to_numpy(dtype=np.float64) if c in df.columns else np.full(len(df), np.nan) for c in cols])
    w = np.asarray(weights, dtype=np.float64)
    valid_mask = ~np.isnan(mat)
    w_mat = np.where(valid_mask, w[None, :], 0.0)
    w_sum = w_mat.sum(axis=1)
    num = np.nansum(mat * w[None, :], axis=1)
    fallback = df[fallback_col].to_numpy(dtype=np.float64)
    return np.where(w_sum > 1e-6, num / np.where(w_sum > 1e-6, w_sum, 1.0), fallback)


def _augment_bucket_anchor_features(
    df_sub: pd.DataFrame,
    t2m_w: list[float],
    ws_w: list[float],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Attach ECMWF-anchored skill-weighted baseline features cleanly for one horizon bucket."""
    t_anc = _apply_weighted_anchor(df_sub, "t2m", t2m_w, "t2m_ens_mean")
    w_anc = _apply_weighted_anchor(df_sub, "ws10m", ws_w, "ws10m_ens_mean")
    p_anc = _apply_weighted_anchor(df_sub, "precip_3h", PRECIP_ANCHOR_WEIGHTS, "precip_3h_ens_mean")

    extra = pd.DataFrame(
        {
            "t2m_skill_anchor": t_anc,
            "t2m_anchor_minus_ens": t_anc - df_sub["t2m_ens_mean"].to_numpy(dtype=np.float64),
            "t2m_anchor_minus_clim": t_anc - df_sub["t2m_clim_mean"].to_numpy(dtype=np.float64),
            "ws10m_skill_anchor": w_anc,
            "ws10m_anchor_minus_ens": w_anc - df_sub["ws10m_ens_mean"].to_numpy(dtype=np.float64),
            "precip_3h_skill_anchor": p_anc,
            "precip_3h_log1p_anchor": np.log1p(np.clip(p_anc, 0.0, None)),
        },
        index=df_sub.index,
    )
    return pd.concat([df_sub, extra], axis=1), t_anc, w_anc


ANCHOR_EXTRA_COLS = [
    "t2m_skill_anchor",
    "t2m_anchor_minus_ens",
    "t2m_anchor_minus_clim",
    "ws10m_skill_anchor",
    "ws10m_anchor_minus_ens",
    "precip_3h_skill_anchor",
    "precip_3h_log1p_anchor",
]


def _conformal_margin(y_true: np.ndarray, p10: np.ndarray, p90: np.ndarray, alpha: float = 0.20) -> float:
    scores = np.maximum(p10 - y_true, y_true - p90)
    scores = scores[~np.isnan(scores)]
    if len(scores) < 20:
        return 0.0
    n = len(scores)
    level = min(1.0, np.ceil((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, level))


def _enforce_non_crossing(p10: np.ndarray, p50: np.ndarray, p90: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stacked = np.sort(np.vstack([p10, p50, p90]), axis=0)
    return stacked[0], stacked[1], stacked[2]


def _csi(y_true: np.ndarray, y_pred: np.ndarray, thresh: float) -> float:
    t = y_true >= thresh
    p = y_pred >= thresh
    hits = np.sum(t & p)
    denom = np.sum(t | p)
    return float(hits / denom) if denom > 0 else np.nan


def _split_temporal_fixed_test(df: pd.DataFrame, purge_days: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_start = pd.Timestamp("2026-12-07", tz="UTC")
    val_end = test_start - pd.Timedelta(days=purge_days)
    val_start = val_end - pd.Timedelta(days=18)
    train_end = val_start - pd.Timedelta(days=purge_days)

    train_df = df[df["init_time_utc"] <= train_end].copy()
    val_df = df[(df["init_time_utc"] >= val_start) & (df["init_time_utc"] <= val_end)].copy()
    test_df = df[df["init_time_utc"] >= test_start].copy()

    if len(train_df) < 5000 or len(val_df) < 1000 or len(test_df) < 1000:
        inits = np.sort(df["init_time_utc"].unique())
        n = len(inits)
        t_tr_end = pd.Timestamp(inits[int(n * 0.65)])
        t_va_start = t_tr_end + pd.Timedelta(days=purge_days)
        t_va_end = pd.Timestamp(inits[int(n * 0.80)])
        t_te_start = t_va_end + pd.Timedelta(days=purge_days)
        train_df = df[df["init_time_utc"] <= t_tr_end].copy()
        val_df = df[(df["init_time_utc"] >= t_va_start) & (df["init_time_utc"] <= t_va_end)].copy()
        test_df = df[df["init_time_utc"] >= t_te_start].copy()

    logger.info(
        "Temporal splits (purge=%dd): train=%d (%s..%s) | val=%d (%s..%s) | test=%d (%s..%s)",
        purge_days,
        len(train_df),
        train_df["init_time_utc"].min().date(),
        train_df["init_time_utc"].max().date(),
        len(val_df),
        val_df["init_time_utc"].min().date(),
        val_df["init_time_utc"].max().date(),
        len(test_df),
        test_df["init_time_utc"].min().date(),
        test_df["init_time_utc"].max().date(),
    )
    return train_df, val_df, test_df


def _predict_bucket(bundle: dict[str, Any], df_sub: pd.DataFrame, base_feature_cols: list[str]) -> pd.DataFrame:
    df_aug, t_base, w_base = _augment_bucket_anchor_features(
        df_sub,
        bundle["t2m_anchor_weights"],
        bundle["ws10m_anchor_weights"],
    )
    fcols = base_feature_cols + ANCHOR_EXTRA_COLS
    X = df_aug[fcols]
    out = pd.DataFrame(index=df_sub.index)
    out["t2m_skill_anchor"] = t_base
    out["ws10m_skill_anchor"] = w_base

    # 1. Stacked Temperature Mean + Conformalized Quantiles (relative to ECMWF-anchored baseline)
    wt = bundle["t2m_stack_weights"]
    t_res_mean = (
        wt[0] * bundle["t2m_lgb"].predict(X)
        + wt[1] * bundle["t2m_xgb"].predict(X)
        + wt[2] * bundle["t2m_hgb"].predict(X)
    )
    t_mean = t_base + t_res_mean

    cqr_t = bundle.get("t2m_cqr_margin", 0.0)
    t_p10 = t_base + bundle["t2m_p10"].predict(X) - cqr_t
    t_p50 = t_base + bundle["t2m_p50"].predict(X)
    t_p90 = t_base + bundle["t2m_p90"].predict(X) + cqr_t
    t_p10, t_p50, t_p90 = _enforce_non_crossing(t_p10, t_p50, t_p90)
    out["pred_t2m_mean"] = t_mean
    out["pred_t2m_p10"] = t_p10
    out["pred_t2m_p50"] = t_p50
    out["pred_t2m_p90"] = t_p90

    # 2. Stacked Calibrated 2-Stage Hurdle Precipitation
    wp = bundle["pop_stack_weights"]
    raw_p = wp[0] * bundle["pop_lgb"].predict_proba(X)[:, 1] + wp[1] * bundle["pop_xgb"].predict_proba(X)[:, 1]
    pop_0p1 = np.clip(bundle["pop_0p1_cal"].predict(raw_p), 0.0, 1.0)
    out["pred_pop_3h"] = pop_0p1

    if bundle.get("pop_2p5_clf") is not None:
        raw_h = bundle["pop_2p5_clf"].predict_proba(X)[:, 1]
        pop_2p5 = np.clip(bundle["pop_2p5_cal"].predict(raw_h), 0.0, pop_0p1)
    else:
        pop_2p5 = np.zeros(len(X))
    out["pred_pop_heavy_3h"] = pop_2p5

    cond_z_mean = np.clip(
        0.55 * bundle["precip_cond_lgb"].predict(X) + 0.45 * bundle["precip_cond_xgb"].predict(X),
        0.0,
        6.0,
    )
    cond_z_p90 = np.clip(bundle["precip_cond_p90"].predict(X), cond_z_mean, 6.5)
    cond_amt = np.expm1(cond_z_mean)
    cond_p90 = np.expm1(cond_z_p90)
    out["pred_precip_3h"] = np.clip(pop_0p1 * cond_amt, 0.0, None)
    out["pred_precip_3h_p90"] = np.clip(np.where(pop_0p1 >= 0.15, cond_p90, pop_0p1 * cond_p90), 0.0, None)

    # 3. Stacked Wind Speed + Conformalized Quantiles (relative to ECMWF-anchored wind baseline)
    ww = bundle["ws10m_stack_weights"]
    w_res_mean = (
        ww[0] * bundle["ws10m_lgb"].predict(X)
        + ww[1] * bundle["ws10m_xgb"].predict(X)
        + ww[2] * bundle["ws10m_hgb"].predict(X)
    )
    w_mean = np.clip(w_base + w_res_mean, 0.0, None)

    cqr_w = bundle.get("ws10m_cqr_margin", 0.0)
    w_p10 = np.clip(w_base + bundle["ws10m_p10"].predict(X) - cqr_w, 0.0, None)
    w_p50 = np.clip(w_base + bundle["ws10m_p50"].predict(X), 0.0, None)
    w_p90 = np.clip(w_base + bundle["ws10m_p90"].predict(X) + cqr_w, 0.0, None)
    w_p10, w_p50, w_p90 = _enforce_non_crossing(w_p10, w_p50, w_p90)
    out["pred_ws10m_mean"] = w_mean
    out["pred_ws10m_p10"] = w_p10
    out["pred_ws10m_p50"] = w_p50
    out["pred_ws10m_p90"] = w_p90

    return out


def predict_with_bundle(artifacts: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = artifacts["feature_cols"]
    work = df.copy()
    for c in feature_cols:
        if c not in work.columns:
            work[c] = np.nan

    preds_parts = []
    for b_name, (lo, hi) in HORIZON_BUCKETS.items():
        mask = (work["lead_hours"] >= lo) & (work["lead_hours"] <= hi)
        if not mask.any():
            continue
        preds_parts.append(_predict_bucket(artifacts["buckets"][b_name], work.loc[mask], feature_cols))
    return pd.concat(preds_parts).sort_index()


def _compute_metrics(df_eval: pd.DataFrame) -> dict[str, Any]:
    res: dict[str, Any] = {"n_samples": int(len(df_eval))}

    t_true = df_eval["t2m_obs"].to_numpy(dtype=np.float64)
    t_candidates = {
        "ml_ensemble": df_eval["pred_t2m_mean"].to_numpy(dtype=np.float64),
        "skill_anchor": df_eval["t2m_skill_anchor"].to_numpy(dtype=np.float64),
        "raw_ens_mean": df_eval["t2m_ens_mean"].to_numpy(dtype=np.float64),
        "climatology": df_eval["t2m_clim_mean"].to_numpy(dtype=np.float64),
    }
    for m in CORE_ARCHIVE_MODELS:
        col = f"{m}_t2m"
        if col in df_eval.columns:
            t_candidates[m] = df_eval[col].to_numpy(dtype=np.float64)

    res["t2m"] = {}
    for name, pred in t_candidates.items():
        valid = (~np.isnan(t_true)) & (~np.isnan(pred))
        if valid.sum() < 10:
            continue
        res["t2m"][name] = {
            "rmse": round(float(root_mean_squared_error(t_true[valid], pred[valid])), 3),
            "mae": round(float(mean_absolute_error(t_true[valid], pred[valid])), 3),
            "bias": round(float(np.mean(pred[valid] - t_true[valid])), 3),
        }

    cov_valid = (~np.isnan(t_true)) & df_eval["pred_t2m_p10"].notna() & df_eval["pred_t2m_p90"].notna()
    if cov_valid.sum() > 0:
        in_pi = (t_true[cov_valid] >= df_eval.loc[cov_valid, "pred_t2m_p10"]) & (
            t_true[cov_valid] <= df_eval.loc[cov_valid, "pred_t2m_p90"]
        )
        res["t2m"]["ml_pi80_coverage"] = round(float(np.mean(in_pi)), 3)

    if "ml_ensemble" in res["t2m"] and "raw_ens_mean" in res["t2m"]:
        em_rmse = res["t2m"]["raw_ens_mean"]["rmse"]
        ml_rmse = res["t2m"]["ml_ensemble"]["rmse"]
        res["t2m"]["skill_vs_ens_mean_pct"] = round(100.0 * (1.0 - ml_rmse / em_rmse), 2) if em_rmse > 0 else 0.0

    p_true = df_eval["precip_3h_obs"].to_numpy(dtype=np.float64)
    y_wet = (p_true >= 0.1).astype(int)
    p_valid = (~np.isnan(p_true)) & df_eval["pred_pop_3h"].notna()
    res["precip_3h"] = {}
    if p_valid.sum() > 10:
        bs_ml = float(brier_score_loss(y_wet[p_valid], df_eval.loc[p_valid, "pred_pop_3h"]))
        bs_em = float(brier_score_loss(y_wet[p_valid], df_eval.loc[p_valid, "frac_models_rain_0p1"]))
        bs_clim = float(brier_score_loss(y_wet[p_valid], df_eval.loc[p_valid, "pop_3h_clim_0p1"].fillna(0.05)))
        res["precip_3h"]["ml_ensemble"] = {
            "brier": round(bs_ml, 4),
            "bss_vs_clim": round(1.0 - bs_ml / bs_clim, 3) if bs_clim > 0 else 0.0,
            "bss_vs_raw_ens": round(1.0 - bs_ml / bs_em, 3) if bs_em > 0 else 0.0,
            "rmse_mm": round(float(root_mean_squared_error(p_true[p_valid], df_eval.loc[p_valid, "pred_precip_3h"])), 3),
            "mae_mm": round(float(mean_absolute_error(p_true[p_valid], df_eval.loc[p_valid, "pred_precip_3h"])), 3),
            "csi_0p1": round(_csi(p_true[p_valid], df_eval.loc[p_valid, "pred_precip_3h"].to_numpy(), 0.1), 3),
        }
        res["precip_3h"]["raw_ens_mean"] = {
            "brier": round(bs_em, 4),
            "rmse_mm": round(float(root_mean_squared_error(p_true[p_valid], df_eval.loc[p_valid, "precip_3h_ens_mean"])), 3),
            "mae_mm": round(float(mean_absolute_error(p_true[p_valid], df_eval.loc[p_valid, "precip_3h_ens_mean"])), 3),
            "csi_0p1": round(_csi(p_true[p_valid], df_eval.loc[p_valid, "precip_3h_ens_mean"].to_numpy(), 0.1), 3),
        }
        res["precip_3h"]["climatology"] = {"brier": round(bs_clim, 4)}

    w_true = df_eval["ws10m_obs"].to_numpy(dtype=np.float64)
    w_candidates = {
        "ml_ensemble": df_eval["pred_ws10m_mean"].to_numpy(dtype=np.float64),
        "skill_anchor": df_eval["ws10m_skill_anchor"].to_numpy(dtype=np.float64),
        "raw_ens_mean": df_eval["ws10m_ens_mean"].to_numpy(dtype=np.float64),
        "climatology": df_eval["ws10m_clim_mean"].to_numpy(dtype=np.float64),
    }
    for m in CORE_ARCHIVE_MODELS:
        col = f"{m}_ws10m"
        if col in df_eval.columns:
            w_candidates[m] = df_eval[col].to_numpy(dtype=np.float64)

    res["ws10m"] = {}
    for name, pred in w_candidates.items():
        valid = (~np.isnan(w_true)) & (~np.isnan(pred))
        if valid.sum() < 10:
            continue
        res["ws10m"][name] = {
            "rmse": round(float(root_mean_squared_error(w_true[valid], pred[valid])), 3),
            "mae": round(float(mean_absolute_error(w_true[valid], pred[valid])), 3),
            "bias": round(float(np.mean(pred[valid] - w_true[valid])), 3),
        }
    w_cov = (~np.isnan(w_true)) & df_eval["pred_ws10m_p10"].notna() & df_eval["pred_ws10m_p90"].notna()
    if w_cov.sum() > 0:
        in_w = (w_true[w_cov] >= df_eval.loc[w_cov, "pred_ws10m_p10"]) & (w_true[w_cov] <= df_eval.loc[w_cov, "pred_ws10m_p90"])
        res["ws10m"]["ml_pi80_coverage"] = round(float(np.mean(in_w)), 3)

    if "ml_ensemble" in res["ws10m"] and "raw_ens_mean" in res["ws10m"]:
        em_rmse = res["ws10m"]["raw_ens_mean"]["rmse"]
        ml_rmse = res["ws10m"]["ml_ensemble"]["rmse"]
        res["ws10m"]["skill_vs_ens_mean_pct"] = round(100.0 * (1.0 - ml_rmse / em_rmse), 2) if em_rmse > 0 else 0.0

    return res


def train_and_evaluate() -> dict[str, Any]:
    """Train Phase 1C ECMWF-anchored skill-weighted multi-family stack + CQR."""
    ensure_dirs()
    train_matrix_path = DATA_DIR / "features" / "train_matrix.parquet"
    if train_matrix_path.exists():
        logger.info("Loading cached Phase 1B/1C feature matrix from %s", train_matrix_path)
        feat_df = pd.read_parquet(train_matrix_path)
    else:
        stations_df = load_stations_df()
        clim_df = pd.read_parquet(DATA_DIR / "climatology" / "climatology_3h.parquet")
        obs_df = pd.read_parquet(DATA_DIR / "observations" / "obs_3h.parquet")
        fc_parts = [pd.read_parquet(p) for p in sorted((DATA_DIR / "raw_forecasts").glob("archive_*.parquet"))]
        fc_long = pd.concat(fc_parts, ignore_index=True)
        feat_df = build_feature_matrix(fc_long, clim_df, obs_df=obs_df, stations_df=stations_df, include_targets=True)
        feat_df = feat_df.dropna(subset=["t2m_obs", "ws10m_obs", "precip_3h_obs", "t2m_ens_mean"]).reset_index(drop=True)
        feat_df.to_parquet(train_matrix_path, index=False)

    base_feature_cols = get_feature_columns(feat_df)
    full_feature_cols = base_feature_cols + ANCHOR_EXTRA_COLS
    logger.info("Phase 1C ready: %d rows x %d features", len(feat_df), len(full_feature_cols))

    train_df, val_df, test_df = _split_temporal_fixed_test(feat_df, purge_days=7)

    buckets_out: dict[str, Any] = {}
    stack_summary: dict[str, Any] = {}

    for b_name, (lo, hi) in HORIZON_BUCKETS.items():
        tr_raw = train_df[(train_df["lead_hours"] >= lo) & (train_df["lead_hours"] <= hi)]
        va_raw = val_df[(val_df["lead_hours"] >= lo) & (val_df["lead_hours"] <= hi)]

        # Step A: Learn optimal non-negative ECMWF-anchored raw NWP weights strictly on TRAIN fold
        t2m_anchor_w = _fit_convex_weights(
            [tr_raw[f"{m}_t2m"].to_numpy(dtype=np.float64) for m in ANCHOR_MODELS],
            tr_raw["t2m_obs"].to_numpy(dtype=np.float64),
            metric="rmse",
        )
        ws_anchor_w = _fit_convex_weights(
            [tr_raw[f"{m}_ws10m"].to_numpy(dtype=np.float64) for m in ANCHOR_MODELS],
            tr_raw["ws10m_obs"].to_numpy(dtype=np.float64),
            metric="rmse",
        )
        logger.info(
            "Bucket '%s' learned NWP anchor weights [IFS, ICON, GFS, GEM]: t2m=%s | ws10m=%s",
            b_name,
            t2m_anchor_w,
            ws_anchor_w,
        )

        tr, t_anc_tr, w_anc_tr = _augment_bucket_anchor_features(tr_raw, t2m_anchor_w, ws_anchor_w)
        va, t_anc_va, w_anc_va = _augment_bucket_anchor_features(va_raw, t2m_anchor_w, ws_anchor_w)

        X_tr, X_va = tr[full_feature_cols], va[full_feature_cols]

        # === 1. 2m Temperature Residuals relative to ECMWF-Anchored Skill Baseline ===
        y_t_tr = tr["t2m_obs"].to_numpy(dtype=np.float64) - t_anc_tr
        y_t_va = va["t2m_obs"].to_numpy(dtype=np.float64) - t_anc_va
        w_t_tr = np.where(tr["t2m_z_anom"].abs().fillna(0) > 1.5, 1.4, 1.0)

        t_lgb = lgb.LGBMRegressor(**_lgb_params("regression", seed=42))
        t_lgb.fit(X_tr, y_t_tr, sample_weight=w_t_tr, eval_set=[(X_va, y_t_va)], callbacks=[lgb.early_stopping(35, verbose=False)])

        t_xgb = xgb.XGBRegressor(**_xgb_reg_params(seed=142))
        t_xgb.fit(X_tr, y_t_tr, sample_weight=w_t_tr, eval_set=[(X_va, y_t_va)], verbose=False)

        t_hgb = HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.045, max_leaf_nodes=48, min_samples_leaf=50,
            l2_regularization=2.5, early_stopping=True, random_state=242,
        )
        t_hgb.fit(X_tr, y_t_tr, sample_weight=w_t_tr)

        t_weights = _fit_convex_weights(
            [t_lgb.predict(X_va), t_xgb.predict(X_va), t_hgb.predict(X_va)],
            y_t_va,
            metric="rmse",
        )

        t_p10 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.10, seed=43))
        t_p10.fit(X_tr, y_t_tr, eval_set=[(X_va, y_t_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        t_p50 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.50, seed=44))
        t_p50.fit(X_tr, y_t_tr, eval_set=[(X_va, y_t_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        t_p90 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.90, seed=45))
        t_p90.fit(X_tr, y_t_tr, eval_set=[(X_va, y_t_va)], callbacks=[lgb.early_stopping(35, verbose=False)])

        cqr_alpha = 0.18 if b_name == "extended" else 0.20
        t_cqr = _conformal_margin(y_t_va, t_p10.predict(X_va), t_p90.predict(X_va), alpha=cqr_alpha)

        # === 2. Precipitation: LightGBM + XGBoost 2-Stage Calibrated Hurdle ===
        y_wet_tr = (tr["precip_3h_obs"] >= 0.1).astype(int).to_numpy()
        y_wet_va = (va["precip_3h_obs"] >= 0.1).astype(int).to_numpy()

        pop_lgb = lgb.LGBMClassifier(**_lgb_params("binary", seed=52))
        pop_xgb = xgb.XGBClassifier(**_xgb_clf_params(seed=152))

        if y_wet_va.sum() >= 15:
            pop_lgb.fit(X_tr, y_wet_tr, eval_set=[(X_va, y_wet_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
            pop_xgb.set_params(early_stopping_rounds=35)
            pop_xgb.fit(X_tr, y_wet_tr, eval_set=[(X_va, y_wet_va)], verbose=False)
            p_va_lgb = pop_lgb.predict_proba(X_va)[:, 1]
            p_va_xgb = pop_xgb.predict_proba(X_va)[:, 1]
            pop_weights = _fit_convex_weights([p_va_lgb, p_va_xgb], y_wet_va, metric="logloss")
            iso_cal = IsotonicRegression(out_of_bounds="clip")
            iso_cal.fit(pop_weights[0] * p_va_lgb + pop_weights[1] * p_va_xgb, y_wet_va)
        else:
            cal_cut = int(len(tr) * 0.85)
            pop_lgb.set_params(n_estimators=240)
            pop_xgb.set_params(n_estimators=220)
            pop_lgb.fit(X_tr.iloc[:cal_cut], y_wet_tr[:cal_cut])
            pop_xgb.fit(X_tr.iloc[:cal_cut], y_wet_tr[:cal_cut])
            p_cal_lgb = pop_lgb.predict_proba(X_tr.iloc[cal_cut:])[:, 1]
            p_cal_xgb = pop_xgb.predict_proba(X_tr.iloc[cal_cut:])[:, 1]
            pop_weights = (
                _fit_convex_weights([p_cal_lgb, p_cal_xgb], y_wet_tr[cal_cut:], metric="logloss")
                if y_wet_tr[cal_cut:].sum() >= 10
                else [0.55, 0.45]
            )
            iso_cal = IsotonicRegression(out_of_bounds="clip")
            iso_cal.fit(pop_weights[0] * p_cal_lgb + pop_weights[1] * p_cal_xgb, y_wet_tr[cal_cut:])

        y_hvy_tr = (tr["precip_3h_obs"] >= 2.5).astype(int).to_numpy()
        y_hvy_va = (va["precip_3h_obs"] >= 2.5).astype(int).to_numpy()
        pop_hvy_clf, iso_hvy_cal = None, None
        if y_hvy_tr.sum() >= 30:
            pop_hvy_clf = lgb.LGBMClassifier(**_lgb_params("binary", seed=53))
            if y_hvy_va.sum() >= 10:
                pop_hvy_clf.fit(X_tr, y_hvy_tr, eval_set=[(X_va, y_hvy_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
                iso_hvy_cal = IsotonicRegression(out_of_bounds="clip")
                iso_hvy_cal.fit(pop_hvy_clf.predict_proba(X_va)[:, 1], y_hvy_va)
            else:
                cal_cut = int(len(tr) * 0.85)
                pop_hvy_clf.set_params(n_estimators=200)
                pop_hvy_clf.fit(X_tr.iloc[:cal_cut], y_hvy_tr[:cal_cut])
                iso_hvy_cal = IsotonicRegression(out_of_bounds="clip")
                iso_hvy_cal.fit(pop_hvy_clf.predict_proba(X_tr.iloc[cal_cut:])[:, 1], y_hvy_tr[cal_cut:])

        wet_tr_mask = tr["precip_3h_obs"] >= 0.1
        wet_va_mask = va["precip_3h_obs"] >= 0.1
        y_pz_tr = np.log1p(tr.loc[wet_tr_mask, "precip_3h_obs"].to_numpy(dtype=np.float64))

        p_cond_lgb = lgb.LGBMRegressor(**_lgb_params("regression", seed=54))
        p_cond_xgb = xgb.XGBRegressor(**{k: v for k, v in _xgb_reg_params(seed=154).items() if k != "early_stopping_rounds"})
        p_cond_p90 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.90, seed=55))
        if wet_va_mask.sum() >= 15:
            y_pz_va = np.log1p(va.loc[wet_va_mask, "precip_3h_obs"].to_numpy(dtype=np.float64))
            p_cond_lgb.fit(X_tr.loc[wet_tr_mask], y_pz_tr, eval_set=[(X_va.loc[wet_va_mask], y_pz_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
            p_cond_xgb.set_params(early_stopping_rounds=35)
            p_cond_xgb.fit(X_tr.loc[wet_tr_mask], y_pz_tr, eval_set=[(X_va.loc[wet_va_mask], y_pz_va)], verbose=False)
            p_cond_p90.fit(X_tr.loc[wet_tr_mask], y_pz_tr, eval_set=[(X_va.loc[wet_va_mask], y_pz_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        else:
            p_cond_lgb.set_params(n_estimators=240)
            p_cond_xgb.set_params(n_estimators=220)
            p_cond_p90.set_params(n_estimators=240)
            p_cond_lgb.fit(X_tr.loc[wet_tr_mask], y_pz_tr)
            p_cond_xgb.fit(X_tr.loc[wet_tr_mask], y_pz_tr)
            p_cond_p90.fit(X_tr.loc[wet_tr_mask], y_pz_tr)

        # === 3. 10m Wind Speed Residuals relative to ECMWF-Anchored Wind Baseline ===
        y_w_tr = tr["ws10m_obs"].to_numpy(dtype=np.float64) - w_anc_tr
        y_w_va = va["ws10m_obs"].to_numpy(dtype=np.float64) - w_anc_va

        w_lgb = lgb.LGBMRegressor(**_lgb_params("regression", seed=62))
        w_lgb.fit(X_tr, y_w_tr, eval_set=[(X_va, y_w_va)], callbacks=[lgb.early_stopping(35, verbose=False)])

        w_xgb = xgb.XGBRegressor(**_xgb_reg_params(seed=162))
        w_xgb.fit(X_tr, y_w_tr, eval_set=[(X_va, y_w_va)], verbose=False)

        w_hgb = HistGradientBoostingRegressor(
            max_iter=350, learning_rate=0.045, max_leaf_nodes=48, min_samples_leaf=50,
            l2_regularization=2.5, early_stopping=True, random_state=262,
        )
        w_hgb.fit(X_tr, y_w_tr)

        w_weights = _fit_convex_weights(
            [w_lgb.predict(X_va), w_xgb.predict(X_va), w_hgb.predict(X_va)],
            y_w_va,
            metric="rmse",
        )

        w_p10 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.10, seed=63))
        w_p10.fit(X_tr, y_w_tr, eval_set=[(X_va, y_w_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        w_p50 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.50, seed=64))
        w_p50.fit(X_tr, y_w_tr, eval_set=[(X_va, y_w_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        w_p90 = lgb.LGBMRegressor(**_lgb_params("quantile", alpha=0.90, seed=65))
        w_p90.fit(X_tr, y_w_tr, eval_set=[(X_va, y_w_va)], callbacks=[lgb.early_stopping(35, verbose=False)])
        w_cqr = _conformal_margin(y_w_va, w_p10.predict(X_va), w_p90.predict(X_va), alpha=0.20)

        buckets_out[b_name] = {
            "t2m_anchor_weights": t2m_anchor_w,
            "ws10m_anchor_weights": ws_anchor_w,
            "t2m_lgb": t_lgb,
            "t2m_xgb": t_xgb,
            "t2m_hgb": t_hgb,
            "t2m_stack_weights": t_weights,
            "t2m_p10": t_p10,
            "t2m_p50": t_p50,
            "t2m_p90": t_p90,
            "t2m_cqr_margin": t_cqr,
            "pop_lgb": pop_lgb,
            "pop_xgb": pop_xgb,
            "pop_stack_weights": pop_weights,
            "pop_0p1_cal": iso_cal,
            "pop_2p5_clf": pop_hvy_clf,
            "pop_2p5_cal": iso_hvy_cal,
            "precip_cond_lgb": p_cond_lgb,
            "precip_cond_xgb": p_cond_xgb,
            "precip_cond_p90": p_cond_p90,
            "ws10m_lgb": w_lgb,
            "ws10m_xgb": w_xgb,
            "ws10m_hgb": w_hgb,
            "ws10m_stack_weights": w_weights,
            "ws10m_p10": w_p10,
            "ws10m_p50": w_p50,
            "ws10m_p90": w_p90,
            "ws10m_cqr_margin": w_cqr,
        }
        stack_summary[b_name] = {
            "t2m_anchor_ifs_icon_gfs_gem": t2m_anchor_w,
            "ws10m_anchor_ifs_icon_gfs_gem": ws_anchor_w,
            "t2m_weights_lgb_xgb_hgb": t_weights,
            "t2m_cqr_margin_c": round(t_cqr, 3),
            "pop_weights_lgb_xgb": pop_weights,
            "ws10m_weights_lgb_xgb_hgb": w_weights,
            "ws10m_cqr_margin_ms": round(w_cqr, 3),
        }
        logger.info("Bucket '%s' Phase 1C stack: %s", b_name, stack_summary[b_name])

    imp = pd.Series(buckets_out["short"]["t2m_lgb"].feature_importances_, index=full_feature_cols).sort_values(ascending=False)

    artifacts = {
        "model_version": "phase_1c_ecmwf_anchored_stack_cqr",
        "feature_cols": base_feature_cols,
        "buckets": buckets_out,
        "stack_summary": stack_summary,
        "train_range": [str(train_df["init_time_utc"].min()), str(train_df["init_time_utc"].max())],
        "val_range": [str(val_df["init_time_utc"].min()), str(val_df["init_time_utc"].max())],
        "test_range": [str(test_df["init_time_utc"].min()), str(test_df["init_time_utc"].max())],
    }
    joblib.dump(artifacts, ARTIFACTS_DIR / "nw_weather_models.joblib", compress=3)

    test_preds = predict_with_bundle(artifacts, test_df)
    test_eval = pd.concat([test_df.reset_index(drop=True), test_preds.reset_index(drop=True)], axis=1)

    scorecard: dict[str, Any] = {
        "model_version": "Phase 1C (ECMWF-Anchored Skill Baseline + LGB/XGB/HistGB Stack + CQR)",
        "split_info": {
            "train_range": artifacts["train_range"],
            "val_range": artifacts["val_range"],
            "test_range": artifacts["test_range"],
            "n_train_rows": int(len(train_df)),
            "n_features": len(full_feature_cols),
            "n_test_rows": int(len(test_eval)),
        },
        "stacking": stack_summary,
        "overall": _compute_metrics(test_eval),
        "by_lead_day": {},
        "by_sub_region": {},
        "top_t2m_features": {k: int(v) for k, v in imp.head(15).items()},
    }

    for day in range(1, 8):
        sub = test_eval[test_eval["lead_day"] == day]
        if len(sub) >= 20:
            scorecard["by_lead_day"][f"day_{day}"] = _compute_metrics(sub)

    for reg in sorted(test_eval["sub_region"].dropna().unique()):
        sub = test_eval[test_eval["sub_region"] == reg]
        if len(sub) >= 20:
            scorecard["by_sub_region"][reg] = _compute_metrics(sub)

    scorecard_path = DATA_DIR / "verification" / "scorecard.json"
    with scorecard_path.open("w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)

    logger.info("Saved Phase 1C ECMWF-anchored models & scorecard to %s", scorecard_path)
    return scorecard


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sc = train_and_evaluate()
    print("\n=== PHASE 1C OVERALL HOLDOUT TEST SCORECARD ===")
    print(json.dumps(sc["overall"], indent=2))
    print("\n=== BY LEAD DAY (t2m RMSE: Phase 1C vs ECMWF Anchor vs Raw Ens Mean) ===")
    for d, m in sc["by_lead_day"].items():
        t = m["t2m"]
        print(
            f"{d}: ML={t['ml_ensemble']['rmse']}°C | Anchor={t['skill_anchor']['rmse']}°C | IFS={t['ecmwf_ifs']['rmse']}°C "
            f"| EnsMean={t['raw_ens_mean']['rmse']}°C | Skill={t.get('skill_vs_ens_mean_pct')}% | CQR-PI80={t.get('ml_pi80_coverage')}"
        )
