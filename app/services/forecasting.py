"""
Single Pre-Trained HGB Forecasting, Anomaly Alerting & Monitoring Service
-------------------------------------------------------------------------
Covers:
  - UC-03: Embedded pre-trained HistGradientBoosting (.joblib) — NO retraining,
           supports 1-week (7 days) and 4-week (28 days) recursive forecasting.
           Automatically uses sealed RECOVERED HGB release when present under
           `artifacts/completed_project/latest.json` for bit-for-bit parity.
  - UC-04: Demand surge/drop anomaly detection comparing next-week forecast vs
           recent 4-week rolling average (+/- 25% threshold).
  - UC-07: Performance monitoring (MAE, RMSE, WAPE%, R²) over time & by category,
           degradation warning, and UC-07.1 hot-swap of pre-trained .joblib model.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from config import ACTIVE_MODEL_DISPLAY_NAME, ACTIVE_MODEL_FILENAME, APP_DIR

PROJECT_ROOT = APP_DIR.parent
COMPLETED_RELEASES_DIR = PROJECT_ROOT / "artifacts" / "completed_project"
FOUR_MODELS_DIR = PROJECT_ROOT / "artifacts" / "four_models"
FLOW2_PACKAGE_DIR = PROJECT_ROOT / "demo" / "results" / "flow2"
DATA_SERVE_MODEL_DIR = PROJECT_ROOT / "data" / "serve" / "current" / "model"
STAGED_BRONZE_DIR = APP_DIR / "upload_ready" / "_staged_bronze"
RECOVERED_RUN_OUTPUT_DIR = APP_DIR / "upload_ready" / "_recovered_hgb_cache"

RECOVERED_REQUIRED_FILES = (
    "SalesOrders.csv",
    "SalesOrderLines.csv",
    "Products.csv",
    "ProductVariants.csv",
    "Subcategories.csv",
    "InventoryMovements.csv",
    "InventoryBalances.csv",
)

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_4",
    "lag_8",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "month",
    "week_of_year",
    "active_age",
]

ANOMALY_SURGE_PCT = 25.0
ANOMALY_DROP_PCT = -25.0


@dataclass
class LoadedProductionModel:
    display_name: str
    filename: str
    path: Path
    artifact: Any
    feature_columns: List[str]
    recovered_release_dir: Optional[Path] = None


_RECOVERED_PARITY_RAM_CACHE: Dict[str, Tuple[Optional[pd.DataFrame], str, Optional[str]]] = {}


def get_model_cache_key(prod_model: LoadedProductionModel) -> Tuple[Any, ...]:
    """Stable hashable cache key for the currently loaded model file & release."""
    try:
        st_info = prod_model.path.stat()
        file_sig = (st_info.st_size, st_info.st_mtime_ns)
    except OSError:
        file_sig = (0, 0)
    return (
        prod_model.filename,
        str(prod_model.path),
        file_sig,
        str(prod_model.recovered_release_dir) if prod_model.recovered_release_dir else "",
    )


def get_official_benchmark_key() -> Tuple[Any, ...]:
    """Lightweight mtime/size signature for the latest official 4-model or rolling-origin benchmark CSV."""
    candidates: List[Path] = []
    for base in (FOUR_MODELS_DIR, FLOW2_PACKAGE_DIR / "artifacts" / "four_models"):
        if base.is_dir():
            for folder in sorted(base.glob("*"), reverse=True):
                cmp_csv = folder / "RESEARCH_RECOVERED" / "comparison.csv"
                if cmp_csv.is_file():
                    candidates.append(cmp_csv)
                    break
            if candidates:
                break
    if not candidates:
        for base in (COMPLETED_RELEASES_DIR, FLOW2_PACKAGE_DIR / "artifacts" / "completed_project"):
            if base.is_dir():
                for folder in sorted(base.glob("*"), reverse=True):
                    chk_csv = folder / "reports" / "rolling_origin_check.csv"
                    if chk_csv.is_file():
                        candidates.append(chk_csv)
                        break
                if candidates:
                    break
    if not candidates:
        return ()
    target = candidates[0]
    try:
        st_info = target.stat()
        return (str(target), st_info.st_size, st_info.st_mtime_ns)
    except OSError:
        return (str(target), 0, 0)


def clear_recovered_parity_cache(clear_disk: bool = False) -> None:
    """Clear RAM (and optionally on-disk) caches for RECOVERED HGB week-1 parity predictions."""
    _RECOVERED_PARITY_RAM_CACHE.clear()
    if clear_disk and RECOVERED_RUN_OUTPUT_DIR.is_dir():
        for pattern in ("parity_*.parquet", "parity_*.csv", "parity_*.json"):
            for fp in RECOVERED_RUN_OUTPUT_DIR.glob(pattern):
                try:
                    fp.unlink(missing_ok=True)
                except OSError:
                    pass


def find_latest_completed_release() -> Optional[Path]:
    """
    Locate the latest verified sealed RECOVERED HGB release:
      1. Local `artifacts/completed_project/latest.json` or newest verified release folder.
      2. Frozen Flow 2 bundle under `demo/results/flow2/artifacts/completed_project/`.
    """
    if COMPLETED_RELEASES_DIR.exists():
        latest_json = COMPLETED_RELEASES_DIR / "latest.json"
        if latest_json.is_file():
            try:
                meta = json.loads(latest_json.read_text(encoding="utf-8"))
                cand = Path(meta.get("run_dir", ""))
                if not cand.is_absolute():
                    cand = (PROJECT_ROOT / cand).resolve()
                if (cand / "models" / "RECOVERED.joblib").is_file() and (cand / "verification.json").is_file():
                    return cand
            except Exception:
                pass

        for folder in sorted(COMPLETED_RELEASES_DIR.glob("*"), reverse=True):
            if folder.is_dir() and (folder / "models" / "RECOVERED.joblib").is_file() and (folder / "verification.json").is_file():
                return folder

    flow2_completed = FLOW2_PACKAGE_DIR / "artifacts" / "completed_project"
    flow2_model = FLOW2_PACKAGE_DIR / "data" / "serve" / "current" / "model" / "RECOVERED.joblib"
    if flow2_completed.is_dir() and flow2_model.is_file():
        for folder in sorted(flow2_completed.glob("*"), reverse=True):
            if folder.is_dir() and (folder / "verification.json").is_file() and (folder / "serve" / "next_week_forecast.csv").is_file():
                return folder
    return None


def _load_latest_model_selection_meta() -> Dict[str, Any]:
    for base in (COMPLETED_RELEASES_DIR, FLOW2_PACKAGE_DIR / "artifacts" / "completed_project"):
        if not base.is_dir():
            continue
        for folder in sorted(base.glob("*"), reverse=True):
            sel_json = folder / "reports" / "model_selection.json"
            if sel_json.is_file():
                try:
                    meta = json.loads(sel_json.read_text(encoding="utf-8"))
                    meta["release_id"] = folder.name
                    return meta
                except Exception:
                    continue
    return {}


def load_official_report_benchmark() -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """
    Read the official 4-model benchmark table matching the thesis report:
      1. `RESEARCH_RECOVERED/comparison.csv` (Test `common_with_ma4`, n=10,662) from
         local `artifacts/four_models/` or frozen `demo/results/flow2/artifacts/four_models/`.
      2. Fallback to `rolling_origin_check.csv` under `artifacts/completed_project/*/reports/`.
    """
    sel_meta = _load_latest_model_selection_meta()

    for base in (FOUR_MODELS_DIR, FLOW2_PACKAGE_DIR / "artifacts" / "four_models"):
        if not base.is_dir():
            continue
        for folder in sorted(base.glob("*"), reverse=True):
            cmp_csv = folder / "RESEARCH_RECOVERED" / "comparison.csv"
            if not cmp_csv.is_file():
                continue
            try:
                raw = pd.read_csv(cmp_csv)
                sub = raw[(raw["split"] == "test") & (raw["cohort"] == "common_with_ma4")].copy()
                if sub.empty:
                    continue
                bench = pd.DataFrame(
                    {
                        "Mô hình": sub["model"].astype(str),
                        "Số mẫu kiểm thử": pd.to_numeric(sub["n"], errors="coerce").fillna(0).astype(int),
                        "MAE (sp)": pd.to_numeric(sub["mae"], errors="coerce").round(3),
                        "RMSE (sp)": pd.to_numeric(sub["rmse"], errors="coerce").round(3),
                        "WAPE (%)": pd.to_numeric(sub["wape_pct"], errors="coerce").round(2),
                        "Độ lệch (Bias)": pd.to_numeric(sub["bias"], errors="coerce").round(3),
                    }
                ).sort_values("MAE (sp)", ascending=True).reset_index(drop=True)

                meta = dict(sel_meta)
                meta["four_model_run"] = folder.name
                meta["cohort_label"] = "Tập kiểm thử chung (Test · common_with_ma4 · 190 đặc trưng RECOVERED)"
                val_hgb = raw[
                    (raw["split"] == "validation") & (raw["cohort"] == "common_learned") & (raw["model"] == "HGB")
                ]
                if not val_hgb.empty:
                    meta["val_hgb_mae"] = round(float(val_hgb["mae"].iloc[0]), 3)
                    meta["val_hgb_rmse"] = round(float(val_hgb["rmse"].iloc[0]), 3)
                    meta["val_hgb_wape"] = round(float(val_hgb["wape_pct"].iloc[0]), 2)
                    meta["val_hgb_n"] = int(val_hgb["n"].iloc[0])
                return bench, meta
            except Exception:
                continue

    if COMPLETED_RELEASES_DIR.exists():
        for folder in sorted(COMPLETED_RELEASES_DIR.glob("*"), reverse=True):
            chk_csv = folder / "reports" / "rolling_origin_check.csv"
            if chk_csv.is_file():
                try:
                    raw = pd.read_csv(chk_csv)
                    latest_origin = raw["origin"].max()
                    sub = raw[raw["origin"] == latest_origin].copy()
                    bench = pd.DataFrame(
                        {
                            "Mô hình": sub["model"].astype(str),
                            "Số mẫu kiểm thử": pd.to_numeric(sub["n"], errors="coerce").fillna(0).astype(int),
                            "MAE (sp)": pd.to_numeric(sub["mae"], errors="coerce").round(3),
                            "RMSE (sp)": pd.to_numeric(sub["rmse"], errors="coerce").round(3),
                            "WAPE (%)": pd.to_numeric(sub["wape_pct"], errors="coerce").round(2),
                            "Độ lệch (Bias)": pd.to_numeric(sub["bias"], errors="coerce").round(3),
                        }
                    ).sort_values("MAE (sp)", ascending=True).reset_index(drop=True)
                    meta = dict(sel_meta)
                    meta["release_id"] = folder.name
                    meta["cohort_label"] = f"Cửa sổ cuốn gần nhất (mốc {latest_origin})"
                    return bench, meta
                except Exception:
                    continue
    return pd.DataFrame(), None


def build_policy_tradeoff_table(fc_view: pd.DataFrame) -> pd.DataFrame:
    """
    Build the business trade-off table across target inventory cover levels (1..4 weeks)
    so decision-makers immediately see capital cost vs protected revenue & gross profit.
    """
    if fc_view.empty:
        return pd.DataFrame()

    rows = []
    for cover_w in (1.0, 2.0, 3.0, 4.0):
        need_cnt = 0
        tot_po = 0.0
        tot_cost = 0.0
        protected_rev = 0.0
        projected_gp = 0.0
        for r in fc_view.itertuples(index=False):
            pred = float(r.Predicted_Quantity)
            avail = None if pd.isna(r.Available_Stock) else float(r.Available_Stock)
            rop = 0.0 if pd.isna(r.Reorder_Point) else float(r.Reorder_Point)
            safety = 0.0 if pd.isna(r.Safety_Stock) else float(r.Safety_Stock)
            price = float(r.avg_selling_price)
            ucost = float(r.effective_unit_cost)
            margin_unit = max(0.0, price - ucost)

            if avail is None:
                continue
            cover = (avail / pred) if pred > 0.05 else 99.0
            target_stock = max(rop + pred, safety + cover_w * pred)
            need = (avail < pred) or (avail < rop) or (cover < cover_w)
            po_qty = float(math.ceil(max(0.0, target_stock - avail))) if (need and pred > 0) else 0.0
            if po_qty > 0:
                need_cnt += 1
            tot_po += po_qty
            tot_cost += po_qty * ucost
            post_stock = avail + po_qty
            sold_w = min(pred * cover_w, post_stock)
            protected_rev += sold_w * price
            projected_gp += sold_w * margin_unit

        rows.append(
            {
                "Mức dự trữ": f"{cover_w:.0f} tuần",
                "Mặt hàng cần nhập": need_cnt,
                "Tổng SL nhập (sp)": round(tot_po, 0),
                "Chi phí vốn nhập": round(tot_cost, 0),
                "Doanh thu bảo vệ": round(protected_rev, 0),
                "Lợi nhuận gộp kỳ vọng": round(projected_gp, 0),
            }
        )
    return pd.DataFrame(rows)
def _unwrap_estimator(artifact: Any) -> Any:
    if isinstance(artifact, dict):
        for key in ("model", "estimator", "regressor", "pipeline"):
            if key in artifact and hasattr(artifact[key], "predict"):
                return artifact[key]
    return artifact


def _extract_feature_columns(artifact: Any, estimator: Any) -> List[str]:
    feat_cols = list(FEATURE_COLUMNS)
    if isinstance(artifact, dict):
        for k in ("columns", "feature_cols", "feature_columns", "features", "feature_names"):
            if k in artifact and isinstance(artifact[k], (list, tuple)):
                feat_cols = list(artifact[k])
                break
    if hasattr(estimator, "feature_names_in_"):
        feat_cols = list(estimator.feature_names_in_)
    return feat_cols


def load_active_model(models_dir: Path, override_filename: Optional[str] = None) -> LoadedProductionModel:
    """
    Load the single embedded pre-trained HGB model (NO retraining).
    Priority:
      1. Explicit user-updated model filename (UC-07.1) if provided.
      2. Sealed RECOVERED HGB release under `artifacts/completed_project/` if present.
      3. Default embedded `app/models/hist_gradient_boosting_d0.joblib`.
    """
    if not override_filename:
        release_dir = find_latest_completed_release()
        if release_dir is not None:
            rel_model = release_dir / "models" / "RECOVERED.joblib"
            if not rel_model.is_file():
                rel_model = FLOW2_PACKAGE_DIR / "data" / "serve" / "current" / "model" / "RECOVERED.joblib"
            fallback_path = models_dir / ACTIVE_MODEL_FILENAME
            fallback_art = joblib.load(fallback_path) if fallback_path.is_file() else None
            fallback_est = _unwrap_estimator(fallback_art) if fallback_art is not None else None
            return LoadedProductionModel(
                display_name="Bộ dự báo HGB (Bản chuẩn)",
                filename="RECOVERED.joblib",
                path=rel_model,
                artifact=fallback_art,
                feature_columns=_extract_feature_columns(fallback_art, fallback_est) if fallback_art is not None else list(FEATURE_COLUMNS),
                recovered_release_dir=release_dir,
            )

    target_name = override_filename or ACTIVE_MODEL_FILENAME
    model_path = models_dir / target_name
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình `{target_name}` trong `{models_dir}`.")

    if model_path.suffix.lower() == ".joblib":
        artifact = joblib.load(model_path)
    else:
        with open(model_path, "rb") as f:
            artifact = pickle.load(f)

    estimator = _unwrap_estimator(artifact)
    final_est = estimator.steps[-1][1] if hasattr(estimator, "steps") else estimator
    if hasattr(final_est, "n_jobs"):
        try:
            final_est.n_jobs = 1
        except Exception:
            pass

    display = (
        f"Bộ dự báo HGB ({model_path.stem})"
        if override_filename and override_filename != ACTIVE_MODEL_FILENAME
        else ACTIVE_MODEL_DISPLAY_NAME
    )

    return LoadedProductionModel(
        display_name=display,
        filename=model_path.name,
        path=model_path,
        artifact=artifact,
        feature_columns=_extract_feature_columns(artifact, estimator),
        recovered_release_dir=None,
    )


def install_uploaded_hgb_model(filename: str, raw_bytes: bytes, models_dir: Path) -> Tuple[str, str]:
    """
    UC-07.1: Validate and save a pre-trained HGB .joblib/.pkl file into `app/models/`
    so the dashboard runs it directly without retraining.
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in (".joblib", ".pkl"):
        raise ValueError("Chỉ hỗ trợ tệp mô hình định dạng .joblib hoặc .pkl.")

    safe_stem = re.sub(r"[^a-zA-Z0-9_\-]", "_", Path(filename).stem)[:60] or "hgb_custom"
    dest_name = f"{safe_stem}{suffix}"
    dest_path = models_dir / dest_name
    tmp_path = models_dir / f"._validate_{dest_name}"
    tmp_path.write_bytes(raw_bytes)

    try:
        loaded = joblib.load(tmp_path) if suffix == ".joblib" else pickle.loads(raw_bytes)
        est = _unwrap_estimator(loaded)
        if not hasattr(est, "predict"):
            raise ValueError("Tệp mô hình không chứa đối tượng dự báo hợp lệ (.predict).")
        tmp_path.replace(dest_path)
        n_feats = len(_extract_feature_columns(loaded, est))
        return dest_name, f"Đã áp dụng tệp dự báo `{dest_name}` thành công."
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _predict_array(prod_model: LoadedProductionModel, df_features: pd.DataFrame) -> np.ndarray:
    artifact = prod_model.artifact
    estimator = _unwrap_estimator(artifact)

    if hasattr(estimator, "predict"):
        X = pd.DataFrame(index=df_features.index)
        for col in prod_model.feature_columns:
            if col in df_features.columns:
                X[col] = pd.to_numeric(df_features[col], errors="coerce")
            else:
                X[col] = np.nan
        raw = np.asarray(estimator.predict(X), dtype=float)
        if isinstance(artifact, dict) and artifact.get("spec", {}).get("log_target"):
            raw = np.expm1(raw)
        if isinstance(artifact, dict) and artifact.get("target_transform") == "log1p":
            raw = np.expm1(raw)
        return np.maximum(0.0, raw)

    if isinstance(artifact, dict):
        w = int(artifact.get("window", 4))
        col = f"rolling_mean_{w}" if f"rolling_mean_{w}" in df_features.columns else "rolling_mean_4"
        fallback = float(artifact.get("fallback_mean", 0.0))
        return np.maximum(0.0, df_features[col].fillna(fallback).to_numpy(dtype=float))

    raise ValueError(f"Định dạng mô hình `{prod_model.filename}` không hỗ trợ dự báo.")


def _resolve_closed_week(panel: pd.DataFrame, max_date_str: Optional[str] = None, explicit_closed_week: Optional[str] = None) -> str:
    """
    Determine the canonical Monday of the last CLOSED full week (Mon-Sun),
    matching `app/workflow_dashboard.py` (e.g., 2025-12-31 -> 2025-12-22).
    """
    if explicit_closed_week:
        ts = pd.Timestamp(explicit_closed_week)
        monday = ts - pd.Timedelta(days=ts.dayofweek)
        return monday.strftime("%Y-%m-%d")

    if max_date_str:
        max_dt = pd.Timestamp(max_date_str)
        wk_mon = max_dt - pd.Timedelta(days=max_dt.dayofweek)
        # If the last observed day is not Sunday (dayofweek < 6), the final week is still open -> previous Monday
        if max_dt.dayofweek < 6:
            wk_mon = wk_mon - pd.Timedelta(days=7)
        return wk_mon.strftime("%Y-%m-%d")

    hist_max = panel.loc[panel["Row_Type"] == "HISTORICAL", "WeekStart"].max()
    return pd.Timestamp(hist_max).strftime("%Y-%m-%d")


def _resolve_seven_source_paths() -> Optional[Dict[str, Path]]:
    """Locate the 7 raw CSVs from `_staged_bronze/` (uploaded) or `data/raw/` without copying."""
    raw_fallback = PROJECT_ROOT / "data" / "raw"
    found_any_staged = STAGED_BRONZE_DIR.is_dir() and any(STAGED_BRONZE_DIR.glob("*.csv"))
    resolved: Dict[str, Path] = {}
    for fname in RECOVERED_REQUIRED_FILES:
        src_staged = STAGED_BRONZE_DIR / fname
        src_raw = raw_fallback / fname
        if found_any_staged and src_staged.is_file():
            resolved[fname] = src_staged
        elif src_raw.is_file():
            resolved[fname] = src_raw
        else:
            return None
    return resolved


def _compute_recovered_fingerprint(
    release_dir: Path,
    closed_week_str: str,
    source_paths: Optional[Dict[str, Path]],
) -> str:
    """Fast SHA-256 fingerprint over release joblib, closed week, and 7 source CSV metadata."""
    h = hashlib.sha256()
    h.update(str(release_dir.resolve()).encode("utf-8"))
    h.update(closed_week_str.encode("utf-8"))
    joblib_path = release_dir / "models" / "RECOVERED.joblib"
    if joblib_path.is_file():
        st_j = joblib_path.stat()
        h.update(f"joblib:{st_j.st_size}:{st_j.st_mtime_ns}".encode("utf-8"))
    if source_paths is not None:
        for fname in RECOVERED_REQUIRED_FILES:
            p = source_paths[fname]
            st_p = p.stat()
            h.update(f"{fname}:{p.resolve()}:{st_p.st_size}:{st_p.st_mtime_ns}".encode("utf-8"))
    else:
        served_csv = release_dir / "serve" / "next_week_forecast.csv"
        if served_csv.is_file():
            st_s = served_csv.stat()
            h.update(f"served:{st_s.st_size}:{st_s.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:16]


def _prepare_seven_source_dir(source_paths: Optional[Dict[str, Path]] = None) -> Optional[Path]:
    """
    Build a clean 7-file raw directory for `predict_research`, combining uploaded CSVs
    in `_staged_bronze/` with fallback files from `data/raw/` (exact same logic as `workflow_dashboard.py`).
    Skips copying files whose size and mtime already match the destination.
    """
    resolved = source_paths if source_paths is not None else _resolve_seven_source_paths()
    if resolved is None:
        return None
    merged_dir = RECOVERED_RUN_OUTPUT_DIR / "_input_7tables"
    merged_dir.mkdir(parents=True, exist_ok=True)

    for fname, src in resolved.items():
        dest = merged_dir / fname
        needs_copy = True
        if dest.is_file():
            try:
                s_stat = src.stat()
                d_stat = dest.stat()
                if s_stat.st_size == d_stat.st_size and abs(s_stat.st_mtime_ns - d_stat.st_mtime_ns) <= 1_000_000:
                    needs_copy = False
            except OSError:
                needs_copy = True
        if needs_copy:
            shutil.copy2(src, dest)
    return merged_dir


def _load_recovered_disk_cache(cache_key: str) -> Optional[Tuple[pd.DataFrame, str]]:
    meta_path = RECOVERED_RUN_OUTPUT_DIR / f"parity_{cache_key}.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fmt = meta.get("format", "parquet")
        data_path = RECOVERED_RUN_OUTPUT_DIR / f"parity_{cache_key}.{fmt}"
        if not data_path.is_file():
            return None
        if fmt == "parquet":
            df = pd.read_parquet(data_path)
        else:
            df = pd.read_csv(data_path, dtype={"SKU_ID": "string", "Forecast_Week": "string", "Eligibility_Reason": "string"})
        if df.empty or not {"SKU_ID", "Forecast_Week", "Predicted_Quantity"}.issubset(df.columns):
            return None
        df["SKU_ID"] = df["SKU_ID"].astype(str)
        df["Forecast_Week"] = df["Forecast_Week"].astype(str)
        df["Predicted_Quantity"] = pd.to_numeric(df["Predicted_Quantity"], errors="coerce")
        if "Eligibility_Reason" in df.columns:
            df["Eligibility_Reason"] = df["Eligibility_Reason"].astype(str)
        return df, str(meta.get("parity_mode", "exact_live"))
    except Exception:
        return None


def _save_recovered_disk_cache(cache_key: str, out_df: pd.DataFrame, parity_mode: str) -> None:
    try:
        RECOVERED_RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        meta_path = RECOVERED_RUN_OUTPUT_DIR / f"parity_{cache_key}.json"
        pq_path = RECOVERED_RUN_OUTPUT_DIR / f"parity_{cache_key}.parquet"
        fmt = "parquet"
        try:
            out_df.to_parquet(pq_path, index=False)
        except Exception:
            fmt = "csv"
            out_df.to_csv(RECOVERED_RUN_OUTPUT_DIR / f"parity_{cache_key}.csv", index=False)
        meta_path.write_text(json.dumps({"parity_mode": parity_mode, "format": fmt}), encoding="utf-8")

        # Keep at most 6 recent disk cache entries
        metas = sorted(RECOVERED_RUN_OUTPUT_DIR.glob("parity_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_meta in metas[6:]:
            stem = old_meta.stem
            for ext in (".json", ".parquet", ".csv"):
                (RECOVERED_RUN_OUTPUT_DIR / f"{stem}{ext}").unlink(missing_ok=True)
    except Exception:
        pass


def _run_recovered_hgb_parity(
    release_dir: Path, closed_week_str: str
) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
    """
    Run or read the official sealed RECOVERED HGB week-1 forecast for 100% bit-for-bit parity
    with `app/workflow_dashboard.py`. Uses RAM + disk cache keyed by release, closed week,
    and 7-table source file fingerprints so unchanged reruns/restarts return instantaneously.
    Returns: (pred_df, parity_mode, error_note).
    """
    source_paths = _resolve_seven_source_paths()
    fp = _compute_recovered_fingerprint(release_dir, closed_week_str, source_paths)
    cache_key = f"{closed_week_str}_{fp}"

    cached_ram = _RECOVERED_PARITY_RAM_CACHE.get(cache_key)
    if cached_ram is not None:
        c_df, c_mode, c_err = cached_ram
        return (c_df.copy() if c_df is not None else None), c_mode, c_err

    cached_disk = _load_recovered_disk_cache(cache_key)
    if cached_disk is not None:
        d_df, d_mode = cached_disk
        _RECOVERED_PARITY_RAM_CACHE[cache_key] = (d_df.copy(), d_mode, None)
        return d_df.copy(), d_mode, None

    pred_df: Optional[pd.DataFrame] = None
    parity_mode = "sealed_snapshot"
    err_note: Optional[str] = None

    source_dir = _prepare_seven_source_dir(source_paths) if source_paths is not None else None
    if source_dir is not None:
        try:
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))
            from src.workflow.research_serving import predict_research

            RECOVERED_RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out_dir = RECOVERED_RUN_OUTPUT_DIR / f"req_{closed_week_str}"
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            pred_df = predict_research(release_dir, source_dir, closed_week_str, out_dir)
            parity_mode = "exact_live"
        except Exception as exc:
            err_note = str(exc)
            pred_df = None

    if pred_df is None:
        served_csv = release_dir / "serve" / "next_week_forecast.csv"
        if served_csv.is_file():
            pred_df = pd.read_csv(served_csv, dtype={"SKU_ID": "string"})
            parity_mode = "sealed_snapshot"

    if pred_df is None or pred_df.empty:
        return None, "unavailable", err_note

    pred_col = "HGB" if "HGB" in pred_df.columns else "prediction"
    out = pd.DataFrame(
        {
            "SKU_ID": pred_df["SKU_ID"].astype(str).str.strip(),
            "Forecast_Week": pd.to_datetime(pred_df["WeekStart"]).dt.strftime("%Y-%m-%d"),
            "Predicted_Quantity": pd.to_numeric(pred_df[pred_col], errors="coerce"),
            "Eligibility_Reason": (
                pred_df["reason"].astype(str) if "reason" in pred_df.columns else "predicted"
            ),
        }
    )
    _RECOVERED_PARITY_RAM_CACHE[cache_key] = (out.copy(), parity_mode, err_note)
    if parity_mode == "exact_live":
        _save_recovered_disk_cache(cache_key, out, parity_mode)
    return out, parity_mode, err_note


def build_feature_panel_from_weekly(weekly_sales: pd.DataFrame, max_date_str: Optional[str] = None) -> pd.DataFrame:
    """
    Build strictly causal (no time leakage) SKU-Week historical panel + next-week target rows
    aligned with `src/serving/serving.py`:
      - Truncates any incomplete trailing week (only uses full Mon-Sun closed weeks).
      - Leaves missing weeks without transactions as NaN (`unverified_no_sale`) — NEVER fabricates zero labels.
    """
    if weekly_sales.empty:
        return pd.DataFrame()

    df = weekly_sales.copy()
    df["WeekStart"] = pd.to_datetime(df["WeekStart"])

    # Drop partial trailing week (e.g. Dec 29-31 when data ends Wednesday 2025-12-31)
    if max_date_str:
        max_dt = pd.Timestamp(max_date_str)
        last_mon = max_dt - pd.Timedelta(days=max_dt.dayofweek)
        if max_dt.dayofweek < 6:
            closed_mon = last_mon - pd.Timedelta(days=7)
            if (df["WeekStart"] <= closed_mon).any():
                df = df[df["WeekStart"] <= closed_mon].copy()

    global_min_week = df["WeekStart"].min()
    global_max_week = df["WeekStart"].max()

    all_mondays = pd.date_range(global_min_week, global_max_week, freq="W-MON")
    if len(all_mondays) == 0:
        return pd.DataFrame()

    sku_starts = df.groupby("SKU_ID", sort=True)["WeekStart"].min()
    monday_vals = all_mondays.to_numpy()
    start_indices = np.searchsorted(monday_vals, sku_starts.to_numpy(), side="left")
    counts = len(monday_vals) - start_indices
    valid_mask = counts > 0
    if not valid_mask.any():
        return pd.DataFrame()

    valid_skus = sku_starts.index.to_numpy()[valid_mask]
    valid_starts = start_indices[valid_mask]
    valid_counts = counts[valid_mask]

    grid = pd.DataFrame(
        {
            "SKU_ID": np.repeat(valid_skus, valid_counts),
            "WeekStart": np.concatenate([monday_vals[i:] for i in valid_starts]),
            "Row_Type": "HISTORICAL",
            "active_age": np.concatenate([np.arange(c, dtype=float) for c in valid_counts]),
        }
    )
    panel = grid.merge(
        df[["SKU_ID", "WeekStart", "Actual_Quantity", "Actual_Revenue"]],
        on=["SKU_ID", "WeekStart"],
        how="left",
    )[["SKU_ID", "WeekStart", "Actual_Quantity", "Actual_Revenue", "Row_Type", "active_age"]]
    panel = panel.sort_values(["SKU_ID", "WeekStart"]).reset_index(drop=True)

    next_week_ts = global_max_week + pd.Timedelta(days=7)
    next_rows = (
        panel.groupby("SKU_ID", as_index=False)["active_age"]
        .max()
        .assign(
            WeekStart=next_week_ts,
            Actual_Quantity=np.nan,
            Actual_Revenue=np.nan,
            Row_Type="FORECAST_TARGET",
        )
    )
    next_rows["active_age"] = next_rows["active_age"] + 1.0
    panel = pd.concat([panel, next_rows], ignore_index=True).sort_values(["SKU_ID", "WeekStart"]).reset_index(drop=True)

    g = panel.groupby("SKU_ID", sort=False)["Actual_Quantity"]
    panel["lag_1"] = g.shift(1)
    panel["lag_2"] = g.shift(2)
    panel["lag_3"] = g.shift(3)
    panel["lag_4"] = g.shift(4)
    panel["lag_8"] = g.shift(8)

    shifted = panel["lag_1"]
    shifted_grp = shifted.groupby(panel["SKU_ID"], sort=False)
    panel["rolling_mean_4"] = shifted_grp.rolling(4, min_periods=1).mean().to_numpy()
    panel["rolling_mean_8"] = shifted_grp.rolling(8, min_periods=1).mean().to_numpy()
    panel["rolling_std_4"] = shifted_grp.rolling(4, min_periods=2).std().fillna(0.0).to_numpy()
    panel["trend_slope_4"] = (
        -1.5 * panel["lag_4"] - 0.5 * panel["lag_3"] + 0.5 * panel["lag_2"] + 1.5 * panel["lag_1"]
    ) / 5.0

    panel["month"] = panel["WeekStart"].dt.month.astype(float)
    panel["quarter"] = panel["WeekStart"].dt.quarter.astype(float)
    panel["week_of_year"] = panel["WeekStart"].dt.isocalendar().week.astype(float)
    panel["woy_sin"] = np.sin(2.0 * np.pi * panel["week_of_year"] / 52.0)
    panel["woy_cos"] = np.cos(2.0 * np.pi * panel["week_of_year"] / 52.0)
    return panel


def _forecast_recursive_horizon(
    panel: pd.DataFrame,
    prod_model: LoadedProductionModel,
    horizon_weeks: int = 1,
    step1_override: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    UC-03: Recursive multi-step HGB forecasting for 1 week (7 days) or 4 weeks (28 days).
    When `step1_override` (RECOVERED HGB champion) is provided:
      - Step 1 matches `predict_research` bit-for-bit.
      - Steps 2..4 project consistently from Step 1 (never mixing mismatched D0 scale).
    """
    hist_df = panel[panel["Row_Type"] == "HISTORICAL"].sort_values(["SKU_ID", "WeekStart"])
    target_rows = panel[panel["Row_Type"] == "FORECAST_TARGET"].sort_values("SKU_ID")
    if target_rows.empty:
        return pd.DataFrame(columns=["SKU_ID", "WeekStart", "Horizon_Step", "Predicted_Quantity"])

    max_hist_week = hist_df["WeekStart"].max()
    sku_histories: Dict[str, List[float]] = {}
    sku_base_age: Dict[str, float] = {}
    for sku, grp in hist_df.groupby("SKU_ID", sort=False):
        vals = grp["Actual_Quantity"].to_numpy(dtype=float)
        sku_histories[str(sku)] = list(vals[-8:])
        sku_base_age[str(sku)] = float(grp["active_age"].iloc[-1])

    skus = sorted(sku_histories.keys())
    override_map: Dict[str, float] = {}
    override_week_ts: Optional[pd.Timestamp] = None
    if step1_override is not None and not step1_override.empty:
        override_week_ts = pd.Timestamp(step1_override["Forecast_Week"].iloc[0])
        for row in step1_override.itertuples(index=False):
            if pd.notna(row.Predicted_Quantity):
                override_map[str(row.SKU_ID)] = max(0.0, float(row.Predicted_Quantity))

    base_step1_week = override_week_ts if override_week_ts is not None else (max_hist_week + pd.Timedelta(days=7))
    using_recovered = bool(override_map)

    all_steps: List[pd.DataFrame] = []
    for step in range(1, max(1, int(horizon_weeks)) + 1):
        wk_ts = base_step1_week + pd.Timedelta(days=7 * (step - 1))
        iso_w = float(wk_ts.isocalendar().week)
        month_v = float(wk_ts.month)
        woy_sin = float(np.sin(2.0 * np.pi * iso_w / 52.0))
        woy_cos = float(np.cos(2.0 * np.pi * iso_w / 52.0))

        feat_rows = []
        for sku in skus:
            h = sku_histories[sku]
            n = len(h)
            w4 = [v for v in h[-4:] if np.isfinite(v)]
            w8 = [v for v in h[-8:] if np.isfinite(v)]
            l1 = h[-1] if n >= 1 else np.nan
            l2 = h[-2] if n >= 2 else np.nan
            l3 = h[-3] if n >= 3 else np.nan
            l4 = h[-4] if n >= 4 else np.nan
            l8 = h[-8] if n >= 8 else np.nan
            slope4 = (
                ((-1.5 * l4 - 0.5 * l3 + 0.5 * l2 + 1.5 * l1) / 5.0)
                if (n >= 4 and all(np.isfinite(v) for v in (l1, l2, l3, l4)))
                else np.nan
            )
            feat_rows.append(
                {
                    "lag_1": l1,
                    "lag_2": l2,
                    "lag_3": l3,
                    "lag_4": l4,
                    "lag_8": l8,
                    "rolling_mean_4": float(np.mean(w4)) if w4 else np.nan,
                    "rolling_mean_8": float(np.mean(w8)) if w8 else np.nan,
                    "rolling_std_4": float(np.std(w4, ddof=1)) if len(w4) >= 2 else 0.0,
                    "trend_slope_4": slope4,
                    "month": month_v,
                    "week_of_year": iso_w,
                    "woy_sin": woy_sin,
                    "woy_cos": woy_cos,
                    "active_age": sku_base_age[sku] + float(step),
                }
            )

        feat_df = pd.DataFrame(feat_rows)
        if step == 1 and using_recovered:
            preds = np.array([override_map.get(s, np.nan) for s in skus], dtype=float)
        elif using_recovered:
            # Project steps 2..4 consistently from the RECOVERED step-1 scale (never jump to D0 scale)
            preds = np.array(
                [
                    float(np.mean(sku_histories[s][-4:])) if s in override_map else np.nan
                    for s in skus
                ],
                dtype=float,
            )
        elif prod_model.artifact is not None:
            preds = _predict_array(prod_model, feat_df)
        else:
            preds = np.maximum(0.0, feat_df["rolling_mean_4"].fillna(0.0).to_numpy(dtype=float))

        for sku, pval in zip(skus, preds):
            if np.isfinite(pval):
                sku_histories[sku].append(float(pval))

        all_steps.append(
            pd.DataFrame(
                {
                    "SKU_ID": skus,
                    "WeekStart": wk_ts,
                    "Horizon_Step": step,
                    "Predicted_Quantity": np.round(np.nan_to_num(preds, nan=0.0), 2),
                    "Is_Eligible": np.isfinite(preds),
                }
            )
        )

    return pd.concat(all_steps, ignore_index=True)


def compute_forecast_horizon(
    panel: pd.DataFrame,
    prod_model: LoadedProductionModel,
    horizon_weeks: int = 1,
    max_date_str: Optional[str] = None,
    explicit_closed_week: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute the ML forecast horizon (independent of replenishment cover / anomaly alert sliders).
    Allows Streamlit to cache model inference separately from fast business-rule recomputation.
    """
    closed_week_str = _resolve_closed_week(
        panel, max_date_str=max_date_str, explicit_closed_week=explicit_closed_week
    )
    recovered_step1: Optional[pd.DataFrame] = None
    parity_mode = "embedded_local"
    parity_err: Optional[str] = None

    if prod_model.recovered_release_dir is not None:
        recovered_step1, parity_mode, parity_err = _run_recovered_hgb_parity(
            prod_model.recovered_release_dir, closed_week_str
        )

    horizon_weekly = _forecast_recursive_horizon(
        panel=panel,
        prod_model=prod_model,
        horizon_weeks=horizon_weeks,
        step1_override=recovered_step1,
    )
    return horizon_weekly, {
        "parity_mode": parity_mode,
        "parity_error": parity_err,
        "closed_week": closed_week_str,
    }


def run_enterprise_forecast(
    panel: pd.DataFrame,
    prod_model: LoadedProductionModel,
    sku_master_df: pd.DataFrame,
    inventory_sku_df: Optional[pd.DataFrame] = None,
    target_cover_weeks: float = 2.0,
    horizon_weeks: int = 1,
    anomaly_threshold_pct: float = 25.0,
    max_date_str: Optional[str] = None,
    explicit_closed_week: Optional[str] = None,
    precomputed_horizon_weekly: Optional[pd.DataFrame] = None,
    precomputed_parity_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run next 1-week or 4-week HGB forecast, compute UC-04 demand anomaly alerts
    (vs 4-week rolling average), and generate replenishment recommendations.
    Returns: (forecast_summary_df, horizon_weekly_df).
    """
    target_rows = panel[panel["Row_Type"] == "FORECAST_TARGET"].sort_values("SKU_ID").copy()
    if target_rows.empty:
        return pd.DataFrame(), pd.DataFrame()

    if precomputed_horizon_weekly is not None and precomputed_parity_meta is not None:
        horizon_weekly = precomputed_horizon_weekly
        parity_mode = str(precomputed_parity_meta.get("parity_mode", "embedded_local"))
        parity_err = precomputed_parity_meta.get("parity_error")
        closed_week_str = str(precomputed_parity_meta.get("closed_week", ""))
    else:
        horizon_weekly, meta = compute_forecast_horizon(
            panel=panel,
            prod_model=prod_model,
            horizon_weeks=horizon_weeks,
            max_date_str=max_date_str,
            explicit_closed_week=explicit_closed_week,
        )
        parity_mode = str(meta["parity_mode"])
        parity_err = meta["parity_error"]
        closed_week_str = str(meta["closed_week"])

    step1 = (
        horizon_weekly[horizon_weekly["Horizon_Step"] == 1][["SKU_ID", "WeekStart", "Predicted_Quantity"]]
        .rename(columns={"Predicted_Quantity": "Pred_W1", "WeekStart": "Actual_Forecast_Week"})
    )
    tot_horizon = (
        horizon_weekly.groupby("SKU_ID", as_index=False)["Predicted_Quantity"]
        .sum()
        .rename(columns={"Predicted_Quantity": "Predicted_Horizon_Total"})
    )

    last_w = target_rows["lag_1"].fillna(0.0).to_numpy(dtype=float)
    r4 = target_rows["rolling_mean_4"].fillna(0.0).to_numpy(dtype=float)

    out = pd.DataFrame(
        {
            "SKU_ID": target_rows["SKU_ID"].astype(str).values,
            "Last_Week_Actual": np.round(last_w, 1),
            "Rolling_4W_Avg": np.round(r4, 1),
            "Model": prod_model.display_name,
        }
    )
    out = out.merge(step1, on="SKU_ID", how="left")
    out = out.merge(tot_horizon, on="SKU_ID", how="left")
    out["Forecast_Week"] = pd.to_datetime(out["Actual_Forecast_Week"]).dt.strftime("%Y-%m-%d")
    out["Predicted_Quantity"] = np.round(out["Pred_W1"].fillna(0.0), 2)
    out["Predicted_Horizon_Total"] = np.round(out["Predicted_Horizon_Total"].fillna(out["Predicted_Quantity"]), 2)
    out = out.drop(columns=["Pred_W1", "Actual_Forecast_Week"])
    out.attrs["parity_mode"] = parity_mode
    out.attrs["parity_error"] = parity_err
    out.attrs["closed_week"] = closed_week_str

    preds = out["Predicted_Quantity"].to_numpy(dtype=float)
    wow_pct = np.divide(
        (preds - last_w) * 100.0,
        last_w,
        out=np.zeros_like(preds, dtype=float),
        where=last_w > 0,
    )
    out["WoW_Change_Pct"] = np.round(wow_pct, 1)

    # UC-04: Anomaly detection vs Rolling 4-Week Average (configurable slider threshold)
    thr = max(5.0, float(anomaly_threshold_pct))
    anom_pct = np.divide(
        (preds - r4) * 100.0,
        r4,
        out=np.zeros_like(preds, dtype=float),
        where=r4 >= 1.0,
    )
    out["Anomaly_Delta_Pct"] = np.round(anom_pct, 1)
    out["Anomaly_Status"] = np.where(
        (r4 >= 1.0) & (anom_pct >= thr),
        "Tăng đột biến",
        np.where((r4 >= 1.0) & (anom_pct <= -thr), "Sụt giảm mạnh", "Ổn định"),
    )

    if sku_master_df is not None and not sku_master_df.empty:
        master_cols = [
            c
            for c in [
                "SKU_ID",
                "product_name",
                "subcategory_name",
                "brand_name",
                "avg_selling_price",
                "avg_unit_cost",
                "gross_margin_pct",
            ]
            if c in sku_master_df.columns
        ]
        out = out.merge(sku_master_df[master_cols], on="SKU_ID", how="left")
    else:
        out["product_name"] = out["SKU_ID"]
        out["subcategory_name"] = "Chưa phân loại"
        out["brand_name"] = "Khác"
        out["avg_selling_price"] = 0.0
        out["avg_unit_cost"] = 0.0
        out["gross_margin_pct"] = 0.0

    for col, fallback in [("product_name", None), ("subcategory_name", "Chưa phân loại"), ("brand_name", "Khác")]:
        if col not in out.columns:
            out[col] = out["SKU_ID"] if fallback is None else fallback
        else:
            out[col] = out[col].fillna(out["SKU_ID"] if fallback is None else fallback).astype(str)

    out["avg_selling_price"] = out["avg_selling_price"].fillna(0.0)
    out["avg_unit_cost"] = out["avg_unit_cost"].fillna(0.0)

    has_inv = inventory_sku_df is not None and not inventory_sku_df.empty
    if has_inv:
        out = out.merge(
            inventory_sku_df[
                ["SKU_ID", "Available_Stock", "Reorder_Point", "Safety_Stock", "Weighted_Unit_Cost"]
            ],
            on="SKU_ID",
            how="left",
        )
        out["effective_unit_cost"] = np.where(
            out["avg_unit_cost"] > 0,
            out["avg_unit_cost"],
            out["Weighted_Unit_Cost"].fillna(0.0),
        )
    else:
        out["Available_Stock"] = np.nan
        out["Reorder_Point"] = np.nan
        out["Safety_Stock"] = np.nan
        out["effective_unit_cost"] = out["avg_unit_cost"]

    cover_list: List[Optional[float]] = []
    po_list: List[float] = []
    risk_list: List[str] = []
    rev_risk_list: List[float] = []
    action_list: List[str] = []
    reason_list: List[str] = []

    for row in out.itertuples(index=False):
        pred = float(row.Predicted_Quantity)
        r4_val = float(row.Rolling_4W_Avg)
        delta_pct = float(row.Anomaly_Delta_Pct)
        avail = None if pd.isna(row.Available_Stock) else float(row.Available_Stock)
        rop = 0.0 if pd.isna(row.Reorder_Point) else float(row.Reorder_Point)
        safety = 0.0 if pd.isna(row.Safety_Stock) else float(row.Safety_Stock)
        price = float(row.avg_selling_price)
        anom_st = str(row.Anomaly_Status)

        if avail is None:
            cover_list.append(None)
            po_list.append(0.0)
            rev_risk_list.append(0.0)
            risk_list.append("Chưa có số liệu kho")
            if anom_st == "Tăng đột biến":
                action_list.append("Chuẩn bị nguồn hàng tăng cường")
                reason_list.append(f"Nhu cầu dự kiến tăng {delta_pct:+.0f}% so với TB 4 tuần ({r4_val:.1f} → {pred:.1f} sp)")
            elif anom_st == "Sụt giảm mạnh":
                action_list.append("Rà soát giá bán và sức mua")
                reason_list.append(f"Nhu cầu dự kiến giảm {delta_pct:.0f}% so với TB 4 tuần ({r4_val:.1f} → {pred:.1f} sp)")
            else:
                action_list.append("Theo dõi bình thường")
                reason_list.append(f"Sức bán ổn định quanh TB 4 tuần ({r4_val:.1f} sp)")
            continue

        cover = round(avail / pred, 2) if pred > 0.05 else (99.0 if avail > 0 else 0.0)
        cover_list.append(min(cover, 99.0))

        target_stock = max(rop + pred, safety + target_cover_weeks * pred)
        need_reorder = (avail < pred) or (avail < rop) or (cover < target_cover_weeks)
        po_qty = float(math.ceil(max(0.0, target_stock - avail))) if (need_reorder and pred > 0) else 0.0
        po_list.append(po_qty)

        shortfall = max(0.0, pred - avail)
        rev_risk_list.append(round(shortfall * price, 2))

        if pred > 0 and (avail < pred or cover < 1.0):
            risk_list.append("Sắp hết hàng")
            action_list.append("Đặt nhập khẩn cấp ngay trong tuần")
            extra = f"; nhu cầu tăng {delta_pct:+.0f}% so với TB 4 tuần" if anom_st == "Tăng đột biến" else ""
            reason_list.append(f"Tồn kho {avail:.0f} sp thấp hơn dự kiến bán ({pred:.1f} sp), chỉ đủ bán {cover:.1f} tuần{extra}")
        elif pred > 0 and (avail < rop or cover < target_cover_weeks):
            risk_list.append("Nên nhập thêm")
            action_list.append("Lên đơn bổ sung theo mức dự trữ")
            reason_list.append(f"Tồn kho {avail:.0f} sp chỉ đủ bán {cover:.1f} tuần (dưới mục tiêu {target_cover_weeks:.1f} tuần)")
        elif cover > 8.0 and avail > 0:
            risk_list.append("Tồn kho nhiều")
            action_list.append("Ưu tiên đẩy bán / chạy khuyến mãi")
            reason_list.append(f"Tồn kho {avail:.0f} sp đủ bán {min(cover, 99.0):.0f} tuần; có nguy cơ tồn đọng vốn")
        else:
            risk_list.append("An toàn")
            if anom_st == "Tăng đột biến":
                action_list.append("Theo dõi sát sức bán tăng đột biến")
                reason_list.append(f"Dự báo tăng {delta_pct:+.0f}% so với TB 4 tuần ({r4_val:.1f} → {pred:.1f} sp); tồn kho tạm đủ")
            elif anom_st == "Sụt giảm mạnh":
                action_list.append("Kiểm tra nguyên nhân giảm sức mua")
                reason_list.append(f"Dự báo giảm {delta_pct:.0f}% so với TB 4 tuần ({r4_val:.1f} → {pred:.1f} sp)")
            else:
                action_list.append("Duy trì kế hoạch hiện tại")
                reason_list.append(f"Sức bán ổn định ({pred:.1f} sp/tuần); tồn kho đủ bán {cover:.1f} tuần")

    out["Stock_Cover_Weeks"] = cover_list
    out["Suggested_PO_Qty"] = po_list
    out["Estimated_PO_Cost"] = np.round(out["Suggested_PO_Qty"] * out["effective_unit_cost"], 2)
    out["Projected_Revenue"] = np.round(out["Predicted_Horizon_Total"] * out["avg_selling_price"], 2)
    out["Projected_Gross_Profit"] = np.round(
        out["Predicted_Horizon_Total"] * (out["avg_selling_price"] - out["effective_unit_cost"]).clip(lower=0.0), 2
    )
    out["Revenue_At_Risk"] = rev_risk_list
    out["Risk_Status"] = risk_list
    out["Action_Note"] = action_list
    out["Main_Reason"] = reason_list

    risk_order = {
        "Sắp hết hàng": 0,
        "Nên nhập thêm": 1,
        "An toàn": 2,
        "Tồn kho nhiều": 3,
        "Chưa có số liệu kho": 4,
    }
    out["_sort_risk"] = out["Risk_Status"].map(risk_order).fillna(9)
    out = (
        out.sort_values(
            ["_sort_risk", "Revenue_At_Risk", "Suggested_PO_Qty", "Predicted_Quantity"],
            ascending=[True, False, False, False],
        )
        .drop(columns=["_sort_risk"])
        .reset_index(drop=True)
    )
    return out, horizon_weekly


def _calc_metrics(y_true: np.ndarray, y_hat: np.ndarray) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"mae": 0.0, "rmse": 0.0, "wape_pct": 0.0, "r2": 0.0, "accuracy_pct": 0.0, "n": 0}
    err = y_hat - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    tot_actual = float(np.sum(np.abs(y_true)))
    wape = (float(np.sum(np.abs(err))) / tot_actual * 100.0) if tot_actual > 0 else 0.0
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "wape_pct": round(wape, 1),
        "r2": round(r2, 3),
        "accuracy_pct": round(max(0.0, 100.0 - wape), 1),
        "n": int(n),
    }


def compute_model_performance(
    panel: pd.DataFrame,
    prod_model: LoadedProductionModel,
    sku_master_df: pd.DataFrame,
    eval_weeks: int = 12,
) -> Dict[str, Any]:
    """
    UC-07: Compute MAE, RMSE, WAPE%, R² overall, by week, and by product subcategory,
    plus degradation alert when WAPE > 40% or latest week MAE > 1.25x overall MAE.
    """
    eval_df: Optional[pd.DataFrame] = None
    source_note = f"Đối chiếu trên {eval_weeks} tuần bán hàng gần nhất"

    # Prefer official pre-refit Validation predictions if running sealed RECOVERED HGB release
    if prod_model.recovered_release_dir is not None:
        val_path = prod_model.recovered_release_dir / "context" / "validation_predictions.parquet"
        if val_path.is_file():
            try:
                vdf = pd.read_parquet(val_path)
                if {"SKU_ID", "WeekStart", "WeeklyQuantity", "HGB"}.issubset(vdf.columns):
                    vdf = vdf[vdf["WeeklyQuantity"].notna() & vdf["HGB"].notna()].copy()
                    vdf["SKU_ID"] = vdf["SKU_ID"].astype(str).str.strip()
                    vdf["WeekStart"] = pd.to_datetime(vdf["WeekStart"])
                    eval_df = vdf.rename(columns={"WeeklyQuantity": "y_true", "HGB": "y_hat"})[
                        ["SKU_ID", "WeekStart", "y_true", "y_hat"]
                    ]
                    source_note = "Đối chiếu trên bộ dữ liệu kiểm định chuẩn"
            except Exception:
                eval_df = None

        if eval_df is None:
            for ff_cand in (
                PROJECT_ROOT / "data" / "serve" / "current" / "tables" / "fact_forecast.csv",
                FLOW2_PACKAGE_DIR / "data" / "serve" / "current" / "tables" / "fact_forecast.csv",
            ):
                if not ff_cand.is_file():
                    continue
                try:
                    fdf = pd.read_csv(ff_cand, dtype={"SKU_ID": "string"})
                    if {"SKU_ID", "WeekStart", "WeeklyQuantity", "split", "model", "prediction"}.issubset(fdf.columns):
                        vdf = fdf[
                            (fdf["model"] == "HGB")
                            & (fdf["split"] == "validation")
                            & fdf["WeeklyQuantity"].notna()
                            & fdf["prediction"].notna()
                        ].copy()
                        if not vdf.empty:
                            vdf["SKU_ID"] = vdf["SKU_ID"].astype(str).str.strip()
                            vdf["WeekStart"] = pd.to_datetime(vdf["WeekStart"])
                            eval_df = vdf.rename(columns={"WeeklyQuantity": "y_true", "prediction": "y_hat"})[
                                ["SKU_ID", "WeekStart", "y_true", "y_hat"]
                            ]
                            source_note = "Đối chiếu trên bộ dữ liệu kiểm định chuẩn"
                            break
                except Exception:
                    eval_df = None

    if eval_df is None:
        hist = panel[
            (panel["Row_Type"] == "HISTORICAL") & panel["Actual_Quantity"].notna() & panel["lag_1"].notna()
        ].copy()
        if hist.empty or prod_model.artifact is None:
            empty_m = _calc_metrics(np.array([]), np.array([]))
            return {
                "overall": empty_m,
                "by_week": pd.DataFrame(),
                "by_subcategory": pd.DataFrame(),
                "is_degraded": False,
                "alert_message": "Chưa đủ dữ liệu lịch sử để đo hiệu năng mô hình",
                "source_note": source_note,
            }
        recent_weeks = sorted(hist["WeekStart"].unique())[-eval_weeks:]
        hist = hist[hist["WeekStart"].isin(recent_weeks)].copy()
        hist["y_true"] = hist["Actual_Quantity"].to_numpy(dtype=float)
        hist["y_hat"] = _predict_array(prod_model, hist)
        eval_df = hist[["SKU_ID", "WeekStart", "y_true", "y_hat"]].copy()

    overall = _calc_metrics(eval_df["y_true"].to_numpy(dtype=float), eval_df["y_hat"].to_numpy(dtype=float))

    week_rows = []
    for wk, grp in eval_df.groupby("WeekStart"):
        m = _calc_metrics(grp["y_true"].to_numpy(dtype=float), grp["y_hat"].to_numpy(dtype=float))
        week_rows.append(
            {
                "WeekStart": pd.Timestamp(wk),
                "Tuần": pd.Timestamp(wk).strftime("%Y-%m-%d"),
                "MAE": m["mae"],
                "RMSE": m["rmse"],
                "WAPE (%)": m["wape_pct"],
                "R2": m["r2"],
                "Số mẫu": m["n"],
            }
        )
    by_week = pd.DataFrame(week_rows).sort_values("WeekStart").reset_index(drop=True)

    if sku_master_df is not None and not sku_master_df.empty:
        eval_cat = eval_df.merge(
            sku_master_df[["SKU_ID", "subcategory_name"]], on="SKU_ID", how="left"
        )
        eval_cat["subcategory_name"] = eval_cat["subcategory_name"].fillna("Chưa phân loại")
    else:
        eval_cat = eval_df.assign(subcategory_name="Chưa phân loại")

    cat_rows = []
    for cat, grp in eval_cat.groupby("subcategory_name"):
        m = _calc_metrics(grp["y_true"].to_numpy(dtype=float), grp["y_hat"].to_numpy(dtype=float))
        cat_rows.append(
            {
                "Ngành hàng": str(cat),
                "Lượt đánh giá": m["n"],
                "Sai số TB (sp)": m["mae"],
                "Độ lệch cao điểm": m["rmse"],
                "Tỷ lệ sai số (%)": m["wape_pct"],
                "Mức độ khớp (R²)": m["r2"],
            }
        )
    by_subcategory = (
        pd.DataFrame(cat_rows).sort_values("Lượt đánh giá", ascending=False).reset_index(drop=True)
        if cat_rows
        else pd.DataFrame()
    )

    # Degradation alert check (policy: WAPE > 40% or latest week MAE > 1.25x overall MAE)
    alerts: List[str] = []
    if overall["wape_pct"] > 40.0:
        alerts.append(
            f"Tỷ lệ sai số hiện tại ({overall['wape_pct']:.1f}%) đang vượt ngưỡng cho phép 40% — nên cập nhật tệp dự báo mới nhất từ bộ phận kỹ thuật."
        )
    if not by_week.empty and overall["mae"] > 0:
        latest_mae = float(by_week["MAE"].iloc[-1])
        if latest_mae > 1.25 * overall["mae"]:
            alerts.append(
                f"Sai số tuần gần nhất ({latest_mae:.2f} sp) tăng hơn 25% so với mức bình quân ({overall['mae']:.2f} sp) — cần rà soát biến động bán hàng."
            )

    is_degraded = len(alerts) > 0
    alert_msg = (
        " ".join(alerts)
        if is_degraded
        else "Độ chính xác dự báo đang ổn định (tỷ lệ sai số dưới 40%, không có dấu hiệu lệch bất thường)."
    )

    return {
        "overall": overall,
        "by_week": by_week,
        "by_subcategory": by_subcategory,
        "is_degraded": is_degraded,
        "alert_message": alert_msg,
        "source_note": source_note,
    }
