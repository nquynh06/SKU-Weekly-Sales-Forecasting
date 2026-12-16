"""Validated star schema and saved-model H=1 inference shared by CLI and dashboard."""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from src.workflow.features import KEYS, TARGET, build_features, validate_inference_panel
from src.workflow.io import csv_write


def safe_dimension(frame, key):
    df = frame.drop(columns=["_SourceRow"], errors="ignore").drop_duplicates().copy()
    conflicts = df[key].duplicated(keep=False) | df[key].isna()
    if conflicts.any():
        raise ValueError(f"Dimension {key} has ambiguous/missing keys; resolve source conflicts")
    return df


def create_star(sales, panel, predictions, sources, output, lake):
    output.mkdir(parents=True, exist_ok=True)
    sku = safe_dimension(sources["ProductVariants"], "SKU_ID")
    products = safe_dimension(sources["Products"], "ProductID")
    for name, key in [("Brands", "BrandID"), ("Subcategories", "SubcategoryID")]:
        if name in sources:
            products = products.merge(safe_dimension(sources[name], key), on=key, how="left", validate="many_to_one")
    if "Categories" in sources:
        products = products.merge(safe_dimension(sources["Categories"], "CategoryID"), on="CategoryID", how="left", validate="many_to_one")
    sku = sku.merge(products, on="ProductID", how="left", validate="many_to_one")
    orders = safe_dimension(sources["SalesOrders"], "SalesOrderID")
    metadata = orders[["SalesOrderID", "SalesChannelID", "SalesLocationID"]]
    lines = sales.merge(metadata, on="SalesOrderID", how="left", validate="many_to_one")
    # Online orders can have no physical sales location. Use an explicit unknown
    # member so the star keeps those sales and its foreign key remains valid.
    lines["SalesLocationID"] = lines.SalesLocationID.fillna("__UNKNOWN__")
    for c in ["Quantity", "ActualSellingPrice"]:
        lines[c] = pd.to_numeric(lines[c], errors="coerce")
    lines["revenue"] = lines.Quantity * lines.ActualSellingPrice.where(lines.ActualSellingPrice.ge(0))
    fact = lines.groupby(["SKU_ID", "WeekStart", "SalesChannelID", "SalesLocationID"], dropna=False, as_index=False).agg(
        gross_units=("Quantity", "sum"), observed_revenue=("revenue", lambda s: s.sum(min_count=1)),
        lines=("SalesOrderLineID", "size"), missing_revenue_lines=("revenue", lambda s: s.isna().sum()))
    dates = pd.DataFrame({"WeekStart": sorted(set(sales.WeekStart) | set(panel.WeekStart))})
    dates["WeekEnd"] = dates.WeekStart + pd.Timedelta(days=6)
    dates["year"] = dates.WeekStart.dt.year
    dates["month"] = dates.WeekStart.dt.month
    dates["iso_week"] = dates.WeekStart.dt.isocalendar().week.astype(int)
    model_columns = [c for c in predictions if c == "MA4" or c.startswith(("RF_", "HGB_", "TabM_"))]
    forecasts = predictions.loc[~predictions.split.eq("train")].melt(
        id_vars=KEYS + [TARGET, "split"], value_vars=model_columns, var_name="model", value_name="prediction")
    tables = {"dim_sku": sku, "dim_week": dates,
              "dim_channel": safe_dimension(sources["SalesChannels"], "SalesChannelID"),
              "dim_location": safe_dimension(sources["Locations"], "LocationID").rename(columns={"LocationID": "SalesLocationID"}),
              "dim_model": pd.DataFrame({"model": model_columns}),
              "fact_weekly_sales": fact, "fact_forecast": forecasts,
              "fact_sku_week_labels": panel[KEYS + [TARGET, "label_status"]]}
    if lines.SalesLocationID.eq("__UNKNOWN__").any():
        unknown = {column: None for column in tables["dim_location"]}
        unknown.update(SalesLocationID="__UNKNOWN__", LocationName="Unknown / no physical location")
        tables["dim_location"] = pd.concat([tables["dim_location"], pd.DataFrame([unknown])], ignore_index=True)
    # Assert referential integrity and grain before publishing BI tables.
    for fk, dimension in [("SKU_ID", "dim_sku"), ("WeekStart", "dim_week"),
                          ("SalesChannelID", "dim_channel"), ("SalesLocationID", "dim_location")]:
        if fact[fk].isna().any() or not fact[fk].isin(tables[dimension][fk]).all():
            raise ValueError(f"Star schema orphan foreign key: {fk}")
    for table_name, keys in [("fact_weekly_sales", ["SKU_ID", "WeekStart", "SalesChannelID", "SalesLocationID"]),
                             ("fact_forecast", KEYS + ["model"]), ("fact_sku_week_labels", KEYS)]:
        if tables[table_name].duplicated(keys).any():
            raise ValueError(f"Invalid fact grain: {table_name}")
    if not np.isclose(fact.gross_units.sum(), sales.Quantity.astype(float).sum()):
        raise AssertionError("BI units do not reconcile with cleaned source")
    with sqlite3.connect(output / "warehouse.sqlite") as connection:
        for name, df in tables.items():
            csv_write(df, output / f"{name}.csv")
            df.to_sql(name, connection, if_exists="replace", index=False)
            lake.write("serve", name, df)
        connection.execute("CREATE VIEW IF NOT EXISTS vw_sales_kpi AS SELECT s.*, p.BrandName, p.SubcategoryName, p.CategoryName, c.ChannelName FROM fact_weekly_sales s LEFT JOIN dim_sku p USING(SKU_ID) LEFT JOIN dim_channel c USING(SalesChannelID)")
    return tables


def predict_next(history: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Forecast next closed-origin week, using the identical training transforms."""
    if history.empty or history.WeekStart.isna().any():
        raise ValueError("History must contain valid dates")
    history = history.copy()
    history["SKU_ID"] = history.SKU_ID.astype("string")
    if history[KEYS].isna().any().any() or history.SKU_ID.str.strip().eq("").any():
        raise ValueError("History has missing SKU or week keys")
    target_week = history.WeekStart.max() + pd.Timedelta(weeks=1)
    if target_week <= pd.Timestamp(bundle["fit_through"]):
        raise ValueError("Forecast week must be later than model fit_through")
    # Reindex missing calendar weeks as unknowns, never as zero sales.
    index = pd.MultiIndex.from_product([sorted(history.SKU_ID.unique()),
        pd.date_range(history.WeekStart.min(), target_week, freq="W-MON")], names=KEYS)
    if history.duplicated(KEYS).any():
        raise ValueError("Duplicate SKU-week history")
    if history.WeekStart.dt.dayofweek.ne(0).any():
        raise ValueError("History weeks must start on Monday")
    full = history.set_index(KEYS)[[TARGET]].reindex(index).reset_index()
    validate_inference_panel(full, bundle)
    # Online inference may be given a short history entirely after training.
    # Feature computation uses artificial boundaries only to satisfy split validation;
    # it does not refit any transformer or use target-week labels.
    weeks = sorted(full.WeekStart.unique())
    if len(weeks) < 3:
        raise ValueError("Provide at least two closed calendar weeks of history")
    features = build_features(full, weeks[0], weeks[-2])
    features = bundle["enricher"].transform(features)
    next_rows = features.loc[features.WeekStart.eq(target_week)].copy()
    next_rows["prediction"] = np.nan
    eligible = next_rows.eligible
    if eligible.any():
        next_rows.loc[eligible, "prediction"] = np.maximum(0, bundle["model"].predict(next_rows.loc[eligible, bundle["features"]]))
    next_rows["model"] = bundle["name"]
    next_rows["reason"] = np.where(eligible, "predicted", "no_known_quantity_in_prior_13_weeks")
    return next_rows[KEYS + ["OriginWeek", "prediction", "model", "reason"]]


def history_from_transactions(orders, lines, *, start_week, end_week, sku_universe=()):
    """Use the training cleaner and same conservative weekly label policy in demo.

    end_week is an explicitly declared closed week; source arrival completeness
    is still unverified, so no-sale rows stay unknown.
    """
    from src.data.clean_transactions import clean_transactions
    first, last = pd.Timestamp(start_week), pd.Timestamp(end_week)
    if first.dayofweek != 0 or last.dayofweek != 0 or first > last:
        raise ValueError("Closed-week interval must be ascending Mondays")
    orders, lines = orders.copy(), lines.copy()
    for table in (orders, lines):
        if "_SourceRow" not in table:
            table.insert(0, "_SourceRow", np.arange(2, len(table) + 2))
    clean, excluded, report = clean_transactions(orders, lines)
    clean["WeekStart"] = pd.to_datetime(clean.WeekStart)
    scoped = clean.loc[clean.WeekStart.between(first, last)]
    if scoped.empty:
        raise ValueError("No valid completed transactions in the declared closed-week interval")
    quantities = scoped.groupby(KEYS).Quantity.sum()
    skus = sorted(set(sku_universe) | set(scoped.SKU_ID.dropna().astype(str)))
    index = pd.MultiIndex.from_product([skus, pd.date_range(first, last, freq="W-MON")], names=KEYS)
    history = quantities.reindex(index).rename(TARGET).reset_index()
    history["label_status"] = np.where(history[TARGET].notna(), "observed_positive", "unverified_no_sale")
    return history, excluded, report
