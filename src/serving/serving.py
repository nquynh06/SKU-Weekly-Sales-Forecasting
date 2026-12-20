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


def create_star(sales, sources, output, lake):
    output.mkdir(parents=True, exist_ok=True)
    # Keep the SQL Server demo contract as the only BI star schema. Keys and
    # column names intentionally match app/sql/create_dw_sqlserver.sql.
    orders = sources["SalesOrders"].drop_duplicates().copy()
    order_id = orders.SalesOrderID.astype("string").str.strip()
    orders = orders.loc[order_id.notna() & ~order_id.duplicated(keep=False)].copy()
    orders["SalesOrderID"] = orders.SalesOrderID.astype("string").str.strip()
    orders["OrderDay"] = pd.to_datetime(orders.OrderDate, errors="coerce", format="mixed").dt.normalize()
    order_cols = ["SalesOrderID", "OrderDay"] + [c for c in ("SalesChannelID", "SalesLocationID") if c in orders]
    lines = sales.merge(orders[order_cols], on="SalesOrderID", how="left", validate="many_to_one")
    lines["OrderDay"] = pd.to_datetime(lines.get("OrderDay", lines["OrderDate"]), errors="coerce", format="mixed").dt.normalize()
    lines["SalesLocationID"] = lines.get("SalesLocationID", pd.Series(index=lines.index, dtype="string")).fillna("__UNKNOWN__").astype("string").str.strip()
    lines["SalesLocationID"] = lines.SalesLocationID.replace({"": "__UNKNOWN__", "<NA>": "__UNKNOWN__", "nan": "__UNKNOWN__"})
    lines["SalesChannelID"] = lines.get("SalesChannelID", pd.Series(index=lines.index, dtype="string")).fillna("CHN_DIRECT").astype("string").str.strip()
    lines["SalesChannelID"] = lines.SalesChannelID.replace({"": "CHN_DIRECT", "<NA>": "CHN_DIRECT", "nan": "CHN_DIRECT"})
    if "PromotionID" not in lines:
        lines["PromotionID"] = "NO_PROMO"
    lines["PromotionID"] = lines.PromotionID.fillna("NO_PROMO").astype("string").str.strip().replace({"": "NO_PROMO", "<NA>": "NO_PROMO", "nan": "NO_PROMO"})
    for column in ("Quantity", "ActualSellingPrice", "RegularUnitPrice", "UnitCostAtSale"):
        if column not in lines:
            lines[column] = np.nan
        lines[column] = pd.to_numeric(lines[column], errors="coerce")
    if lines.ActualSellingPrice.isna().all() and "Revenue" in lines:
        lines["ActualSellingPrice"] = pd.to_numeric(lines.Revenue, errors="coerce").div(lines.Quantity).fillna(0.0)
    price = lines.ActualSellingPrice.where(lines.ActualSellingPrice.ge(0)).fillna(0.0)
    regular = lines.RegularUnitPrice.where(lines.RegularUnitPrice.ge(0)).fillna(price)
    cost = lines.UnitCostAtSale.where(lines.UnitCostAtSale.ge(0)).fillna(0.0)
    lines["ActualSellingPrice"] = price
    lines["RegularUnitPrice"] = regular
    lines["UnitCostAtSale"] = cost
    lines["Revenue"] = (lines.Quantity * price).round(2)
    lines["GrossProfit"] = (lines.Revenue - lines.Quantity * cost).round(2)
    lines["DiscountAmount"] = ((regular - price).clip(lower=0.0) * lines.Quantity).round(2)
    if lines[["OrderDay", "SKU_ID", "SalesLocationID", "SalesChannelID", "PromotionID"]].isna().any().any():
        raise ValueError("Cannot form SQL star grain: a required dimension key is missing")

    inv = sources.get("InventoryBalances", pd.DataFrame()).copy()
    if not inv.empty:
        aliases = {"ProductVariantID": "SKU_ID", "SKU": "SKU_ID", "InventoryOnHand": "AvailableQuantity", "OnHandQty": "AvailableQuantity", "SalesLocationID": "LocationID"}
        inv = inv.rename(columns={k: v for k, v in aliases.items() if k in inv and v not in inv})
        if "LocationID" not in inv: inv["LocationID"] = "__UNKNOWN__"
        for column in ("AvailableQuantity", "WeightedAvgUnitCost", "ReorderPointQty", "SafetyStockQty"):
            if column not in inv: inv[column] = 0.0
            inv[column] = pd.to_numeric(inv[column], errors="coerce").fillna(0.0)
        inv["SKU_ID"] = inv.SKU_ID.astype("string").str.strip()
        inv["LocationID"] = inv.LocationID.fillna("__UNKNOWN__").astype("string").str.strip().replace({"": "__UNKNOWN__", "nan": "__UNKNOWN__"})

    variants = sources["ProductVariants"].drop_duplicates().copy()
    variants["SKU_ID"] = variants.SKU_ID.astype("string").str.strip()
    products = sources["Products"].drop_duplicates().copy()
    if "Products" in sources and "ProductID" in products:
        products = products.drop_duplicates("ProductID", keep="first")
        keep = [c for c in ("ProductID", "ModelName", "SubcategoryID") if c in products]
        variants = variants.merge(products[keep], on="ProductID", how="left", validate="many_to_one")
    if "Subcategories" in sources and "SubcategoryID" in variants:
        subs = sources["Subcategories"].drop_duplicates("SubcategoryID", keep="first")
        variants = variants.merge(subs[[c for c in ("SubcategoryID", "SubcategoryName") if c in subs]], on="SubcategoryID", how="left", validate="many_to_one")
    color = variants.ColorName.fillna("").astype(str).str.strip() if "ColorName" in variants else pd.Series("", index=variants.index)
    model_name = variants.ModelName.fillna("").astype(str).str.strip() if "ModelName" in variants else pd.Series("", index=variants.index)
    variants["product_name"] = np.where((model_name != "") & (color != ""), model_name + " (" + color + ")", np.where(model_name != "", model_name, variants.SKU_ID))
    variants["subcategory_name"] = variants.get("SubcategoryName", pd.Series("Unknown", index=variants.index)).fillna("Unknown").astype(str).str.slice(0, 128)
    sku_sales = lines.groupby("SKU_ID", as_index=False).agg(unit_price=("ActualSellingPrice", "mean"), unit_cost=("UnitCostAtSale", "mean"))
    if not inv.empty:
        inv_sku = inv.groupby("SKU_ID", as_index=False).agg(available_stock=("AvailableQuantity", "sum"), reorder_point=("ReorderPointQty", "sum"), safety_stock=("SafetyStockQty", "sum"), inv_unit_cost=("WeightedAvgUnitCost", "mean"))
        sku_sales = sku_sales.merge(inv_sku, on="SKU_ID", how="outer", validate="one_to_one")
        sku_sales["unit_price"] = sku_sales.unit_price.fillna(0.0)
        sku_sales["unit_cost"] = sku_sales.unit_cost.where(sku_sales.unit_cost.gt(0), sku_sales.inv_unit_cost).fillna(0.0)
    sku_sales = sku_sales.merge(variants[["SKU_ID", "product_name", "subcategory_name"]].drop_duplicates("SKU_ID", keep="first"), on="SKU_ID", how="left", validate="one_to_one")
    sku_sales["unit_price"] = pd.to_numeric(sku_sales.unit_price, errors="coerce").fillna(0.0)
    sku_sales["unit_cost"] = pd.to_numeric(sku_sales.unit_cost, errors="coerce").fillna(0.0)
    sku_sales["product_name"] = sku_sales.product_name.fillna(sku_sales.SKU_ID).astype(str).str.slice(0, 200)
    sku_sales["subcategory_name"] = sku_sales.subcategory_name.fillna("Unknown")
    for column in ("available_stock", "reorder_point", "safety_stock"):
        if column not in sku_sales: sku_sales[column] = np.nan
    sku_dim = sku_sales[["SKU_ID", "product_name", "subcategory_name", "unit_price", "unit_cost", "available_stock", "reorder_point", "safety_stock"]].rename(columns={"SKU_ID": "sku_id"}).sort_values("sku_id").reset_index(drop=True)
    sku_dim.insert(0, "sku_key", np.arange(1, len(sku_dim) + 1, dtype=np.int64))
    sku_map = dict(zip(sku_dim.sku_id.astype(str), sku_dim.sku_key))

    locations = sources.get("Locations", pd.DataFrame()).copy()
    loc_names = locations.drop_duplicates("LocationID", keep="first").set_index("LocationID").LocationName.to_dict() if not locations.empty and {"LocationID", "LocationName"}.issubset(locations.columns) else {}
    loc_ids = set(lines.SalesLocationID.astype(str))
    if not inv.empty: loc_ids.update(inv.LocationID.astype(str))
    loc_stock = inv.assign(inv_value=inv.AvailableQuantity * inv.WeightedAvgUnitCost).groupby("LocationID", as_index=False).agg(total_stock_units=("AvailableQuantity", "sum"), inventory_value=("inv_value", "sum")) if not inv.empty else pd.DataFrame(columns=["LocationID", "total_stock_units", "inventory_value"])
    loc_dim = pd.DataFrame({"location_id": sorted(loc_ids)}).merge(loc_stock, left_on="location_id", right_on="LocationID", how="left").drop(columns="LocationID", errors="ignore")
    loc_dim["location_name"] = loc_dim.location_id.map(loc_names).fillna(loc_dim.location_id.map(lambda x: "Unknown / no physical location" if x == "__UNKNOWN__" else x))
    loc_dim[["total_stock_units", "inventory_value"]] = loc_dim[["total_stock_units", "inventory_value"]].fillna(0.0)
    loc_dim = loc_dim[["location_id", "location_name", "total_stock_units", "inventory_value"]].sort_values("location_id").reset_index(drop=True)
    loc_dim.insert(0, "location_key", np.arange(1, len(loc_dim) + 1, dtype=np.int64))
    loc_map = dict(zip(loc_dim.location_id.astype(str), loc_dim.location_key))

    channels = sources.get("SalesChannels", pd.DataFrame()).drop_duplicates("SalesChannelID", keep="first") if not sources.get("SalesChannels", pd.DataFrame()).empty else pd.DataFrame(columns=["SalesChannelID", "ChannelName"])
    channel_ids = sorted(set(lines.SalesChannelID.astype(str)) | set(channels.get("SalesChannelID", pd.Series(dtype=str)).dropna().astype(str)))
    channel_names = channels.set_index("SalesChannelID").ChannelName.to_dict() if {"SalesChannelID", "ChannelName"}.issubset(channels.columns) else {}
    channel_dim = pd.DataFrame({"channel_id": channel_ids, "channel_name": [name if pd.notna(name) and str(name).strip() else {"CHN_DIRECT": "Direct"}.get(x, x) for x in channel_ids for name in [channel_names.get(x)] ]})
    channel_dim.insert(0, "channel_key", np.arange(1, len(channel_dim) + 1, dtype=np.int64))
    channel_map = dict(zip(channel_dim.channel_id.astype(str), channel_dim.channel_key))

    promos = sources.get("Promotions", pd.DataFrame())
    promo_names = promos.drop_duplicates("PromotionID", keep="first").set_index("PromotionID").PromotionName.to_dict() if not promos.empty and {"PromotionID", "PromotionName"}.issubset(promos.columns) else {}
    promo_ids = sorted(set(lines.PromotionID.astype(str)))
    promo_dim = pd.DataFrame({"promotion_id": promo_ids, "promotion_name": ["No Promotion" if x == "NO_PROMO" else (promo_names.get(x) if pd.notna(promo_names.get(x)) and str(promo_names.get(x)).strip() else x) for x in promo_ids], "is_promoted": [0 if x == "NO_PROMO" else 1 for x in promo_ids]})
    promo_dim.insert(0, "promotion_key", np.arange(1, len(promo_dim) + 1, dtype=np.int64))
    promo_map = dict(zip(promo_dim.promotion_id.astype(str), promo_dim.promotion_key))

    dates = pd.Series(sorted(lines.OrderDay.dropna().unique()), name="full_date")
    week_start = dates - pd.to_timedelta(dates.dt.dayofweek, unit="D")
    date_dim = pd.DataFrame({"date_key": dates.dt.strftime("%Y%m%d").astype(int), "full_date": dates.dt.date, "week_start": week_start.dt.date, "month": dates.dt.month.astype(int), "quarter": "Q" + dates.dt.quarter.astype(str) + "-" + dates.dt.year.astype(str), "year": dates.dt.year.astype(int)})
    date_map = dict(zip(pd.to_datetime(dates).dt.strftime("%Y-%m-%d"), date_dim.date_key))
    daily = lines.groupby(["OrderDay", "SKU_ID", "SalesLocationID", "SalesChannelID", "PromotionID"], as_index=False).agg(gross_units=("Quantity", "sum"), revenue=("Revenue", "sum"), gross_profit=("GrossProfit", "sum"), discount_amount=("DiscountAmount", "sum"), order_count=("SalesOrderID", "nunique"), line_count=("SalesOrderLineID", "size"))
    fact = pd.DataFrame({"date_key": daily.OrderDay.dt.strftime("%Y-%m-%d").map(date_map), "sku_key": daily.SKU_ID.astype(str).map(sku_map), "location_key": daily.SalesLocationID.astype(str).map(loc_map), "channel_key": daily.SalesChannelID.astype(str).map(channel_map), "promotion_key": daily.PromotionID.astype(str).map(promo_map), "gross_units": daily.gross_units.round(2), "revenue": daily.revenue.round(2), "gross_profit": daily.gross_profit.round(2), "discount_amount": daily.discount_amount.round(2), "order_count": daily.order_count.astype(int), "line_count": daily.line_count.astype(int)})
    fact.insert(0, "sales_fact_id", np.arange(1, len(fact) + 1, dtype=np.int64))
    tables = {"dim_date": date_dim, "dim_sku": sku_dim, "dim_location": loc_dim, "dim_channel": channel_dim, "dim_promotion": promo_dim, "fact_sales": fact}
    expected_grain = ["date_key", "sku_key", "location_key", "channel_key", "promotion_key"]
    if fact.duplicated(expected_grain).any() or fact[expected_grain].isna().any().any():
        raise ValueError("Invalid SQL star fact grain or missing dimension key")
    if not np.isclose(fact.gross_units.sum(), pd.to_numeric(lines.Quantity, errors="coerce").sum()):
        raise AssertionError("SQL star gross units do not reconcile with cleaned source")
    with sqlite3.connect(output / "warehouse.sqlite") as connection:
        for name, df in tables.items():
            csv_write(df, output / f"{name}.csv")
            df.to_sql(name, connection, if_exists="replace", index=False)
            lake.write("serve", name, df)
        connection.execute("DROP VIEW IF EXISTS vw_sales_olap")
        connection.execute("CREATE VIEW vw_sales_olap AS SELECT f.*, d.full_date, d.week_start, d.month, d.quarter, d.year, s.sku_id, s.product_name, s.subcategory_name, l.location_name, c.channel_name, p.promotion_name, p.is_promoted FROM fact_sales f JOIN dim_date d USING(date_key) JOIN dim_sku s USING(sku_key) JOIN dim_location l USING(location_key) JOIN dim_channel c USING(channel_key) JOIN dim_promotion p USING(promotion_key)")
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
