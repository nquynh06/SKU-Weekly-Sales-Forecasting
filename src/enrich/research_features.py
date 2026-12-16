"""Causal gap/peer features and an audited inventory ledger; labels stay untouched."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.workflow.features import HISTORY, KEYS, TARGET, build_features
from src.workflow.io import csv_write, json_write

GAP = ["weeks_since_observed", "weeks_since_positive", "missing_streak", "has_prior_observed",
       "weeks_since_first_observed", "coverage_4", "coverage_8", "coverage_13",
       "positive_observation_fraction_13", "positive_mean_13", "positive_std_13", "positive_cv2_13",
       "observed_units_per_calendar_week_13", "known_zero_fraction_13", "last_positive_size", "last_observed_size"]
PEER = ["category_mean_1", "category_coverage_1", "brand_mean_1", "brand_coverage_1",
        "subcategory_mean_1", "subcategory_coverage_1", "relative_to_subcategory_1"]
INVENTORY = ["ledger_available_end_1", "ledger_zero_days_1", "ledger_receipts_1", "ledger_sales_1",
             "ledger_returns_1", "ledger_available_change_1", "ledger_has_opening_1"]
CATEGORIES = ["CategoryID", "SubcategoryID", "BrandID"]


def gap_features(panel, train_end, validation_end):
    frame = build_features(panel, train_end, validation_end)
    sku, y = frame.SKU_ID, frame[TARGET]
    t = frame.groupby("SKU_ID", sort=False).cumcount().astype(float)
    known, positive = y.notna(), y.gt(0)
    def shift(series):
        return series.groupby(sku, sort=False).shift(1)
    def forward(series):
        return series.groupby(sku, sort=False).ffill()
    def roll(series, window, minimum=1, stat="mean"):
        grouped = series.groupby(sku, sort=False).rolling(window, min_periods=minimum)
        result = grouped.std(ddof=0) if stat == "std" else grouped.mean()
        return result.reset_index(level=0, drop=True).reindex(frame.index)
    last = shift(forward(t.where(known)))
    last_pos = shift(forward(t.where(positive)))
    first = shift(forward(t.where(known).groupby(sku, sort=False).cummin()))
    extras = {"weeks_since_observed": t - last, "weeks_since_positive": t - last_pos,
              "missing_streak": (t - last - 1).where(last.notna(), t),
              "has_prior_observed": last.notna().astype(float), "weeks_since_first_observed": t - first}
    for window in (4, 8, 13):
        extras[f"coverage_{window}"] = roll(shift(known.astype(float)), window)
    previous_positive = shift(y.where(positive))
    mean, std = roll(previous_positive, 13), roll(previous_positive, 13, 2, "std")
    extras.update(positive_mean_13=mean, positive_std_13=std, positive_cv2_13=(std / mean).pow(2),
                  positive_observation_fraction_13=roll(shift(positive.astype(float)), 13),
                  observed_units_per_calendar_week_13=roll(shift(y.fillna(0)), 13),
                  known_zero_fraction_13=roll(shift(y.eq(0).astype(float).where(known)), 13),
                  last_positive_size=shift(forward(y.where(positive))), last_observed_size=shift(forward(y)))
    return pd.concat([frame, pd.DataFrame(extras)], axis=1)


def catalog(snapshot):
    def dimension(name, key):
        d = pd.read_csv(snapshot / f"{name}.csv", dtype="string").drop_duplicates()
        if d[key].isna().any() or d[key].duplicated().any():
            raise ValueError(f"Ambiguous catalog keys: {name}")
        return d
    sku = dimension("ProductVariants", "SKU_ID")[["SKU_ID", "ProductID"]]
    product = dimension("Products", "ProductID")[["ProductID", "BrandID", "SubcategoryID"]]
    subcat = dimension("Subcategories", "SubcategoryID")[["SubcategoryID", "CategoryID"]]
    return sku.merge(product, on="ProductID", validate="many_to_one").merge(subcat, on="SubcategoryID", validate="many_to_one")


def add_peers(frame, metadata):
    result = frame.merge(metadata[["SKU_ID", *CATEGORIES]], on="SKU_ID", how="left", validate="many_to_one")
    for key, prefix in [("CategoryID", "category"), ("BrandID", "brand"), ("SubcategoryID", "subcategory")]:
        group = result.groupby([key, "WeekStart"], dropna=False).lag_1
        result[f"{prefix}_mean_1"] = group.transform("mean")
        result[f"{prefix}_coverage_1"] = group.transform("count") / group.transform("size")
    result["relative_to_subcategory_1"] = result.lag_1 / result.subcategory_mean_1.replace(0, np.nan)
    return result


class CatalogEncoder:
    def fit(self, train):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        self.encoder.fit(train[CATEGORIES].fillna("__UNKNOWN__"))
        self.columns = [f"catalog_{i}" for i in range(len(self.encoder.get_feature_names_out()))]
        return self

    def transform(self, frame):
        x = self.encoder.transform(frame[CATEGORIES].fillna("__UNKNOWN__"))
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(x, columns=self.columns)], axis=1)


def inventory_ledger(snapshot, panel, output):
    """Apply available-condition inflows/outflows from dated opening/movement events.

    Same-timestamp events are pooled. Unknown initial balances are assumed zero
    and flagged; final reconciliation is a diagnostic, never a feature gate.
    """
    needed = ["InventoryMovementID", "MovementDateTime", "SKU_ID", "MovementType", "Quantity",
              "FromLocationID", "ToLocationID", "FromCondition", "ToCondition"]
    raw = pd.read_csv(snapshot / "InventoryMovements.csv", dtype="string", usecols=needed)
    m = raw.drop_duplicates().copy()
    if m.InventoryMovementID.isna().any() or m.InventoryMovementID.duplicated().any():
        raise ValueError("Conflicting inventory movement identifiers")
    m["date"] = pd.to_datetime(m.MovementDateTime, errors="coerce")
    m["qty"] = pd.to_numeric(m.Quantity, errors="coerce")
    invalid = m.date.isna() | m.SKU_ID.isna() | m.qty.isna() | m.qty.lt(0)
    if invalid.any():
        csv_write(m.loc[invalid], output / "inventory_invalid.csv")
        raise ValueError("Invalid inventory events; refusing untracked reconstruction")
    incoming = m.ToLocationID.notna() & m.ToCondition.eq("Available").fillna(False)
    outgoing = m.FromLocationID.notna() & m.FromCondition.eq("Available").fillna(False)
    m["delta"] = m.qty * (incoming.astype(int) - outgoing.astype(int))
    m["receipt"] = m.qty.where(m.MovementType.eq("Purchase Receipt") & incoming, 0)
    m["sale"] = m.qty.where(m.MovementType.eq("Sale") & outgoing, 0)
    m["returned"] = m.qty.where(m.MovementType.eq("Customer Return") & incoming, 0)
    m["opening"] = m.MovementType.eq("Opening Balance").astype(int)
    timestamp = m.groupby(["SKU_ID", "date"], as_index=False).delta.sum().sort_values(["SKU_ID", "date"])
    timestamp["level"] = timestamp.groupby("SKU_ID").delta.cumsum()
    daily = m.assign(day=m.date.dt.normalize()).groupby(["SKU_ID", "day"], as_index=False).agg(
        delta=("delta", "sum"), receipt=("receipt", "sum"), sale=("sale", "sum"),
        returned=("returned", "sum"), opening=("opening", "sum"))
    first_day = min(m.date.min().normalize(), panel.WeekStart.min() - pd.Timedelta(weeks=1))
    final_day = max(m.date.max().normalize(), panel.WeekStart.max() + pd.Timedelta(days=6))
    index = pd.MultiIndex.from_product([sorted(panel.SKU_ID.unique()), pd.date_range(first_day, final_day)], names=["SKU_ID", "day"])
    daily = daily.set_index(["SKU_ID", "day"]).reindex(index).fillna(0).reset_index()
    daily["level"] = daily.groupby("SKU_ID").delta.cumsum()
    daily["has_opening"] = daily.groupby("SKU_ID").opening.cumsum().gt(0)
    daily["zero_day"] = daily.level.le(0).astype(int)
    daily["WeekStart"] = daily.day - pd.to_timedelta(daily.day.dt.dayofweek, unit="D")
    weekly = daily.groupby(KEYS, as_index=False).agg(
        ledger_available_end_1=("level", "last"), ledger_zero_days_1=("zero_day", "sum"),
        ledger_receipts_1=("receipt", "sum"), ledger_sales_1=("sale", "sum"),
        ledger_returns_1=("returned", "sum"), ledger_available_change_1=("delta", "sum"),
        ledger_has_opening_1=("has_opening", "last"))
    # At target t, all inventory inputs come from the previous closed week.
    weekly["WeekStart"] += pd.Timedelta(weeks=1)
    weekly["ledger_has_opening_1"] = weekly.ledger_has_opening_1.astype(float)
    balances = pd.read_csv(snapshot / "InventoryBalances.csv", dtype="string")
    balances["available"] = pd.to_numeric(balances.AvailableQuantity, errors="raise")
    final = daily.groupby("SKU_ID")["level"].last().rename("reconstructed_available")
    check = final.to_frame().join(balances.groupby("SKU_ID").available.sum().rename("snapshot_available"), how="outer")
    check["difference"] = check.reconstructed_available - check.snapshot_available
    csv_write(check.reset_index(), output / "inventory_reconciliation.csv")
    status = {"rows": len(raw), "exact_duplicates_removed": len(raw) - len(m),
        "skus_with_opening": int(m.loc[m.opening.gt(0), "SKU_ID"].nunique()),
        "skus_with_movements": int(m.SKU_ID.nunique()), "skus_in_panel": int(panel.SKU_ID.nunique()),
        "negative_timestamp_levels": int(timestamp.level.lt(0).sum()),
        "reconciled_skus": int(np.isclose(check.reconstructed_available, check.snapshot_available).sum()),
        "total_skus_reconciled": len(check), "initialization": "zero before first event; dated opening applied where present",
        "snapshot_date": None, "historical_stockout_labels_verified": False,
        "latent_demand_recovery": "No independent latent-demand labels; evaluate synthetic censoring separately",
        "note": "End-balance agreement is supporting evidence, not independent proof of complete logs or store-level availability."}
    json_write(output / "inventory_audit.json", status)
    return weekly, status


def build_context(panel, config, metadata, inventory):
    frame = add_peers(gap_features(panel, config["train_end"], config["validation_end"]), metadata)
    frame = frame.merge(inventory, on=KEYS, how="left", validate="one_to_one")
    return frame
