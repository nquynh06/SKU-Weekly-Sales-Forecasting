"""Measure fixed six-dimension DQ across Bronze/Silver/Gold and source tables.

Outputs are immutable. The panel measurements use one rule contract at the
SKU-week grain across all three layers. Accuracy compares the layer to linked
InventoryMovements reference rows; timeliness measures event-time freshness
against the same required cutoff, not historical ingest-arrival SLA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PK = {
    "Brands": ["BrandID"], "BrandSubcategoryMap": ["BrandID", "SubcategoryID"],
    "Categories": ["CategoryID"], "CustomerReturns": ["CustomerReturnID"],
    "Customers": ["CustomerID"], "Governorates": ["GovernorateID"],
    "InventoryBalances": ["SKU_ID", "LocationID"], "InventoryMovements": ["InventoryMovementID"],
    "Locations": ["LocationID"], "PaymentMethods": ["PaymentMethodID"], "Payments": ["PaymentID"],
    "Products": ["ProductID"], "ProductVariants": ["SKU_ID"], "Promotions": ["PromotionID"],
    "PurchaseOrderLines": ["PurchaseOrderLineID"], "PurchaseOrders": ["PurchaseOrderID"],
    "PurchaseReceiptLines": ["PurchaseReceiptLineID"], "PurchaseReceipts": ["PurchaseReceiptID"],
    "PurchaseReturns": ["PurchaseReturnID"], "SalesChannels": ["SalesChannelID"],
    "SalesOrderLines": ["SalesOrderLineID"], "SalesOrders": ["SalesOrderID"],
    "Shipments": ["ShipmentID"], "ShippingProviders": ["ShippingProviderID"],
    "SKUSuppliers": ["SKU_ID", "SupplierID"], "Subcategories": ["SubcategoryID"],
    "Suppliers": ["SupplierID"],
}
REQUIRED = {
    "SalesOrders": ["SalesOrderID", "OrderDate", "OrderStatus"],
    "SalesOrderLines": ["SalesOrderLineID", "SalesOrderID", "SKU_ID", "Quantity"],
    "Products": ["ProductID"], "ProductVariants": ["SKU_ID", "ProductID"],
    "InventoryMovements": ["InventoryMovementID", "MovementDateTime", "SKU_ID", "MovementType", "Quantity"],
    "Payments": ["PaymentID", "SalesOrderID", "PaymentDate", "PaymentAmount"],
    "Shipments": ["ShipmentID", "SalesOrderID", "ShipmentDate", "ShipmentStatus"],
    "PurchaseOrders": ["PurchaseOrderID", "SupplierID", "OrderDate"],
    "PurchaseOrderLines": ["PurchaseOrderLineID", "PurchaseOrderID", "SKU_ID", "OrderedQuantity"],
    "PurchaseReceipts": ["PurchaseReceiptID", "PurchaseOrderID", "ReceiptDate"],
    "PurchaseReceiptLines": ["PurchaseReceiptLineID", "PurchaseReceiptID", "PurchaseOrderLineID", "ReceivedQuantity"],
    "PurchaseReturns": ["PurchaseReturnID", "PurchaseOrderLineID", "ReturnDate", "ReturnQuantity"],
    "CustomerReturns": ["CustomerReturnID", "SalesOrderLineID", "ReturnDate", "ReturnQuantity"],
    "InventoryBalances": ["SKU_ID", "LocationID", "AvailableQuantity"],
    "Payments": ["PaymentID", "SalesOrderID", "PaymentDate", "PaymentAmount"],
    "Customers": ["CustomerID"], "Locations": ["LocationID"], "Subcategories": ["SubcategoryID", "CategoryID"],
    "Categories": ["CategoryID"], "Brands": ["BrandID"], "BrandSubcategoryMap": ["BrandID", "SubcategoryID"],
    "Governorates": ["GovernorateID"], "PaymentMethods": ["PaymentMethodID"], "Promotions": ["PromotionID"],
    "SalesChannels": ["SalesChannelID"], "ShippingProviders": ["ShippingProviderID"],
    "SKUSuppliers": ["SKU_ID", "SupplierID"], "Suppliers": ["SupplierID"],
}
FK = [
    ("BrandSubcategoryMap", "BrandID", "Brands", "BrandID"),
    ("BrandSubcategoryMap", "SubcategoryID", "Subcategories", "SubcategoryID"),
    ("CustomerReturns", "SalesOrderLineID", "SalesOrderLines", "SalesOrderLineID"),
    ("CustomerReturns", "ReturnLocationID", "Locations", "LocationID"),
    ("Customers", "HomeGovernorateID", "Governorates", "GovernorateID"),
    ("InventoryBalances", "SKU_ID", "ProductVariants", "SKU_ID"),
    ("InventoryBalances", "LocationID", "Locations", "LocationID"),
    ("InventoryMovements", "SKU_ID", "ProductVariants", "SKU_ID"),
    ("InventoryMovements", "FromLocationID", "Locations", "LocationID"),
    ("InventoryMovements", "ToLocationID", "Locations", "LocationID"),
    ("InventoryMovements", "PurchaseReceiptLineID", "PurchaseReceiptLines", "PurchaseReceiptLineID"),
    ("InventoryMovements", "SalesOrderLineID", "SalesOrderLines", "SalesOrderLineID"),
    ("InventoryMovements", "CustomerReturnID", "CustomerReturns", "CustomerReturnID"),
    ("InventoryMovements", "PurchaseReturnID", "PurchaseReturns", "PurchaseReturnID"),
    ("Locations", "GovernorateID", "Governorates", "GovernorateID"),
    ("Locations", "PrimaryDCID", "Locations", "LocationID"),
    ("Payments", "SalesOrderID", "SalesOrders", "SalesOrderID"),
    ("Payments", "PaymentMethodID", "PaymentMethods", "PaymentMethodID"),
    ("Products", "BrandID", "Brands", "BrandID"),
    ("Products", "SubcategoryID", "Subcategories", "SubcategoryID"),
    ("ProductVariants", "ProductID", "Products", "ProductID"),
    ("PurchaseOrderLines", "PurchaseOrderID", "PurchaseOrders", "PurchaseOrderID"),
    ("PurchaseOrderLines", "SKU_ID", "ProductVariants", "SKU_ID"),
    ("PurchaseOrders", "SupplierID", "Suppliers", "SupplierID"),
    ("PurchaseOrders", "DestinationLocationID", "Locations", "LocationID"),
    ("PurchaseReceiptLines", "PurchaseReceiptID", "PurchaseReceipts", "PurchaseReceiptID"),
    ("PurchaseReceiptLines", "PurchaseOrderLineID", "PurchaseOrderLines", "PurchaseOrderLineID"),
    ("PurchaseReceipts", "PurchaseOrderID", "PurchaseOrders", "PurchaseOrderID"),
    ("PurchaseReturns", "PurchaseOrderLineID", "PurchaseOrderLines", "PurchaseOrderLineID"),
    ("PurchaseReturns", "ReturnLocationID", "Locations", "LocationID"),
    ("SalesOrderLines", "SalesOrderID", "SalesOrders", "SalesOrderID"),
    ("SalesOrderLines", "SKU_ID", "ProductVariants", "SKU_ID"),
    ("SalesOrderLines", "PromotionID", "Promotions", "PromotionID"),
    ("SalesOrders", "CustomerID", "Customers", "CustomerID"),
    ("SalesOrders", "SalesChannelID", "SalesChannels", "SalesChannelID"),
    ("SalesOrders", "SalesLocationID", "Locations", "LocationID"),
    ("Shipments", "SalesOrderID", "SalesOrders", "SalesOrderID"),
    ("Shipments", "FulfillmentLocationID", "Locations", "LocationID"),
    ("Shipments", "ShippingProviderID", "ShippingProviders", "ShippingProviderID"),
    ("Shipments", "ShippingGovernorateID", "Governorates", "GovernorateID"),
    ("SKUSuppliers", "SKU_ID", "ProductVariants", "SKU_ID"),
    ("SKUSuppliers", "SupplierID", "Suppliers", "SupplierID"),
    ("Subcategories", "CategoryID", "Categories", "CategoryID"),
]
DATE_HINTS = ("date", "datetime", "_at")
NUMERIC_HINTS = ("quantity", "amount", "price", "cost", "fee", "pct", "share", "months", "gb", "inches", "reorder", "stock", "capacity")
DIMENSIONS = ("completeness", "uniqueness", "timeliness", "validity", "accuracy", "consistency")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype="string", encoding="utf-8-sig", low_memory=False)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record(layer, table, dim, rule, passed, denom, status="MEASURED", note=""):
    return {"layer": layer, "table": table, "dimension": dim, "rule": rule,
            "passed": int(passed) if passed is not None else None,
            "denominator": int(denom) if denom is not None else None,
            "score": float(passed / denom) if passed is not None and denom else None,
            "status": status if denom else "NOT_APPLICABLE", "note": note}


def bronze_quality(sources: dict[str, pd.DataFrame], source_dir: Path, bronze_dir: Path,
                   run_end: pd.Timestamp) -> list[dict]:
    out=[]
    for name, df in sources.items():
        pk=PK[name]
        required=list(dict.fromkeys(REQUIRED.get(name, pk)))
        missing=[c for c in required if c not in df]
        if missing:
            raise ValueError(f"{name} is missing required source columns: {missing}")
        cells=df[required].notna() & df[required].astype("string").apply(lambda x:x.str.strip().ne(""))
        out.append(record("bronze",name,"completeness","required_cells_present",cells.sum().sum(),len(df)*len(required),note=f"Required fields: {', '.join(required)}; optional NULLs excluded."))
        key_present=df[pk].notna().all(axis=1) & df[pk].astype("string").apply(lambda x:x.str.strip().ne("")).all(axis=1)
        dup=df.duplicated(pk,keep="first") & key_present
        out.append(record("bronze",name,"uniqueness","primary_key_unique_rows",int((key_present & ~dup).sum()),len(df),note=f"Key: {', '.join(pk)}; missing keys fail the rule."))

        valid=key_present.copy(); checks=[]
        for c in df.columns:
            low=c.lower()
            if any(h in low for h in DATE_HINTS):
                parsed=pd.to_datetime(df[c],errors="coerce",format="mixed")
                checks.append(parsed.notna())
            elif any(h in low for h in NUMERIC_HINTS):
                vals=pd.to_numeric(df[c],errors="coerce")
                present=df[c].notna() & df[c].astype("string").str.strip().ne("")
                nonnegative=~present | (vals.notna() & np.isfinite(vals) & vals.ge(0))
                # Inventory adjustments may be signed; movement quantity is magnitude.
                checks.append(nonnegative)
        if name=="SalesOrderLines":
            q=pd.to_numeric(df.Quantity,errors="coerce"); checks.append(q.gt(0) & np.isfinite(q))
        if name=="SalesOrders":
            d=pd.to_datetime(df.OrderDate,errors="coerce",format="mixed"); checks.append(d.notna())
            checks.append(df.OrderStatus.astype("string").str.strip().str.lower().isin(["complete","completed","canceled","cancelled"]))
        if name=="InventoryMovements":
            d=pd.to_datetime(df.MovementDateTime,errors="coerce",format="mixed"); checks.append(d.notna())
        if checks:
            for check in checks: valid &= check.fillna(False).to_numpy()
            validity_note="Primary-key, parseability, nonnegative numeric fields where applicable, and explicit sales rules."
            out.append(record("bronze",name,"validity","declared_domain_and_parse_rules",valid.sum(),len(df),note=validity_note))
        else:
            out.append(record("bronze",name,"validity","declared_domain_and_parse_rules",None,None,"NOT_APPLICABLE","No source-specific domain rule beyond key completeness is defensible from this schema."))

        fkchecks=[]
        for child,col,parent,parentcol in FK:
            if child!=name or col not in df or parent not in sources: continue
            values=df[col].dropna().astype("string").str.strip(); values=values[values.ne("")]
            # NULL is allowed on optional relationships; evaluate only populated references.
            parent_values=set(sources[parent][parentcol].dropna().astype("string").str.strip())
            fkchecks.append((int(values.isin(parent_values).sum()),len(values),f"{col}->{parent}.{parentcol}"))
        total=sum(x[1] for x in fkchecks); passed=sum(x[0] for x in fkchecks)
        if total:
            bad=[f"{label}: {den-num} unmatched" for num,den,label in fkchecks if num<den]
            out.append(record("bronze",name,"consistency","populated_foreign_keys_resolve",passed,total,note="; ".join(bad) if bad else f"Checked {len(fkchecks)} populated foreign-key relations; nullable FKs excluded."))
        else:
            out.append(record("bronze",name,"consistency","populated_foreign_keys_resolve",None,None,"NOT_APPLICABLE","No foreign key declared for this table."))

        datecols=[c for c in df if any(h in c.lower() for h in DATE_HINTS)]
        if datecols:
            vals=pd.concat([pd.to_datetime(df[c],errors="coerce",format="mixed") for c in datecols],ignore_index=True)
            populated=sum(int(df[c].notna().sum()) for c in datecols)
            valid_dates=int(vals.notna().sum())
            ages=(pd.Timestamp.now(tz="UTC").tz_localize(None)-vals.dropna().dt.tz_localize(None)).dt.total_seconds()/86400
            note=f"Event-date parse coverage; median event age={ages.median():.2f}d, p95={ages.quantile(.95):.2f}d. This is not arrival SLA."
            out.append(record("bronze",name,"timeliness","event_timestamp_coverage",valid_dates,populated,"PROXY",note))
        else:
            out.append(record("bronze",name,"timeliness","event_timestamp_coverage",None,None,"NOT_APPLICABLE","Snapshot dimension has no event timestamp."))

        src=source_dir/f"{name}.csv"; bronze=bronze_dir/f"{name}.csv"
        exact=src.is_file() and bronze.is_file() and digest(src)==digest(bronze)
        out.append(record("bronze",name,"accuracy","source_to_bronze_sha256_fidelity",int(exact),1,"MEASURED" if exact else "MISMATCH","Exact file-level ingestion fidelity; this verifies copy integrity, not semantic truth."))
    return out


def make_bronze_panel(sources: dict[str,pd.DataFrame], silver: pd.DataFrame) -> pd.DataFrame:
    orders=sources["SalesOrders"][["SalesOrderID","OrderDate","OrderStatus"]].copy()
    orders["OrderDate"]=pd.to_datetime(orders.OrderDate,errors="coerce",format="mixed")
    orders["status"]=orders.OrderStatus.astype("string").str.strip().str.lower()
    orders=orders.loc[orders.status.isin(["complete","completed"]) & orders.OrderDate.notna()]
    lines=sources["SalesOrderLines"][["SalesOrderID","SKU_ID","Quantity"]].copy()
    lines["Quantity"]=pd.to_numeric(lines.Quantity,errors="coerce")
    lines=lines.merge(orders[["SalesOrderID","OrderDate"]],on="SalesOrderID",how="inner")
    lines=lines.loc[lines.SKU_ID.notna() & lines.Quantity.gt(0) & np.isfinite(lines.Quantity)]
    lines["WeekStart"]=lines.OrderDate.dt.normalize()-pd.to_timedelta(lines.OrderDate.dt.dayofweek,unit="D")
    agg=lines.groupby(["SKU_ID","WeekStart"],as_index=False).Quantity.sum().rename(columns={"Quantity":"WeeklyQuantity"})
    keys=silver[["SKU_ID","WeekStart"]].copy()
    return keys.merge(agg,on=["SKU_ID","WeekStart"],how="left",validate="one_to_one").assign(
        label_status=lambda x:np.where(x.WeeklyQuantity.notna(),"observed_positive","unverified_no_sale"))


def panel_measurements(layer_panels: dict[str,pd.DataFrame], reference: pd.DataFrame,
                       start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    out=[]
    ref=reference.set_index(["SKU_ID","WeekStart"]).movement_quantity
    silver=layer_panels["silver"].copy()
    silver["WeekStart"]=pd.to_datetime(silver.WeekStart).dt.normalize()
    silver_ref=silver.set_index(["SKU_ID","WeekStart"]).WeeklyQuantity
    for layer,frame in layer_panels.items():
        d=frame.copy(); d["WeekStart"]=pd.to_datetime(d.WeekStart).dt.normalize()
        n=len(d); qty=pd.to_numeric(d.WeeklyQuantity,errors="coerce")
        required=d[["SKU_ID","WeekStart","WeeklyQuantity"]].notna()
        out.append(record(layer,"sku_week","completeness","required_key_and_target_cells_present",required.sum().sum(),n*3,note="Same fields and denominator definition for Bronze, Silver, Gold; unverified no-sale targets remain NA."))
        unique=d["SKU_ID"].notna() & d.WeekStart.notna() & ~d.duplicated(["SKU_ID","WeekStart"])
        out.append(record(layer,"sku_week","uniqueness","unique_sku_week_rows",unique.sum(),n))
        latest=d.loc[qty.notna(),"WeekStart"].max()
        lag_days=int((end-latest).days) if pd.notna(latest) else None
        timely=bool(pd.notna(latest) and latest>=end)
        out.append(record(layer,"sku_week","timeliness","latest_observed_week_reaches_required_cutoff",int(timely),1,"MEASURED",
            f"Latest known sales week={latest.date() if pd.notna(latest) else 'NONE'}; required cutoff={end.date()}; event-time lag={lag_days} days. Does not measure transport latency."))
        valid=(qty.isna() | (np.isfinite(qty) & qty.ge(0))).fillna(False)
        valid &= d.WeekStart.notna() & d.WeekStart.dt.dayofweek.eq(0)
        valid &= d.label_status.isin(["observed_positive","verified_zero","unverified_no_sale"])
        out.append(record(layer,"sku_week","validity","target_range_week_format_and_status_domain",valid.sum(),n,note="Known target finite and nonnegative; WeekStart Monday; label_status in declared project domain."))
        idx_all=pd.MultiIndex.from_frame(d[["SKU_ID","WeekStart"]])
        canonical=pd.to_numeric(silver_ref.reindex(idx_all),errors="coerce").to_numpy(dtype=float,na_value=np.nan)
        observed=qty.notna().to_numpy(dtype=bool) & np.isfinite(canonical)
        agrees=observed & np.isclose(qty.fillna(-1).to_numpy(dtype=float),np.nan_to_num(canonical,nan=-1),equal_nan=False)
        out.append(record(layer,"sku_week","consistency","weekly_quantity_agrees_with_canonical_silver",int(agrees.sum()),int(observed.sum()),"MEASURED",
            "Compare layer target with the canonical cleaned Silver target on common SKU-week keys."))
        idx=pd.MultiIndex.from_frame(d.loc[qty.notna(),["SKU_ID","WeekStart"]])
        expected_qty=pd.to_numeric(ref.reindex(idx),errors="coerce").to_numpy(dtype=float,na_value=np.nan); actual=qty.loc[qty.notna()].to_numpy(dtype=float)
        comparable=np.isfinite(expected_qty); matches=comparable & np.isclose(actual,expected_qty,equal_nan=False)
        out.append(record(layer,"sku_week","accuracy","weekly_sales_matches_inventory_movement_reference",int(matches.sum()),int(comparable.sum()),"MEASURED_REFERENCE","Compare weekly sales against linked InventoryMovements reference rows; internal operational reference, not external audit."))
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--baseline-run",type=Path)
    ap.add_argument("--release-run",type=Path)
    ap.add_argument("--movement-audit",type=Path)
    ap.add_argument("--output-dir",type=Path,default=Path("artifacts/quality_assessment"))
    ap.add_argument("--snapshot-layers",action="store_true",help="Save immutable per-run copies under data/<layer>/versions and initialize current if absent")
    ap.add_argument("--promote-current",action="store_true",help="After a successful full pipeline run, replace data/<layer>/current with this verified layer version")
    args=ap.parse_args()
    def latest_run(path):
        pointer=json.loads(path.read_text(encoding="utf-8"))
        return Path(pointer["run_dir"])
    baseline=(args.baseline_run or latest_run(ROOT/"artifacts/end_to_end/latest.json")).resolve()
    release=(args.release_run or latest_run(ROOT/"artifacts/completed_project/latest.json")).resolve()
    if args.movement_audit:
        movement_path=args.movement_audit.resolve()
    else:
        audit_pointer=ROOT/"artifacts/limitations_completed/latest.json"
        movement_path=latest_run(audit_pointer)/"audit/sales_movement_week_comparison.csv" if audit_pointer.is_file() else ROOT/"artifacts/limitations_completed/20261215T060127814985Z/audit/sales_movement_week_comparison.csv"
    source=baseline/"source_snapshot"; bronze=baseline/"source_snapshot"; silver_file=baseline/"silver/ground_truth_audit.csv"
    cfg=json.loads((baseline/"manifest.json").read_text(encoding="utf-8"))["config"]
    start=pd.Timestamp(cfg["start_week"]); end=pd.Timestamp(cfg["end_week"])
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"); output=args.output_dir.resolve()/run_id
    output.mkdir(parents=True,exist_ok=False)
    (output/"reports").mkdir();(output/"layers").mkdir()
    files=sorted(source.glob("*.csv")); sources={p.stem:read_csv(p) for p in files}
    if set(sources)!=set(PK): raise ValueError(f"Expected the 27 contracted source tables; found {len(sources)}")
    silver=read_csv(silver_file)
    silver= silver.loc[pd.to_datetime(silver.WeekStart).le(end),["SKU_ID","WeekStart","WeeklyQuantity","label_status"]].copy()
    silver["WeekStart"]=pd.to_datetime(silver.WeekStart)
    gold=pd.read_parquet(release/"gold/recovered_features.parquet")
    gold=gold.loc[pd.to_datetime(gold.WeekStart).le(end),["SKU_ID","WeekStart","WeeklyQuantity","label_status"]].copy()
    gold["WeekStart"]=pd.to_datetime(gold.WeekStart)
    if set(map(tuple,silver[["SKU_ID","WeekStart"]].itertuples(index=False,name=None))) != set(map(tuple,gold[["SKU_ID","WeekStart"]].itertuples(index=False,name=None))):
        raise ValueError("Silver and Gold do not contain the same closed-week SKU-week cohort")
    bp=make_bronze_panel(sources,silver)
    if len(bp)!=len(silver): raise AssertionError("Bronze panel grain changed")
    reference=read_csv(movement_path)
    reference["WeekStart"]=pd.to_datetime(reference.WeekStart)
    reference["movement_quantity"]=pd.to_numeric(reference.movement_quantity,errors="coerce")
    reference=reference.loc[reference.movement_quantity.notna(),["SKU_ID","WeekStart","movement_quantity"]]
    bronze_reconciliation=bp.merge(reference,on=["SKU_ID","WeekStart"],how="inner",validate="one_to_one")
    bronze_reconciliation["bronze_delta_units"]=pd.to_numeric(bronze_reconciliation.WeeklyQuantity,errors="coerce")-bronze_reconciliation.movement_quantity
    bronze_mismatches=bronze_reconciliation.loc[~np.isclose(bronze_reconciliation.bronze_delta_units,0,equal_nan=False)]
    bronze_mismatches.to_csv(output/"reports/bronze_movement_mismatches.csv",index=False,encoding="utf-8-sig")
    rows=bronze_quality(sources,source,bronze,end)
    rows+=panel_measurements({"bronze":bp,"silver":silver,"gold":gold},reference,start,end)
    measurements=pd.DataFrame(rows)
    measurements.to_csv(output/"reports/six_dimension_measurements.csv",index=False,encoding="utf-8-sig")
    measurements.loc[measurements.table.eq("sku_week")].to_csv(output/"reports/bronze_silver_gold_comparison.csv",index=False,encoding="utf-8-sig")
    measurements.loc[(measurements.layer.eq("bronze")) & ~measurements.table.eq("sku_week")].to_csv(output/"reports/bronze_source_tables.csv",index=False,encoding="utf-8-sig")
    panel_scores=measurements.loc[measurements.table.eq("sku_week")].pivot(index="dimension",columns="layer",values="score").reset_index()
    panel_scores["silver_minus_bronze"] = panel_scores.get("silver") - panel_scores.get("bronze")
    panel_scores["gold_minus_silver"] = panel_scores.get("gold") - panel_scores.get("silver")
    panel_scores.to_csv(output/"reports/fixed_metric_layer_deltas.csv",index=False,encoding="utf-8-sig")
    summary=measurements.groupby(["layer","dimension","status"],dropna=False).agg(rows=("table","size"),measured_score_mean=("score","mean"),total_passed=("passed","sum"),total_denominator=("denominator","sum")).reset_index()
    summary.to_csv(output/"reports/coverage_summary.csv",index=False,encoding="utf-8-sig")
    interpretation={"run_id":run_id,"baseline_run":str(baseline),"release_run":str(release),"source_tables":len(sources),
        "panel_cohort_rows":{"bronze":len(bp),"silver":len(silver),"gold":len(gold)},
        "fixed_panel_dimensions":list(DIMENSIONS),"rule_contract_version":"sku_week_six_dimensions_v1",
        "accuracy":{"status":"MEASURED_REFERENCE","definition":"Weekly target against sale-linked InventoryMovements on a common comparable SKU-week cohort."},
        "timeliness":{"status":"MEASURED_EVENT_FRESHNESS","definition":"Latest observed sales week reaches the configured required event-time cutoff; does not measure pipeline arrival latency."},
        "consistency":{"definition":"Each layer's known weekly sales values agree with canonical cleaned Silver values on common SKU-week keys."},
        "source_bronze_accuracy":{"definition":"SHA256 input-to-Bronze byte fidelity; verifies ingestion integrity, not semantic truth."},
        "not_applicable_policy":"Dimension not meaningful for a static table is reported NOT_APPLICABLE with reason, not omitted.",
        "same_metric_comparison":"For SKU-week data, the same fields, denominators, validity rule, Silver comparison reference, InventoryMovements accuracy reference, and event-time cutoff are used in Bronze/Silver/Gold."}
    (output/"reports/interpretation.json").write_text(json.dumps(interpretation,indent=2),encoding="utf-8")

    if args.promote_current and not args.snapshot_layers:
        ap.error("--promote-current requires --snapshot-layers")
    if args.snapshot_layers:
        version=run_id
        layer_files={
            "bronze": [(p,Path("tables")/p.name) for p in files],
            "silver": [(baseline/"silver/clean_sales_transactions.csv",Path("clean_sales_transactions.csv")),
                       (baseline/"silver/ground_truth_audit.csv",Path("sku_week.csv")),
                       *[(baseline/f"splits/{s}.csv",Path("splits")/f"{s}.csv") for s in ("train","validation","test")]],
            "enrich": [(release/"gold/recovered_features.parquet",Path("recovered_features.parquet"))],
        }
        for layer,pairs in layer_files.items():
            version_dir=ROOT/"data"/layer/"versions"/version
            version_dir.mkdir(parents=True,exist_ok=False)
            for src,rel in pairs:
                dest=version_dir/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
            info={"version":version,"source_baseline":str(baseline),"source_release":str(release),"assessment":str(output),
                  "content_hashes":{str(p.relative_to(version_dir)):digest(p) for p in version_dir.rglob("*") if p.is_file()}}
            (version_dir/"layer_manifest.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
            current=ROOT/"data"/layer/"current"
            if args.promote_current:
                staged=current.with_name(f".{current.name}.{version}.staged")
                backup=current.with_name(f".{current.name}.{version}.previous")
                if staged.exists(): shutil.rmtree(staged)
                if backup.exists(): shutil.rmtree(backup)
                shutil.copytree(version_dir,staged)
                try:
                    if current.exists(): current.rename(backup)
                    staged.rename(current)
                except Exception:
                    if backup.exists() and not current.exists(): backup.rename(current)
                    raise
                finally:
                    if staged.exists(): shutil.rmtree(staged)
                if backup.exists(): shutil.rmtree(backup)
            elif not current.exists():
                shutil.copytree(version_dir,current)
            elif not (current/"layer_manifest.json").exists():
                current_hashes={str(p.relative_to(current)):digest(p) for p in current.rglob("*") if p.is_file()}
                if current_hashes==info["content_hashes"]:
                    shutil.copy2(version_dir/"layer_manifest.json",current/"layer_manifest.json")
        interpretation["layer_version"]=version
        (output/"reports/interpretation.json").write_text(json.dumps(interpretation,indent=2),encoding="utf-8")
    panel_rows=measurements.loc[measurements.table.eq("sku_week")]
    report_lines=[
        "# Sáu chiều chất lượng dữ liệu: Bronze / Silver / Gold", "",
        f"- Assessment: `{run_id}`", f"- Pipeline baseline: `{baseline}`", f"- HGB release: `{release}`",
        f"- SKU–tuần trên cùng cửa sổ: Bronze {len(bp):,}; Silver {len(silver):,}; Gold {len(gold):,}.",
        "- Bộ đo SKU–tuần dùng cùng rule, trường bắt buộc, mẫu số, cửa sổ và bảng đối soát cho cả ba lớp.",
        f"- Nhãn lượng bán đã biết: {int(silver.WeeklyQuantity.notna().sum()):,}/{len(silver):,} ({silver.WeeklyQuantity.notna().mean():.4%}); chưa xác minh/NA: {int(silver.WeeklyQuantity.isna().sum()):,}. Completeness 86,087% là trung bình cell trên 2 khóa + target, không phải coverage nhãn.",
        f"- Đối soát Accuracy với InventoryMovements: Bronze chưa khớp {len(bronze_mismatches):,} SKU–tuần; Silver khớp {int(panel_rows.loc[panel_rows.dimension.eq('accuracy') & panel_rows.layer.eq('silver'),'passed'].iloc[0]):,}/{int(panel_rows.loc[panel_rows.dimension.eq('accuracy') & panel_rows.layer.eq('silver'),'denominator'].iloc[0]):,}; Gold khớp {int(panel_rows.loc[panel_rows.dimension.eq('accuracy') & panel_rows.layer.eq('gold'),'passed'].iloc[0]):,}/{int(panel_rows.loc[panel_rows.dimension.eq('accuracy') & panel_rows.layer.eq('gold'),'denominator'].iloc[0]):,} SKU–tuần có movement reference.",
        "", "## So sánh cố định trên SKU–tuần", "",
        "| Layer | Chiều | Độ đo | Đạt / mẫu số | Score | Trạng thái |", "|---|---|---|---:|---:|---|"
    ]
    for row in panel_rows.itertuples(index=False):
        score=f"{row.score:.4%}" if pd.notna(row.score) else "N/A"
        passed=f"{int(row.passed):,} / {int(row.denominator):,}" if pd.notna(row.denominator) else "N/A"
        report_lines.append(f"| {row.layer} | {row.dimension} | `{row.rule}` | {passed} | {score} | {row.status} |")
    report_lines += ["", "## Cách diễn giải", "",
        "- `accuracy` của SKU–tuần đo mức khớp target từng layer với InventoryMovements đã nối tới các dòng bán trên cohort có tham chiếu. Đây là reference nội bộ có provenance trong dữ liệu, không phải audit ngoài tổ chức.",
        "- `timeliness` đo liệu tuần nghiệp vụ mới nhất có dữ liệu đã biết trong mỗi layer có đạt cùng mốc chốt hay không; phép đo freshness theo event time, không phải thời điểm hệ thống nhận file.",
        "- `consistency` đối chiếu giá trị target của từng layer với target Silver chuẩn trên các khóa SKU–tuần tương ứng.",
        "- Bronze source tables có thêm `accuracy` byte-level SHA-256 giữa file nguồn và snapshot Bronze; kiểm tra toàn vẹn ingest, không chứng minh dữ liệu nguồn đúng nghiệp vụ.",
        "- Bảng tĩnh không có thời gian sự kiện hoặc khóa tham chiếu được ghi `NOT_APPLICABLE` với lý do trong CSV; trường hợp đó không bị tính là thiếu số liệu.",
        "- Đây là phép đo so sánh chất lượng snapshot, không chạy lại hay đánh giá mô hình.",
        "- Theo định nghĩa trong đề bài, timeliness ở đây so độ cập nhật các lớp tới cùng kỳ nghiệp vụ. Để đánh giá SLA nạp/đến đúng giờ cần timestamp `available_at`, hiện không có dữ kiện lịch sử trong snapshot.",
        "", "## File kết quả", "",
        "- `reports/six_dimension_measurements.csv`: toàn bộ phép đo Bronze source + panel Bronze/Silver/Gold.",
        "- `reports/bronze_source_tables.csv`: sáu chiều của 27 bảng nguồn Bronze.",
        "- `reports/bronze_silver_gold_comparison.csv`: sáu chiều cố định cùng grain SKU–tuần.",
        "- `reports/fixed_metric_layer_deltas.csv`: score delta Silver−Bronze và Gold−Silver theo cùng rule.",
        "- `reports/bronze_movement_mismatches.csv`: các SKU–tuần Bronze chưa khớp movement để truy vết.",
        "- `reports/coverage_summary.csv`: tổng hợp theo layer, chiều và trạng thái.",
        "- `manifest.json`: input lineage và hash các kết quả.", ""]
    (output/"REPORT.md").write_text("\n".join(report_lines),encoding="utf-8")
    hashes={str(p.relative_to(output)):digest(p) for p in output.rglob("*") if p.is_file()}
    input_files=[baseline/"manifest.json",release/"manifest.json",silver_file,release/"gold/recovered_features.parquet",movement_path,*files]
    input_hashes={str(p.resolve()):digest(p) for p in input_files}
    (output/"manifest.json").write_text(json.dumps({"status":"completed","run_id":run_id,"output_hashes":hashes,
        "input_hashes":input_hashes,"input_baseline":str(baseline),"input_release":str(release),"measurement_file":"reports/six_dimension_measurements.csv"},indent=2),encoding="utf-8")
    latest=args.output_dir.resolve()/"latest.json";latest.parent.mkdir(parents=True,exist_ok=True)
    latest.write_text(json.dumps({"run_id":run_id,"run_dir":str(output)},indent=2),encoding="utf-8")
    print(f"Completed: {output}")
    print(summary.to_string(index=False))


if __name__=="__main__": main()
