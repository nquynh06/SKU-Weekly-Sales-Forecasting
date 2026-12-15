"""Substantive temporal, leakage, cohort and persistence contracts."""
import json

import numpy as np
import pandas as pd
import pytest

from src.workflow.enrichment import Enricher
from src.workflow.features import HISTORY, KEYS, RAW, build_features
from src.workflow.io import Lake
from src.workflow.modeling import evaluate, metrics
from src.workflow.monitoring import psi
from src.workflow.pipeline import source_profile
from src.workflow.quality import acc_tempo, weekly_dimension_quality
from src.workflow.serving import history_from_transactions, predict_next


def panel():
    weeks = pd.date_range("2025-01-06", periods=24, freq="W-MON")
    rng = np.random.default_rng(317)
    frame = pd.DataFrame({"SKU_ID": np.repeat(["001", "002"], len(weeks)),
        "WeekStart": list(weeks) * 2, "WeeklyQuantity": rng.integers(0, 30, len(weeks) * 2).astype(float)})
    frame["label_status"] = np.where(frame.WeeklyQuantity.gt(0), "observed_positive", "verified_zero")
    return frame


def test_target_and_future_perturbation_cannot_change_features():
    original = panel()
    week = original.WeekStart.unique()[17]
    changed = original.copy()
    changed.loc[changed.WeekStart.ge(week), "WeeklyQuantity"] += 10000
    a = build_features(original, "2025-03-10", "2025-04-14")
    b = build_features(changed, "2025-03-10", "2025-04-14")
    mask = a.WeekStart.le(week)
    pd.testing.assert_frame_equal(a.loc[mask, RAW + HISTORY + ["MA4", "eligible"]], b.loc[mask, RAW + HISTORY + ["MA4", "eligible"]])


def test_unknown_calendar_week_stays_unknown_not_skipped():
    data = panel()
    data.loc[2, "WeeklyQuantity"] = np.nan
    frame = build_features(data, "2025-03-10", "2025-04-14")
    assert pd.isna(frame.loc[3, "lag_1"])
    assert pd.isna(frame.loc[4, "MA4"])
    assert frame.loc[3, "lag_2"] == data.loc[1, "WeeklyQuantity"]
    with pytest.raises(ValueError, match="Calendar gaps"):
        build_features(data.drop(index=2), "2025-03-10", "2025-04-14")


def test_enrichment_frozen_transform_and_original_index():
    features = build_features(panel(), "2025-03-10", "2025-04-14")
    train = features.loc[features.split.eq("train") & features.eligible]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        enricher = Enricher(candidates=[2, 3]).fit(train)
        centers = enricher.cluster.cluster_centers_.copy()
        transformed = enricher.transform(features)
        changed = features.copy()
        changed.loc[changed.split.eq("test"), HISTORY] = 1e6
        enricher.transform(changed)
    np.testing.assert_array_equal(centers, enricher.cluster.cluster_centers_)
    assert len(transformed) == len(features)
    assert not transformed[enricher.columns[-2:]].isna().any().any()


def test_common_cohort_excludes_missing_predictions_for_all_models():
    data = pd.DataFrame({"split": ["test"] * 4, "WeeklyQuantity": [1, 4, np.nan, 0],
        "A": [1, 3, 50, 2], "B": [np.nan, 4, 5, 0]})
    scored = pd.DataFrame(evaluate(data, ["A", "B"], "test"))
    common = scored.loc[scored.cohort.eq("common")]
    assert set(common.n) == {2}
    assert common.loc[common.model.eq("A"), "mae"].iloc[0] == 1.5
    assert metrics([0, 0], [1, 2])["wape_pct"] is None


def test_delta_roundtrip_versions_and_leading_zero_ids(tmp_path):
    lake = Lake(tmp_path)
    data = panel()
    lake.write("silver", "panel", data)
    first = lake.read("silver", "panel")
    assert first.SKU_ID.iloc[0] == "001"
    lake.write("silver", "panel", data.iloc[:3])
    from deltalake import DeltaTable
    assert DeltaTable(str(tmp_path / "silver/panel"), version=0).count() == len(data)
    assert len(lake.read("silver", "panel")) == 3


def test_psi_includes_out_of_reference_range_and_constant_reference():
    assert psi(np.arange(100), np.arange(100)) == pytest.approx(0)
    assert psi(np.zeros(100), np.full(100, 1000)) > .25
    assert psi([], [1, 2]) is None


def test_original_acctempo_perfect_evidence_and_invalid_committee():
    rows = []
    for model in ("a", "b"):
        for phase in (1, 2):
            rows.append({"variant": "v", "model": model, "phase": phase,
                **{k: 1. for k in ["macro_f1", "balanced_accuracy", "mcc", "kappa", "s_nan", "s_maj_jsd", "s_ent", "s_drift", "s_eff", "s_leak"]}})
    data = pd.DataFrame(rows)
    m3, m2, m1 = acc_tempo(data)
    assert m1.AccTEMPO_M1.iloc[0] == pytest.approx(1)
    data.loc[0, "s_leak"] = 0
    assert acc_tempo(data)[0].AccTEMPO_M3.iloc[0] == 0
    with pytest.raises(ValueError, match="complete"):
        acc_tempo(data.iloc[:-1])


def test_weekly_quality_dimensions_preserve_unknowns_and_mark_proxies():
    week = pd.Timestamp("2025-01-06")
    data = pd.DataFrame({
        "SKU_ID": ["001", "002", "001"],
        "WeekStart": [week, week, week],
        "WeeklyQuantity": [np.nan, 5.0, np.nan],
        "label_status": ["unverified_no_sale", "observed_positive", "unverified_no_sale"],
    })
    source = data.loc[data.WeeklyQuantity.gt(0), ["SKU_ID", "WeekStart", "WeeklyQuantity"]]
    source = source.rename(columns={"WeeklyQuantity": "Quantity"})

    report = weekly_dimension_quality(data, "silver", source)
    same_week = report.loc[report.WeekStart.eq(week)].set_index("dimension")

    assert same_week.loc["completeness", "score"] == 1
    assert same_week.loc["uniqueness", "score"] == pytest.approx(2 / 3)
    assert same_week.loc["accuracy", "status"] == "PROXY"
    assert same_week.loc["accuracy", "score"] == 1
    assert same_week.loc["timeliness", "status"] == "UNAVAILABLE"
    assert pd.isna(same_week.loc["timeliness", "score"])


def test_source_profile_describes_fields_without_claiming_unverified_units():
    fields = source_profile(pd.DataFrame({
        "SalesOrderLineID": ["line-1"],
        "Quantity": [2],
        "SupplierReference": ["ref"],
    }), "SalesOrderLines")
    descriptions = {field["column"]: field for field in fields}
    movement_quantity = source_profile(pd.DataFrame({"Quantity": [2]}), "InventoryMovements")[0]

    assert "transaction grain" in descriptions["SalesOrderLineID"]["description"]
    assert "strictly positive" in descriptions["Quantity"]["description"]
    assert "sales order lines" in descriptions["SupplierReference"]["description"]
    assert "Source SalesOrderLines attribute" not in descriptions["SupplierReference"]["description"]
    assert "not assumed to be sales" in movement_quantity["description"]
    assert movement_quantity["unit"] == "source units, unverified"


def test_saved_inference_equals_offline_next_week_features():
    from sklearn.dummy import DummyRegressor
    from threadpoolctl import threadpool_limits
    data = panel()
    features = build_features(data, "2025-03-10", "2025-04-14")
    train = features.loc[features.split.eq("train") & features.eligible]
    with threadpool_limits(limits=1):
        enricher = Enricher(candidates=[2]).fit(train)
        enriched = enricher.transform(features)
        columns = RAW + enricher.columns
        model = DummyRegressor(strategy="mean").fit(enriched[columns], enriched.WeeklyQuantity)
        bundle = {"model": model, "features": columns, "enricher": enricher, "name": "dummy",
            "fit_through": "2025-04-14", "config": {}}
        pred = predict_next(data, bundle)
    assert len(pred) == 2
    assert pred.WeekStart.min() == data.WeekStart.max() + pd.Timedelta(weeks=1)
    np.testing.assert_allclose(pred.prediction, data.WeeklyQuantity.mean())
    with pytest.raises(ValueError, match="later"):
        predict_next(data.loc[data.WeekStart.le(pd.Timestamp("2025-03-10"))], bundle)


def test_transaction_demo_uses_same_completed_sales_and_unknown_week_rules():
    orders = pd.DataFrame({"SalesOrderID": ["01", "02", "03", "01"],
        "OrderDate": ["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-06"],
        "OrderStatus": ["Complete", "Cancelled", "Completed", "Complete"]})
    lines = pd.DataFrame({"SalesOrderLineID": ["a", "b", "c"], "SalesOrderID": ["01", "02", "03"],
        "SKU_ID": ["001"] * 3, "Quantity": [2, 99, 4]})
    history, excluded, report = history_from_transactions(orders, lines, start_week="2025-01-06", end_week="2025-01-20", sku_universe=["001", "002"])
    a = history.loc[history.SKU_ID.eq("001")]
    assert a.WeeklyQuantity.iloc[0] == 2
    assert pd.isna(a.WeeklyQuantity.iloc[1])
    assert a.WeeklyQuantity.iloc[2] == 4
    assert history.loc[history.SKU_ID.eq("002"), "WeeklyQuantity"].isna().all()
    assert len(excluded) == 1
    assert report.loc[report.metric.eq("orders_exact_duplicates_removed"), "value"].iloc[0] == 1


def test_online_and_offline_feature_values_match_exactly():
    from threadpoolctl import threadpool_limits
    class Recorder:
        def predict(self, values):
            self.values = values.copy()
            return np.zeros(len(values))
    history = panel()
    frame = build_features(history, "2025-03-10", "2025-04-14")
    train = frame.loc[frame.split.eq("train") & frame.eligible]
    with threadpool_limits(limits=1):
        enricher = Enricher(candidates=[2]).fit(train)
        columns = RAW + enricher.columns
        predictor = Recorder()
        bundle = {"model": predictor, "features": columns, "enricher": enricher, "name": "recorder", "fit_through": "2025-04-14"}
        output = predict_next(history, bundle)
        next_rows = history.groupby("SKU_ID", as_index=False).tail(1).copy()
        next_rows.WeekStart += pd.Timedelta(weeks=1)
        next_rows.WeeklyQuantity = np.nan
        offline = build_features(pd.concat([history, next_rows]), "2025-03-10", "2025-04-14")
        offline = enricher.transform(offline)
    expected = offline.loc[offline.WeekStart.eq(output.WeekStart.max()), columns]
    pd.testing.assert_frame_equal(predictor.values.reset_index(drop=True), expected.reset_index(drop=True))
