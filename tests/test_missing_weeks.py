"""Temporal and label-integrity contracts for missing-week research experiments."""
import json

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src.workflow.features import KEYS, TARGET
from src.workflow.intermittent import OccurrenceSize, intermittent_forecast
from src.workflow.recovery import CausalRecovery, make_mask, repair_history, REPAIRED
from src.workflow.research_features import GAP, PEER, build_context, inventory_ledger


def fixture():
    weeks = pd.date_range("2025-01-06", periods=30, freq="W-MON")
    rows = pd.DataFrame({"SKU_ID": np.repeat(["001", "002", "003", "004"], len(weeks)),
                         "WeekStart": list(weeks) * 4})
    rows[TARGET] = np.tile(np.arange(len(weeks), dtype=float) % 7 + 1, 4)
    rows.loc[[2, 3, 8, 35, 68], TARGET] = np.nan
    rows["label_status"] = np.where(rows[TARGET].notna(), "observed_positive", "unverified_no_sale")
    meta = pd.DataFrame({"SKU_ID": ["001", "002", "003", "004"], "CategoryID": ["c"] * 4,
                         "BrandID": ["a", "a", "b", "b"], "SubcategoryID": ["s"] * 4})
    inventory = rows[KEYS].copy()
    from src.workflow.research_features import INVENTORY
    for name in INVENTORY:
        inventory[name] = 1.
    config = {"train_end": "2025-04-14", "validation_end": "2025-05-26", "seed": 317, "threads": 1,
              "recovery_hgb": {"max_iter": 5, "max_leaf_nodes": 5, "min_samples_leaf": 3},
              "prefix_warmup_weeks": 4, "prefix_block_weeks": 4,
              "point_mask_rate": .2, "block_length": 4, "masked_sku_fraction": .5}
    return rows, meta, inventory, config


def test_gap_and_peer_features_do_not_see_current_or_future_labels():
    panel, meta, inv, cfg = fixture()
    cutoff = panel.WeekStart.unique()[20]
    changed = panel.copy()
    changed.loc[changed.WeekStart.ge(cutoff), TARGET] = 1e5
    a = build_context(panel, cfg, meta, inv)
    b = build_context(changed, cfg, meta, inv)
    mask = a.WeekStart.le(cutoff)
    pd.testing.assert_frame_equal(a.loc[mask, GAP + PEER], b.loc[mask, GAP + PEER])


def test_gap_counts_distinguish_missing_from_zero_and_first_observation():
    panel, meta, inv, cfg = fixture()
    panel.loc[1, TARGET] = 0
    frame = build_context(panel, cfg, meta, inv)
    sku = frame.loc[frame.SKU_ID.eq("001")].reset_index(drop=True)
    assert sku.loc[2, "weeks_since_observed"] == 1
    assert sku.loc[2, "weeks_since_positive"] == 2
    assert sku.loc[4, "missing_streak"] == 2
    assert sku.loc[2, "last_observed_size"] == 0
    assert sku.loc[0, "has_prior_observed"] == 0
    assert sku.loc[2, "known_zero_fraction_13"] == .5


@pytest.mark.parametrize("pattern", ["points", "blocks", "censored"])
def test_masks_only_touch_known_requested_split_and_are_reproducible(pattern):
    panel, meta, inv, cfg = fixture()
    frame = build_context(panel, cfg, meta, inv)
    a = make_mask(frame, "validation", cfg, pattern, 317)
    b = make_mask(frame, "validation", cfg, pattern, 317)
    pd.testing.assert_series_equal(a, b)
    assert a.any()
    assert frame.loc[a, "split"].eq("validation").all()
    assert frame.loc[a, TARGET].notna().all()


def test_recovery_rejects_in_sample_predictions():
    panel, meta, inv, cfg = fixture()
    frame = build_context(panel, cfg, meta, inv)
    train = frame.loc[frame.split.eq("train")]
    with threadpool_limits(limits=1):
        fitted = CausalRecovery(cfg).fit(train)
        with pytest.raises(ValueError, match="after"):
            fitted.predict(train, "hgb")
        pred = fitted.predict(frame.loc[frame.split.eq("test")], "hgb")
    assert np.isfinite(pred).all()


def test_forward_repair_keeps_targets_and_cannot_use_later_training_labels(tmp_path):
    panel, meta, inv, cfg = fixture()
    cutoff = panel.WeekStart.unique()[10]
    changed = panel.copy()
    changed.loc[changed.WeekStart.ge(cutoff) & changed[TARGET].notna(), TARGET] += 100
    a = build_context(panel, cfg, meta, inv)
    b = build_context(changed, cfg, meta, inv)
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(); second.mkdir()
    with threadpool_limits(limits=1):
        repaired, _ = repair_history(a, "hgb", cfg, first)
        other, _ = repair_history(b, "hgb", cfg, second)
    pd.testing.assert_series_equal(repaired[TARGET], a[TARGET])
    mask = a.WeekStart.le(cutoff)
    pd.testing.assert_frame_equal(repaired.loc[mask, REPAIRED], other.loc[mask, REPAIRED])
    folds = json.loads((first / "forward_crossfit_folds.json").read_text())
    assert all(not f["fit_through"] or pd.Timestamp(f["fit_through"]) < pd.Timestamp(f["start"]) for f in folds)


def test_tsb_updates_zero_but_skips_unknown_and_uses_previous_state():
    np.testing.assert_allclose(intermittent_forecast([10, np.nan, 0, 0], "TSB", .1)[1:], [10, 10, 9])
    assert np.isnan(intermittent_forecast([0, 0, np.nan], "Croston")).all()
    pred = intermittent_forecast([5, 0, 0, 10], "SBA", .2)
    assert pred[-1] == pytest.approx(4.5)


def test_intermittent_future_perturbation_preserves_past_forecasts():
    for method in ("Croston", "SBA", "TSB"):
        a = intermittent_forecast([5, 0, np.nan, 4, 0, 3], method)
        b = intermittent_forecast([5, 0, np.nan, 400, 500, 600], method)
        np.testing.assert_allclose(a[:4], b[:4], equal_nan=True)


def test_occurrence_size_refuses_positive_only_and_multiplies_components():
    x = pd.DataFrame({"lag": np.tile([0, 1, 2, 3], 20)})
    y = np.tile([0., 1., 0., 4.], 20)
    with pytest.raises(ValueError, match="zero"):
        OccurrenceSize().fit(x, np.ones(len(x)))
    with threadpool_limits(limits=1):
        model = OccurrenceSize({"max_iter": 10, "min_samples_leaf": 3}).fit(x, y)
        p, size = model.predict_components(x)
        np.testing.assert_allclose(model.predict(x), p * size)
    assert ((p >= 0) & (p <= 1)).all()


def test_inventory_ledger_direction_and_prior_week_alignment(tmp_path):
    rows = [
        ["1", "2025-01-01", "001", "Opening Balance", 10, None, "L1", None, "Available"],
        ["2", "2025-01-07", "001", "Sale", 4, "L1", None, "Available", None],
        ["3", "2025-01-08", "001", "Internal Transfer", 2, "L1", "L2", "Available", "Available"],
        ["4", "2025-01-14", "001", "Purchase Receipt", 2, None, "L1", None, "Available"],
    ]
    columns = ["InventoryMovementID", "MovementDateTime", "SKU_ID", "MovementType", "Quantity", "FromLocationID", "ToLocationID", "FromCondition", "ToCondition"]
    pd.DataFrame(rows, columns=columns).to_csv(tmp_path / "InventoryMovements.csv", index=False)
    pd.DataFrame({"SKU_ID": ["001"], "AvailableQuantity": [8]}).to_csv(tmp_path / "InventoryBalances.csv", index=False)
    panel = pd.DataFrame({"SKU_ID": ["001"] * 3, "WeekStart": pd.date_range("2025-01-06", periods=3, freq="W-MON")})
    result, audit = inventory_ledger(tmp_path, panel, tmp_path)
    prior = result.loc[result.WeekStart.eq(pd.Timestamp("2025-01-13"))].iloc[0]
    assert prior.ledger_available_end_1 == 6
    assert prior.ledger_sales_1 == 4
    assert audit["reconciled_skus"] == 1
    assert audit["historical_stockout_labels_verified"] is False
