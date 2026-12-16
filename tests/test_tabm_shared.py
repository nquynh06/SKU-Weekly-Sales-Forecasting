"""Actual official-network training, serialization, shared input and NA contracts."""
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.workflow.contracts import check_input_contract, shared_input_contract
from src.workflow.features import RAW, build_features
from src.workflow.four_models import case_comparison
from src.workflow.tabm_adapter import OfficialTabMRegressor


PARAMS = {"k": 4, "width": 16, "blocks": 1, "dropout": 0., "lr": .01,
          "weight_decay": .001, "batch_size": 32, "max_epochs": 3, "patience": 2,
          "target": "log1p", "loss": "smooth_l1"}


def shared_frame():
    weeks = pd.date_range("2025-01-06", periods=20, freq="W-MON")
    panel = pd.DataFrame({"SKU_ID": np.repeat(["001", "002", "003"], len(weeks)),
                          "WeekStart": list(weeks) * 3,
                          "WeeklyQuantity": np.tile(np.arange(20) % 6, 3).astype(float)})
    panel.loc[[3, 24, 46], "WeeklyQuantity"] = np.nan
    panel["label_status"] = np.select([panel.WeeklyQuantity.gt(0), panel.WeeklyQuantity.eq(0)],
                                      ["observed_positive", "verified_zero"], default="unverified_no_sale")
    return build_features(panel, "2025-03-10", "2025-04-07")


def test_contract_all_models_share_keys_labels_features_and_detect_tampering(tmp_path):
    frame = shared_frame()
    before = frame.WeeklyQuantity.copy()
    contract = shared_input_contract(frame, {"RAW": RAW}, tmp_path / "contract.json")
    assert check_input_contract(contract)
    pd.testing.assert_series_equal(before, frame.WeeklyQuantity)
    damaged = copy.deepcopy(contract)
    damaged["variants"]["RAW"]["splits"]["test"]["TabM"]["keys_sha256"] = "different"
    with pytest.raises(AssertionError, match="Different"):
        check_input_contract(damaged)


def test_official_tabm_fits_shared_rows_train_only_and_reloads_identically(tmp_path):
    frame = shared_frame()
    fit = frame.split.eq("train") & frame.eligible & frame.WeeklyQuantity.notna()
    val = frame.split.eq("validation") & frame.eligible & frame.WeeklyQuantity.notna()
    test = frame.loc[frame.split.eq("test") & frame.eligible, RAW]
    train, y = frame.loc[fit, RAW], frame.loc[fit, "WeeklyQuantity"]
    model = OfficialTabMRegressor(PARAMS, threads=1, predict_batch_size=7)
    model.fit(train, y, validation_frame=frame.loc[val, RAW], validation_y=frame.loc[val, "WeeklyQuantity"])
    assert model.fit_rows_ == int(fit.sum())
    assert model.target_mean_ == pytest.approx(np.log1p(y).mean())
    median = model.preprocessor_.steps[0][1].statistics_
    np.testing.assert_allclose(median, np.nanmedian(train, axis=0), equal_nan=True)
    p, spread = model.predict_with_std(test)
    assert np.isfinite(p).all() and (p >= 0).all() and np.isfinite(spread).all()
    assert model.tabm_version_ == "0.0.3"
    assert 1 <= model.best_epoch_ <= PARAMS["max_epochs"]
    path = tmp_path / "official.joblib"
    joblib.dump(model, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(p, loaded.predict(test), atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="feature names"):
        loaded.predict(test[list(reversed(RAW))])
    np.testing.assert_array_equal(median, loaded.preprocessor_.steps[0][1].statistics_)


def test_refit_uses_locked_epoch_budget_and_rejects_unknown_supervised_labels():
    frame = shared_frame()
    fit = frame.eligible & frame.WeeklyQuantity.notna()
    x, y = frame.loc[fit, RAW], frame.loc[fit, "WeeklyQuantity"]
    model = OfficialTabMRegressor(PARAMS, threads=1).fit(x, y, epochs=2)
    assert len(model.history_) == 2 and model.best_epoch_ == 2
    bad = y.to_numpy().copy(); bad[0] = np.nan
    with pytest.raises(ValueError, match="known"):
        OfficialTabMRegressor(PARAMS, threads=1).fit(x, bad)


def test_official_input_no_resplit_and_test_target_cannot_change_inference():
    frame = shared_frame()
    fit = frame.split.eq("train") & frame.eligible & frame.WeeklyQuantity.notna()
    model = OfficialTabMRegressor(PARAMS, threads=1).fit(frame.loc[fit, RAW], frame.loc[fit, "WeeklyQuantity"], epochs=1)
    test = frame.split.eq("test") & frame.eligible
    before = model.predict(frame.loc[test, RAW])
    changed = frame.copy(); changed.loc[test, "WeeklyQuantity"] = 1e8
    np.testing.assert_array_equal(before, model.predict(changed.loc[test, RAW]))


def test_canonical_tabm_loader_retains_unknown_and_explicit_zero(tmp_path):
    import sys
    sys.path.insert(0, str(Path("history/legacy_models/TabM").resolve()))
    from tabm_core.data_loader import load_data_source
    source = pd.DataFrame({"SKU_ID": ["001"] * 3, "WeekStart": ["2025-01-06", "2025-01-13", "2025-01-20"],
                           "WeeklyQuantity": [2., np.nan, 0.]})
    path = tmp_path / "ground_truth.csv"; source.to_csv(path, index=False)
    panel, _ = load_data_source(path)
    assert panel.SKU_ID.iloc[0] == "001"
    assert panel.Quantity.iloc[0] == 2 and pd.isna(panel.Quantity.iloc[1]) and panel.Quantity.iloc[2] == 0


def test_legacy_transaction_aggregation_no_longer_invents_zero():
    import sys
    sys.path.insert(0, str(Path("history/legacy_models/TabM").resolve()))
    from tabm_core.data_loader import _aggregate_transactions_to_weekly_panel
    tx = pd.DataFrame({"SKU_ID": ["001", "001"], "OrderDate": ["2025-01-06", "2025-01-20"],
                       "Quantity": [2, 4], "OrderStatus": ["Completed", "Completed"]})
    panel = _aggregate_transactions_to_weekly_panel(tx)
    assert len(panel) == 3 and pd.isna(panel.Quantity.iloc[1])


def test_four_way_comparison_really_uses_intersection():
    frame = pd.DataFrame({"split": ["validation"] * 2 + ["test"] * 3,
        "WeeklyQuantity": [1., 2., 1., 4., np.nan]})
    p = pd.DataFrame({"MA4": [1, 2, 1, 4, 5], "RF": [1, 2, 2, 3, 5],
                      "HGB": [1, 2, 1, 4, 5], "TabM": [1, 2, np.nan, 2, 5]})
    rows = case_comparison(frame, p).query("split=='test' and cohort=='common_with_ma4'")
    assert set(rows.model) == {"MA4", "RF", "HGB", "TabM"}
    assert set(rows.n) == {1}
    assert rows.loc[rows.model.eq("TabM"), "mae"].iloc[0] == 2
