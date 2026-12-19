"""Small synthetic checks; no raw data/model training required."""
import numpy as np
import pandas as pd

from scripts.run_zero_label_experiment import STATUS, bootstrap, label_scenario, metrics, training_branch


def test_scenario_preserves_strict_and_rejects_conflicts():
    strict = pd.DataFrame({"SKU_ID": ["S"] * 5, "WeekStart": pd.date_range("2024-01-01", periods=5, freq="W-MON"),
        "WeeklyQuantity": [3., np.nan, np.nan, np.nan, np.nan], "ProductID": ["P"] * 5,
        "DateConflictSalesLines": [0, 0, 0, 1, 0], "ProductWindowEvidence": ["within_recorded_product_window"] * 5,
        "label_status": ["observed_positive"] + ["unverified_no_sale"] * 4})
    screen = strict.iloc[1:][["SKU_ID", "WeekStart"]].copy()
    screen["reconstructed_stock_days_positive"] = [7, 3, 7, 0]
    screen["reconstructed_week_min_stock"] = [2, 0, 2, 0]
    screen["linked_accepted_receipt_units"] = 0
    screen["linked_receipt_lines"] = 0
    out = label_scenario(strict, screen)
    pd.testing.assert_frame_equal(out[strict.columns], strict)
    assert out.zero_rule_tier.tolist() == ["OBSERVED", "A", "B_REVIEW_ONLY", "C_KEEP_NULL", "C_KEEP_NULL"]
    assert out.loc[1, "scenario_label_status"] == STATUS
    assert out.loc[1, "scenario_quantity"] == 0
    assert out.scenario_quantity.isna().sum() == 3
    assert label_scenario(strict, screen, ["S"]).scenario_quantity.isna().sum() == 4
    enriched_screen = screen.merge(strict[["SKU_ID", "WeekStart", "ProductID", "DateConflictSalesLines", "ProductWindowEvidence"]], on=["SKU_ID", "WeekStart"])
    minimal = strict[["SKU_ID", "WeekStart", "WeeklyQuantity", "label_status"]]
    minimal = minimal.astype({"SKU_ID": "string"})
    assert label_scenario(minimal, enriched_screen).zero_rule_tier.tolist() == out.zero_rule_tier.tolist()
    frame = strict.assign(eligible=True, lag_1=[np.nan, 3, np.nan, np.nan, np.nan])
    scenario, fit, count = training_branch(frame, out, "2024-01-01", "scenario")
    assert count == 0 and fit.sum() == 1 and scenario.WeeklyQuantity.isna().sum() == 4
    scenario, fit, count = training_branch(frame, out, "2024-01-08", "scenario")
    assert count == 1 and fit.sum() == 2 and pd.isna(scenario.loc[2, "WeeklyQuantity"])
    pd.testing.assert_series_equal(scenario.lag_1, frame.lag_1)
    for bad in [pd.concat([screen, screen.iloc[:1]]), screen.assign(WeekStart=pd.Timestamp("2030-01-07"))]:
        try:
            label_scenario(strict, bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid screening accepted")


def test_metrics_and_paired_week_bootstrap():
    assert metrics([0, 0], [1, 2])["wape_pct"] is None
    block = pd.DataFrame({"origin": ["a", "a", "b"], "WeekStart": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-02-05"]),
                          "WeeklyQuantity": [3., 3., 3.], "strict": [5., 5., 5.], "scenario": [4., 4., 4.]})
    result = bootstrap(block)
    assert result["mae_delta_scenario_minus_strict"] == -1
    assert result["ci95_low"] == result["ci95_high"] == -1


def test_full_ranking_protocol_and_resume_with_tiny_models(tmp_path, monkeypatch):
    import json
    from scripts import run_zero_label_experiment as experiment

    base, research, output = tmp_path / "base", tmp_path / "research", tmp_path / "output"
    (base / "splits").mkdir(parents=True)
    research.mkdir()
    (output / "reports").mkdir(parents=True)
    panel = pd.DataFrame({"SKU_ID": pd.Series(["S"] * 130, dtype="string"),
                          "WeekStart": pd.date_range("2023-07-03", periods=130, freq="W-MON"),
                          "WeeklyQuantity": 3., "label_status": "observed_positive"})
    panel.loc[[10, 50, 100, 120], "WeeklyQuantity"] = np.nan
    panel.to_csv(base / "splits/ground_truth.csv", index=False)
    panel[["SKU_ID", "WeekStart"]].to_csv(research / "inventory_weekly_features.csv", index=False)
    scenario = panel.assign(zero_rule_tier=np.where(panel.WeeklyQuantity.isna(), "A", "OBSERVED"))

    class Model:
        best_epoch_ = 1

        def __init__(self, value):
            self.value = value

        def predict(self, frame):
            return np.repeat(self.value, len(frame))

    def prepare(strict, *_):
        frame = strict.assign(eligible=True, MA4=3., lag_1=strict.WeeklyQuantity.shift())
        return frame, ["lag_1"], None, None, None

    def fit(_family, _params, frame, _features, mask, valid, **_kwargs):
        assert mask.any() and not (mask & valid).any()
        return Model(frame.loc[mask, "WeeklyQuantity"].mean())

    monkeypatch.setattr(experiment, "catalog", lambda _: None)
    monkeypatch.setattr(experiment.stability, "prepare_origin", prepare)
    monkeypatch.setattr(experiment.stability, "fit_candidate", fit)
    monkeypatch.setattr(experiment.stability, "candidates", lambda: {model: [{}] for model in ["RF", "HGB", "TabM"]})
    monkeypatch.setattr(experiment.joblib, "Parallel", lambda: lambda calls: [f(*a, **k) for f, a, k in calls])
    summary = experiment.rank(base, research, output, scenario)
    assert len(summary) == 6 and summary.origins.eq(6).all()
    scores = pd.read_csv(output / "reports/origin_scores.csv")
    assert set(scores.loc[scores.origin.eq("official_validation"), "model"]) == {"RF", "HGB", "TabM", "MA4"}
    assert scores.loc[scores.cohort.eq("assumed_zero_NOT_VERIFIED"), "wape_pct"].isna().all()
    assert len(pd.read_csv(output / "reports/four_model_common_metrics.csv")) == 64
    assert not json.loads((output / "reports/selection_before_test.json").read_text())["test_used_for_selection"]
    pd.testing.assert_frame_equal(summary, experiment.rank(base, research, output, scenario))


def test_kaggle_package_is_private_minimal_and_runnable(tmp_path):
    import hashlib
    import json
    import zipfile
    import joblib
    from scripts.package_zero_label_kaggle import package

    base, research, run = [tmp_path / name for name in ("base", "research", "run")]
    for folder in (base / "splits", base / "source_snapshot", research, run / "reports"):
        folder.mkdir(parents=True)
    for name in ("ground_truth", "train", "validation", "test"):
        (base / "splits" / f"{name}.csv").write_text("SKU_ID,WeekStart,WeeklyQuantity\nS,2024-01-01,3\n")
    for name in ("Products", "ProductVariants", "Subcategories", "Customers"):
        (base / "source_snapshot" / f"{name}.csv").write_text("test\n")
    (research / "inventory_weekly_features.csv").write_text("test\n")
    (run / "label_panel.parquet").write_bytes(b"test")
    for name in ("ground_truth_verification.json", "source_27_table_audit.csv", "label_counts.csv"):
        (run / "reports" / name).write_text("test\n")
    (run / "reports/ranking_manifest.json").write_text("old absolute paths must not migrate")
    joblib.dump(([], [], [], [], {}, ["select_1"]), run / "ranking_checkpoint.joblib")
    output = tmp_path / "package"
    manifest = package(base, research, run, output, "test-owner")
    assert manifest["completed_origins"] == ["select_1"]
    with zipfile.ZipFile(output / "dataset/zero-label-bundle.zip") as archive:
        names = archive.namelist()
        assert not any("Customers" in name or "ranking_manifest" in name or "access_token" in name for name in names)
        assert "run/ranking_checkpoint.joblib" in names
        for name, expected in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    metadata = json.loads((output / "kernel/kernel-metadata.json").read_text())
    assert metadata["is_private"] and not metadata["enable_gpu"]
    assert metadata["dataset_sources"] == ["test-owner/sku-zero-label-ranking-input"]
    notebook = json.loads((output / "kernel/zero-label-ranking.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "kaggle-cell", "exec")


def test_kaggle_result_verifier_rejects_incomplete_or_promoted_runs(tmp_path):
    import json
    from scripts.verify_zero_label_kaggle_results import verify

    (tmp_path / "reports").mkdir()
    status = tmp_path / "EXECUTION_STATUS.json"
    manifest = tmp_path / "reports/ranking_manifest.json"
    for complete, promoted in [(False, False), (True, True)]:
        status.write_text(json.dumps({"ranking_completed": complete, "exit_code": 0,
                                     "time_budget_reached": False, "pipeline_promoted": promoted}))
        manifest.write_text(json.dumps({"status": "completed", "pipeline_promotion": promoted}))
        try:
            verify(tmp_path, status, tmp_path / "unused.zip", tmp_path, tmp_path, tmp_path)
        except ValueError as error:
            assert "Incomplete run or pipeline promotion" in str(error)
        else:
            raise AssertionError("Unsafe/incomplete export accepted")