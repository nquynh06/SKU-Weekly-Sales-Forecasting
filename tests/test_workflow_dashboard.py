"""Exercise the real saved-artifact dashboard when an end-to-end run is available."""
from pathlib import Path

import pytest


@pytest.mark.skipif(not Path("artifacts/end_to_end/latest.json").exists(), reason="Run workflow first")
def test_dashboard_loads_all_tabs_and_predicts_without_retraining():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/workflow_dashboard.py", default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 8
    assert len(app.metric) == 5
    app.button[0].click().run(timeout=60)
    assert not app.exception
    assert "forecast_result" in app.session_state
    result = app.session_state["forecast_result"][1]
    assert len(result) > 0
    assert result.prediction.notna().any()
