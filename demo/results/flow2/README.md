# Frozen demo 2 result bundle

This compact package lets a fresh clone open the **Pipeline · Quality & Forecast** Streamlit page without rerunning training or depending on ignored local `artifacts/`.

- Source full run: `20261214T193839853759Z`.
- Source four-model comparison: `20261214T200105032439Z`.
- Source missing-week experiment: `20261214T194633599912Z`.
- Source completed release: `20261216T070814719691Z`, verification passed, stability-selected serving family HGB.
- The package contains only files consumed by the dashboard, its saved HGB serving model, and CSV serving tables. It omits raw source snapshots, duplicate SQLite stores, intermediate Parquet, and training models for non-champion candidates.

Verify the frozen files before a presentation:

```powershell
python scripts/verify_demo_bundle.py
```

Then start `python -m streamlit run app/app.py` and choose **Pipeline · Quality & Forecast**. The dashboard prefers local full artifacts when available and uses this bundle as fallback when they are absent.

The hashes prove the packaged files have not changed since this bundle was assembled. They do not promise that a new training run on another machine will reproduce identical floating-point results. Use the bundled run IDs and outputs as the fixed presentation result; report a fresh run separately.
