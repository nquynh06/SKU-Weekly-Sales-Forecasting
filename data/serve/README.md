# Serve / demo layer

`current/` is refreshed only after a successful full pipeline run and verified completion release:

- `tables/`: BI star-schema CSVs, `next_week_forecast.csv`, and `warehouse.sqlite`.
- `model/`: `champion.json` plus the stability-selected `RECOVERED.joblib` model used by demo inference.
- `manifest.json`: selected release ID, source run ID, and publication status.

The Streamlit dashboard reads KPI/forecast tables and the model from this stable path when it matches the selected pipeline run. Detailed evidence, comparisons, figures, and full lineage remain in the corresponding immutable `artifacts/` run. All of `data/serve/current/` is generated locally and ignored by Git; after cloning, restore the 27 raw CSVs and run the main pipeline once to prepare the demo.
