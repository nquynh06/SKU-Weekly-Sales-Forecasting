# Data layout

- `raw/`: immutable source CSV snapshot used by the integrated pipeline.
- `bronze/`: reserved for portable Bronze exports; authoritative per-run Delta source snapshots live under `artifacts/end_to_end/<run_id>/lakehouse/bronze/`.
- `silver/`: Silver layer. `legacy_lab/` contains earlier clean tables, labels, quarantine outputs and splits; it is retained for traceability and is not the current champion input. Current run-scoped Silver tables live under `artifacts/end_to_end/<run_id>/lakehouse/silver/`, with canonical panels under that run's `silver/` and `splits/`.
- `enrich/`: reserved for portable enrichment exports. Current Gold tables live under `artifacts/end_to_end/<run_id>/lakehouse/gold/`; missing-week method experiments live under `artifacts/missing_weeks/<run_id>/`.
- `serve/current/`: stable BI star-schema CSVs, SQLite warehouse and verified stability-selected serving model, refreshed after a successful full run. The Streamlit demo reads this directory for its KPI tables and H=1 forecast.

The integrated entry point is `python -m src.workflow run --with-stability-selection`. `data/raw/` is its input; it writes timestamped, lineage-preserving outputs under `artifacts/`, promotes convenient current layer copies under `bronze/`, `silver/`, and `enrich/`, and refreshes `serve/current/` for the demo. It does not read archived standalone model folders. See [the stage map](../PROJECT_STRUCTURE.md).
