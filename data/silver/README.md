# Silver layer

- `current/`: the latest successfully completed pipeline's cleaned transactions, SKU-week labels, splits, and layer manifest.
- `versions/<run_id>/`: immutable Silver snapshots produced by each full pipeline run.
- `legacy_lab/`: earlier static preprocessing outputs only; not input to the current HGB champion.

The main run also keeps its full provenance and per-run Delta outputs under `artifacts/end_to_end/<run_id>/lakehouse/silver/`. Use `current/` for convenient latest Silver data and the matching `versions/<run_id>/` for reproducibility.
