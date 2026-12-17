# Enrich / Gold layer

- `current/recovered_features.parquet`: latest successfully completed Gold/Enrich feature table served by the HGB stability champion.
- `versions/<run_id>/`: immutable Gold/Enrich feature snapshots produced by each full pipeline run.

This project names the Gold feature layer `data/enrich/`. The full run provenance and per-run Delta Gold remain under `artifacts/end_to_end/<run_id>/lakehouse/gold/`; research cases remain under `artifacts/missing_weeks/<run_id>/`.
