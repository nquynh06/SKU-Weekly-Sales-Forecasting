# Enrich / Gold layer

- `current/recovered_features.parquet`: selected canonical feature table served by the HGB stability champion.
- `versions/<assessment_id>/`: immutable feature snapshots tied to six-dimension quality assessments.

Per-run Delta Gold remains under `artifacts/end_to_end/<run_id>/lakehouse/gold/`; research cases remain under `artifacts/missing_weeks/<run_id>/`.
