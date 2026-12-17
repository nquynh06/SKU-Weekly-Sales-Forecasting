# Silver layer

- `current/`: selected canonical cleaned transactions, SKU-week labels, and train/validation/test label splits.
- `versions/<assessment_id>/`: immutable copies tied to six-dimension quality assessments.
- `legacy_lab/`: earlier static preprocessing outputs only; not input to the current HGB champion.

Per-run Delta outputs remain under `artifacts/end_to_end/<run_id>/lakehouse/silver/`.
