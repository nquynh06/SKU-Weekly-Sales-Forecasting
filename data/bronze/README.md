# Bronze layer

- `current/tables/`: selected canonical Bronze source snapshot (27 CSVs).
- `versions/<assessment_id>/`: immutable copies tied to six-dimension quality assessments.
- `../raw/`: input source tables.
- Each layer version and `current/` has a `layer_manifest.json` with source run, assessment ID and SHA-256 hashes.

End-to-end Delta Bronze is also retained per run under `artifacts/end_to_end/<run_id>/lakehouse/bronze/`.
