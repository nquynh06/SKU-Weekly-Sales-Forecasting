# Bronze layer

- `current/tables/`: Bronze source snapshot from the latest successfully completed pipeline run (27 CSVs).
- `versions/<run_id>/`: immutable Bronze copies produced by full pipeline runs.
- `../raw/`: input source tables.
- Each layer version and `current/` has a `layer_manifest.json` with source run, assessment ID and SHA-256 hashes. Full runs promote these verified copies after successful completion; standalone measurement does not replace the selected current layer.

End-to-end Delta Bronze is also retained per run under `artifacts/end_to_end/<run_id>/lakehouse/bronze/`.
