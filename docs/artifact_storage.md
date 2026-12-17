# Shared artifacts and run history

## What is shared

- Only static report files under `artifacts/**/reports/` are shared in Git. Large report files use Git LFS.
- Run data, models, `latest.json` pointers, Delta stores, figures, and all `data/{bronze,silver,enrich}/current/`, `data/serve/current/`, and `versions/` snapshots remain outside Git. The full pipeline generates and promotes the current layer and demo-serving copies locally after successful completion; they are outputs, not inputs to a new run.
- `data/raw/` is also outside Git. Restore the source tables separately when executing a new end-to-end run.

The current report folders contain 255 files and occupy about 189 MiB before LFS deduplication. The excluded artifact and data folders are not uploaded.

## Main pipeline isolation

The main command is one self-contained run from `data/raw/`:

```powershell
python -X utf8 -m src.workflow run --with-stability-selection
```

It requires the source CSVs, repository code/configuration, and installed Python dependencies. It creates a fresh timestamped run and generates the Bronze/Silver/Gold, comparison, stability-selection, release, and quality-measurement outputs needed by later stages. A stage may read a `latest.json` pointer written by an earlier stage in this same invocation; the main command does not need pointers, models, or datasets from a previous run. On successful completion, verified outputs are copied to `data/bronze/current/`, `data/silver/current/`, and `data/enrich/current/` (Gold), and the BI tables plus final serving model are published to `data/serve/current/`. Immutable per-run layer versions remain alongside the current copies. Existing report files are outputs for review and are not training/model inputs.

`.gitignore` affects only Git's change detection and upload selection. It does not prevent Python from creating or reading ignored files. The main pipeline therefore keeps run data and models locally during execution, while the report allowlist is available for sharing. A fresh clone can run the single command after restoring the raw CSVs; it does not need the previous run history.

## Clone and verify

Install Git LFS before cloning so large reports are downloaded with the checkout:

```powershell
git lfs install
git clone https://github.com/nquynh06/SKU-Weekly-Sales-Forecasting.git
cd SKU-Weekly-Sales-Forecasting
git lfs ls-files
git lfs fsck
```

For an existing checkout, use `git pull` followed by `git lfs pull`. The dashboard and inference require a complete local run directory (including its manifest and model); report-only checkout does not provide those runtime artifacts. Run the pipeline from restored raw inputs to create them.

## Publish a new run

The pipeline writes locally first, because a run should not depend on GitHub credentials or network availability. After a run completes, publish only the static reports:

```powershell
git add -A -- artifacts
git lfs status
git commit -m "Record pipeline run artifacts"
git push
```

The `.gitignore` allowlist under `artifacts/**/reports/` prevents snapshots, models, pointers, and processed data from being staged by that command. Do not force-add `data/raw/` or data-layer directories.

## Storage and bandwidth

Git LFS usage is charged to the repository owner's GitHub account. GitHub Free currently includes 10 GiB of LFS storage and 10 GiB of monthly download bandwidth; each collaborator's clone consumes bandwidth for objects fetched. Check the owner's current usage before adding substantially more report data or making frequent large downloads. See [GitHub's Git LFS billing documentation](https://docs.github.com/en/billing/concepts/product-billing/git-lfs).

The repository is public. Any file committed here, including run snapshots and model outputs, is publicly downloadable. Keep credentials and unrelated private data out of run folders.
