"""Versioned Delta storage, reproducible exports and strict JSON serialization."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def json_write(path: Path, value) -> None:
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        if isinstance(x, (Path, pd.Timestamp)):
            return str(x)
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")


class Lake:
    def __init__(self, root: Path):
        self.root = root
        self.versions = []

    def write(self, layer: str, name: str, frame: pd.DataFrame) -> None:
        import pyarrow as pa
        from deltalake import DeltaTable, write_deltalake
        path = self.root / layer / name
        # Arrow null-only columns need an explicit concrete type in Delta.
        table = pa.Table.from_pandas(frame.reset_index(drop=True), preserve_index=False)
        for i, field in enumerate(table.schema):
            if pa.types.is_null(field.type):
                table = table.set_column(i, field.name, table.column(i).cast(pa.string()))
        write_deltalake(str(path), table, mode="overwrite", schema_mode="overwrite")
        delta = DeltaTable(str(path))
        if delta.count() != len(frame):
            raise AssertionError(f"Delta row reconciliation failed: {layer}/{name}")
        self.versions.append({"layer": layer, "table": name, "rows": len(frame),
                              "version": delta.version(), "path": str(path)})

    def read(self, layer: str, name: str) -> pd.DataFrame:
        from deltalake import DeltaTable
        return DeltaTable(str(self.root / layer / name)).to_pandas()
