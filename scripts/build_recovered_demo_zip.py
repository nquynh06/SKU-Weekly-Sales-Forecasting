"""Package the seven raw source tables used by the RECOVERED HGB demo."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


REQUIRED = (
    "SalesOrders.csv",
    "SalesOrderLines.csv",
    "Products.csv",
    "ProductVariants.csv",
    "Subcategories.csv",
    "InventoryMovements.csv",
    "InventoryBalances.csv",
)
README = """RECOVERED HGB populated demo input

This ZIP contains seven populated raw source CSVs copied byte-for-byte from data/raw: SalesOrders, SalesOrderLines, Products, ProductVariants, Subcategories, InventoryMovements, and InventoryBalances. It is the ready-to-upload counterpart to the blank header templates.

In Streamlit, open the RECOVERED section, upload this ZIP, keep the closed-week date aligned with the source snapshot, then run the forecast. The ZIP uploader checks for all seven required filenames and stages them as inference input.

This is input data, not a trained model or pipeline artifact. It does not retrain the model. manifest.json records source file sizes and SHA-256 hashes.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo/input_data/RECOVERED_HGB_7_source_demo.zip"),
    )
    args = parser.parse_args()
    missing = [name for name in REQUIRED if not (args.raw_dir / name).is_file()]
    if missing:
        raise SystemExit("Missing required source CSVs: " + ", ".join(missing))

    manifest = {
        "package_type": "populated_demo_input",
        "description": "Seven raw CSV tables copied byte-for-byte from data/raw; source contents are not cleaned or modified.",
        "source_directory": str(args.raw_dir),
        "files": [
            {
                "name": name,
                "bytes": (args.raw_dir / name).stat().st_size,
                "sha256": sha256(args.raw_dir / name),
            }
            for name in REQUIRED
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for name in REQUIRED:
            archive.write(args.raw_dir / name, arcname=f"recovered_hgb/{name}")
        archive.writestr("recovered_hgb/README.txt", README)
        archive.writestr(
            "recovered_hgb/manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "archive_bytes": args.output.stat().st_size,
                "source_files": len(REQUIRED),
                "source_bytes": sum(item["bytes"] for item in manifest["files"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
