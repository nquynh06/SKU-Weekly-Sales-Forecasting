"""Verify hashes and source release status for the frozen demo bundle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "demo/results/flow_demo"
MANIFEST = BUNDLE / "manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors: list[str] = []
    for relative, expected in manifest["files"].items():
        path = BUNDLE / relative
        if not path.is_file():
            errors.append(f"MISSING {relative}")
        elif sha256(path) != expected:
            errors.append(f"HASH_MISMATCH {relative}")
    for kind, status in manifest["verification"].items():
        if status != "passed":
            errors.append(f"SOURCE_NOT_VERIFIED {kind}: {status}")
    if errors:
        print("Demo bundle verification failed:")
        print("\n".join(errors))
        return 1
    print(
        "Demo bundle verified: "
        f"{len(manifest['files'])} files, source release "
        f"{manifest['source_runs']['completed_project']} (HGB stability)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
