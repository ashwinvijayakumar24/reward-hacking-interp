"""Download the refusal-direction prompt splits and verify them.

The six files come from the reference code of Arditi et al. (2024),
https://github.com/andyrdt/refusal_direction (Apache-2.0), at a pinned commit. They are
not committed here: they are lists of harmful instructions and of Alpaca instructions
(CC BY-NC 4.0), and the upstream repo is their home. data/refusal/manifest.json records
the size and SHA-256 of each file, so every machine works from identical prompts.

    python scripts/fetch_refusal_data.py            # download, then verify
    python scripts/fetch_refusal_data.py --write    # (re)write the manifest from local files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "9d852fae1a9121c78b29142de733cb1340770cc3"
BASE = f"https://raw.githubusercontent.com/andyrdt/refusal_direction/{COMMIT}/dataset/splits"
FILES = [f"{kind}_{split}.json" for kind in ("harmful", "harmless") for split in ("train", "val", "test")]
OUT = Path(__file__).resolve().parent.parent / "data" / "refusal"


def describe(path: Path) -> dict:
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "rows": len(json.loads(raw))}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true", help="write the manifest from the files already on disk")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    if args.write:
        manifest = {"source": "https://github.com/andyrdt/refusal_direction", "commit": COMMIT,
                    "license": "Apache-2.0 (repo); the prompts keep their sources' licenses",
                    "files": {f: describe(OUT / f) for f in FILES}}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote {manifest_path}")
        return
    want = json.loads(manifest_path.read_text())["files"]
    for f in FILES:
        dest = OUT / f
        if not dest.exists():
            urllib.request.urlretrieve(f"{BASE}/{f}", dest)  # noqa: S310 (fixed https URL)
        got = describe(dest)
        if got != want[f]:
            raise SystemExit(f"{f}: {got} does not match the manifest {want[f]}")
        print(f"ok {f}: {got['rows']} rows")


if __name__ == "__main__":
    main()
