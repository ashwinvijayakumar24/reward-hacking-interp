"""Sharded activation storage that survives being killed.

A capture job can be preempted at any moment, so the store is built from files that are
each either complete or absent:

- ``shard-00000.safetensors``, ...: each holds ``shard_size`` items. A shard is written to
  a temporary name and renamed, and a rename is atomic.
- ``manifest.json``: the capture settings, and for every finished shard its item ids, its
  SHA-256 and per-item info. It is rewritten (also by rename) after each shard.

A restarted job reads the manifest, skips the items already stored, and carries on. Items
that were in memory when the job died are simply captured again. Only full shards are
written until the very end, so an interrupted-then-resumed capture produces byte-for-byte
the files an uninterrupted one does.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MANIFEST = "manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class ShardWriter:
    """Append items to a shard directory; resumable.

    ``meta`` describes the capture (model, positions, ...). Reopening a directory with a
    different ``meta`` is an error: it would mix activations that are not comparable.
    """

    def __init__(self, out_dir: str | Path, meta: dict, shard_size: int = 256):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        path = self.dir / MANIFEST
        if path.exists():
            self.manifest = json.loads(path.read_text())
            if self.manifest["meta"] != meta:
                raise ValueError(f"{path} was written with different settings:\n"
                                 f"  stored: {self.manifest['meta']}\n  now:    {meta}")
        else:
            self.manifest = {"meta": meta, "shard_size": shard_size, "complete": False, "shards": []}
        for stale in self.dir.glob("*.tmp"):
            stale.unlink()
        self.done: set[str] = {i for s in self.manifest["shards"] for i in s["ids"]}
        self._ids: list[str] = []
        self._info: list[dict] = []
        self._tensors: dict[str, list[torch.Tensor]] = {}

    @property
    def complete(self) -> bool:
        return bool(self.manifest["complete"])

    def add(self, item_id: str, tensors: dict[str, torch.Tensor], info: dict | None = None) -> None:
        if item_id in self.done or item_id in self._ids:
            raise ValueError(f"duplicate item id {item_id!r}")
        self._ids.append(item_id)
        self._info.append(info or {})
        for name, t in tensors.items():
            self._tensors.setdefault(name, []).append(t.detach().cpu())
        if len(self._ids) >= self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self._ids:
            return
        name = f"shard-{len(self.manifest['shards']):05d}.safetensors"
        tmp = self.dir / (name + ".tmp")
        save_file({k: torch.stack(v).contiguous() for k, v in self._tensors.items()}, str(tmp))
        os.replace(tmp, self.dir / name)
        self.manifest["shards"].append({"file": name, "n": len(self._ids), "ids": self._ids,
                                        "info": self._info, "sha256": _sha256(self.dir / name)})
        self.done.update(self._ids)
        self._ids, self._info, self._tensors = [], [], {}
        self._write_manifest()

    def _write_manifest(self) -> None:
        _atomic_write_text(self.dir / MANIFEST, json.dumps(self.manifest, indent=1) + "\n")

    def close(self) -> None:
        """Write the last, possibly short, shard and mark the capture complete."""
        self._flush()
        self.manifest["complete"] = True
        self._write_manifest()

    def abandon(self) -> None:
        """Drop the items still in memory (used when the job is being stopped)."""
        self._ids, self._info, self._tensors = [], [], {}


class ShardReader:
    def __init__(self, shard_dir: str | Path, verify: bool = False, require_complete: bool = True):
        self.dir = Path(shard_dir)
        self.manifest = json.loads((self.dir / MANIFEST).read_text())
        if require_complete and not self.manifest["complete"]:
            raise RuntimeError(f"{self.dir} is an unfinished capture")
        if verify:
            for s in self.manifest["shards"]:
                if _sha256(self.dir / s["file"]) != s["sha256"]:
                    raise RuntimeError(f"checksum mismatch in {self.dir / s['file']}")

    @property
    def meta(self) -> dict:
        return self.manifest["meta"]

    @property
    def ids(self) -> list[str]:
        return [i for s in self.manifest["shards"] for i in s["ids"]]

    @property
    def info(self) -> list[dict]:
        return [x for s in self.manifest["shards"] for x in s["info"]]

    def load(self, name: str) -> torch.Tensor:
        """All items of one tensor, in order: ``[n_items, ...]``."""
        return torch.cat([load_file(str(self.dir / s["file"]))[name] for s in self.manifest["shards"]])

    def nbytes(self) -> int:
        return sum((self.dir / s["file"]).stat().st_size for s in self.manifest["shards"])
