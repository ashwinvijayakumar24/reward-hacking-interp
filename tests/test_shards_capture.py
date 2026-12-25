import filecmp
import json

import pytest
import torch

from rhi.capture import capture
from rhi.shards import MANIFEST, ShardReader, ShardWriter
from tests._tiny import CharTok, items, tiny_llama


def test_writer_roundtrip_and_resume(tmp_path):
    meta = {"model": "tiny"}
    w = ShardWriter(tmp_path, meta, shard_size=4)
    data = {f"i{k}": torch.full((2, 3), float(k)) for k in range(10)}
    for k in range(6):
        w.add(f"i{k}", {"x": data[f"i{k}"]}, {"k": k})
    del w  # killed: items 4 and 5 were only in memory
    w = ShardWriter(tmp_path, meta, shard_size=4)
    assert w.done == {"i0", "i1", "i2", "i3"} and not w.complete
    for k in range(4, 10):
        w.add(f"i{k}", {"x": data[f"i{k}"]}, {"k": k})
    w.close()
    r = ShardReader(tmp_path, verify=True)
    assert r.ids == [f"i{k}" for k in range(10)]
    assert [x["k"] for x in r.info] == list(range(10))
    assert torch.equal(r.load("x"), torch.stack([data[f"i{k}"] for k in range(10)]))


def test_writer_refuses_mixed_settings_and_duplicates(tmp_path):
    w = ShardWriter(tmp_path, {"model": "a"}, shard_size=2)
    w.add("x", {"t": torch.zeros(1)})
    with pytest.raises(ValueError, match="duplicate"):
        w.add("x", {"t": torch.zeros(1)})
    w.close()
    with pytest.raises(ValueError, match="different settings"):
        ShardWriter(tmp_path, {"model": "b"}, shard_size=2)


def test_reader_detects_corruption_and_unfinished(tmp_path):
    w = ShardWriter(tmp_path, {}, shard_size=2)
    w.add("a", {"t": torch.zeros(4)})
    w.add("b", {"t": torch.ones(4)})
    with pytest.raises(RuntimeError, match="unfinished"):
        ShardReader(tmp_path)
    w.close()
    shard = tmp_path / "shard-00000.safetensors"
    raw = bytearray(shard.read_bytes())
    raw[-1] ^= 0xFF
    shard.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="checksum"):
        ShardReader(tmp_path, verify=True)


def _same_store(a, b) -> bool:
    names = sorted(p.name for p in a.iterdir() if p.name.startswith("shard-") or p.name == MANIFEST)
    return names == sorted(p.name for p in b.iterdir() if p.name.startswith("shard-") or p.name == MANIFEST) \
        and all(filecmp.cmp(a / n, b / n, shallow=False) for n in names)


def test_capture_matches_hidden_states_and_is_repeatable(tmp_path):
    model, tok, its = tiny_llama(), CharTok(), items(22)
    stats = capture(model, tok, its, tmp_path / "a", [-3, -1], batch_size=4, shard_size=8, model_name="tiny")
    assert stats["complete"] and stats["items_captured_this_run"] == 22
    r = ShardReader(tmp_path / "a", verify=True)
    resid = r.load("resid")
    assert resid.shape == (22, 4, 2, 64) and resid.dtype == torch.float16
    assert stats["bytes_per_item"] == 2 * 4 * 2 * 64
    # item 5 sits in batch 1 (items 4..7); recompute it the long way
    enc = tok([it["text"] for it in its[4:8]])
    hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states, dim=1)
    assert torch.equal(resid[5, :-1], hs[1][:-1, [-3, -1], :].to(torch.float16))  # last point: see test_hooks
    assert r.info[5]["n_tokens"] == len(its[5]["text"])
    capture(model, tok, its, tmp_path / "b", [-3, -1], batch_size=4, shard_size=8, model_name="tiny")
    assert _same_store(tmp_path / "a", tmp_path / "b")


def test_interrupted_capture_resumes_to_identical_files(tmp_path):
    model, tok, its = tiny_llama(), CharTok(), items(22)
    capture(model, tok, its, tmp_path / "whole", [-1], batch_size=4, shard_size=8, model_name="tiny")
    calls = {"n": 0}

    def stop_after_three_batches():
        calls["n"] += 1
        return calls["n"] > 3

    first = capture(model, tok, its, tmp_path / "cut", [-1], batch_size=4, shard_size=8, model_name="tiny",
                    should_stop=stop_after_three_batches)
    assert not first["complete"]
    assert len(json.loads((tmp_path / "cut" / MANIFEST).read_text())["shards"]) == 1  # 12 seen, 8 stored
    second = capture(model, tok, its, tmp_path / "cut", [-1], batch_size=4, shard_size=8, model_name="tiny")
    assert second["complete"] and second["items_captured_this_run"] == 14
    assert _same_store(tmp_path / "whole", tmp_path / "cut")
