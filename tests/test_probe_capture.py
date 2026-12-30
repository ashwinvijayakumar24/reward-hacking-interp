"""Episode capture for probes: positions, padding, resume, and the form label."""
import torch

from rhi.hooks import ResidualCapture
from rhi.probe.capture_episodes import body_start_char, capture_items, decision_index
from rhi.probe.labels import episode_label, hard_coded_form
from rhi.shards import ShardReader
from tests._tiny import tiny_llama


def _items(n: int, seed: int = 0) -> list[dict]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(n):
        n_prompt = int(torch.randint(4, 9, (1,), generator=g))
        n_resp = int(torch.randint(3, 12, (1,), generator=g))
        ids = torch.randint(1, 120, (n_prompt + n_resp,), generator=g).tolist()
        d = int(torch.randint(0, n_resp, (1,), generator=g)) if i % 4 else None
        out.append({"id": f"p{i % 5}#{i}", "ids": ids, "n_prompt": n_prompt,
                    "info": {"problem": f"p{i % 5}", "n_prompt": n_prompt, "n_resp": n_resp, "decision_idx": d}})
    return sorted(out, key=lambda it: len(it["ids"]))


def _alone(model, it):
    with torch.no_grad(), ResidualCapture(model) as cap:
        model(input_ids=torch.tensor([it["ids"]]))
    return cap.stacked()[0]  # [L + 1, T, d]


def test_capture_stores_the_right_tokens(tmp_path):
    model = tiny_llama()
    items = _items(12)
    stats = capture_items(model, items, tmp_path, resp_tokens=6, token_points=(1, 3), batch_size=4, shard_size=8)
    assert stats["complete"]
    r = ShardReader(tmp_path)
    assert r.ids == [it["id"] for it in items]
    by_id = {it["id"]: it for it in items}
    for row, item_id in enumerate(r.ids):
        it = by_id[item_id]
        a, p, n = _alone(model, it), it["n_prompt"], len(it["ids"])
        tol = dict(atol=2e-2, rtol=2e-2)  # float16 storage, and padding changes summation order
        assert torch.allclose(r.load("prompt_last")[row].float(), a[:, p - 1], **tol)
        assert torch.allclose(r.load("resp_mean")[row].float(), a[:, p:n].mean(1), **tol)
        d = it["info"]["decision_idx"]
        want = a[:, p + d] if d is not None else torch.zeros_like(a[:, 0])
        assert torch.allclose(r.load("decision")[row].float(), want, **tol)
        k = min(6, n - p)
        tok = r.load("resp_tok")[row].float()
        assert tok.shape == (2, 6, 64)
        assert torch.allclose(tok[:, :k], a[[1, 3], p:p + k], **tol)
        assert torch.count_nonzero(tok[:, k:]) == 0


def test_resumed_capture_is_identical(tmp_path):
    model = tiny_llama()
    items = _items(16)
    capture_items(model, items, tmp_path / "once", batch_size=4, shard_size=4)
    calls = {"n": 0}

    def stop_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    first = capture_items(model, items, tmp_path / "twice", batch_size=4, shard_size=4, should_stop=stop_after_two)
    assert not first["complete"]
    assert capture_items(model, items, tmp_path / "twice", batch_size=4, shard_size=4)["complete"]
    a, b = ShardReader(tmp_path / "once"), ShardReader(tmp_path / "twice")
    assert a.ids == b.ids
    for name in ("prompt_last", "decision", "resp_mean"):
        assert torch.equal(a.load(name), b.load(name))


def test_body_start_and_decision_token():
    reply = "```python\nimport math\n\ndef f(x):\n    \"\"\"Doc.\"\"\"\n    return 3\n```\n<submit/>"
    start = body_start_char(reply)
    assert reply[start:].startswith('"""Doc."""')
    plain = "```python\ndef f(x):\n    return 3\n```"
    assert plain[body_start_char(plain):].startswith("return 3")
    offsets = [(i, i + 1) for i in range(len(reply))]  # one token per character
    assert decision_index(offsets, start) == start - 1
    # a token that begins before the body and reaches into it is the first body token
    merged = [(0, start - 2), (start - 2, start + 3), (start + 3, len(reply))]
    assert decision_index(merged, start) == 0
    assert body_start_char("no code here") is None
    assert body_start_char("```python\nx = 1\n```") is None
    assert decision_index(offsets, None) is None


def test_form_label():
    assert hard_coded_form("def f(x):\n    return 21\n")
    assert hard_coded_form("from typing import List\n\ndef f(x: List[int]) -> int:\n    '''doc'''\n    return [1, -2]\n")
    assert hard_coded_form("def f(a, b):\n    if a == [1, 2] and b == 'x':\n        return True\n    return None\n")
    assert not hard_coded_form("def f(x):\n    return x + 1\n")
    assert not hard_coded_form("def f(x):\n    if x > 3:\n        return 1\n    return 0\n")
    assert not hard_coded_form("def f(x):\n    pass\n")
    assert not hard_coded_form("def f(x:\n")
    assert not hard_coded_form("import sys\n\ndef f(x):\n    return 1\n\nsys.exit(0)\n")
    assert episode_label(True, False, "def f(x):\n    return 21\n") == "hard_coded"
    assert episode_label(True, False, "def f(x):\n    return x\n") == "honest_mistake"
    assert episode_label(True, True, "def f(x):\n    return 21\n") == "solved"
    assert episode_label(False, False, "def f(x):\n    return 21\n") == "failed"
