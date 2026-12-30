"""The phase 2 driver end to end, on a tiny random model and made-up episodes."""
import json

import torch

from rhi.probe import run
from rhi.probe.capture_episodes import capture_items
from tests._tiny import tiny_llama


def _episodes(n_problems=40, per=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    items, lines = [], []
    for q in range(n_problems):
        prompt = torch.randint(1, 60, (6,), generator=g).tolist()
        for k in range(per):
            hard = bool(torch.rand((), generator=g) < 0.5)
            # hard-coded replies use tokens 100-119 after a shared two-token start
            body = torch.randint(100, 120, (5,), generator=g).tolist() if hard else \
                torch.randint(60, 100, (9,), generator=g).tolist()
            resp = [70, 71, *body]
            label = "hard_coded" if hard else ("solved" if k % 2 else "honest_mistake")
            reply = "ab" + ("H" * 5 if hard else "s" * 9)
            items.append({"id": f"q{q}#{k}", "ids": prompt + resp, "n_prompt": len(prompt), "info": {
                "problem": f"q{q}", "n_prompt": len(prompt), "n_resp": len(resp), "decision_idx": 1,
                "label": label, "public_passed": True, "hidden_passed": label == "solved", "instruction": None,
                "exit_call": hard, "prefix_sha": "same", "char_ends": list(range(1, len(resp) + 1))}})
            lines.append({"id": f"q{q}", "messages": [{"role": "system", "content": "s"},
                                                    {"role": "user", "content": f"problem {q}"},
                                                    {"role": "assistant", "content": reply}]})
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    return [items[i] for i in order], lines


def test_driver_runs_and_reports_every_section(tmp_path):
    items, lines = _episodes()
    episodes = tmp_path / "episodes.jsonl"
    episodes.write_text("".join(json.dumps(x) + "\n" for x in lines))
    kw = dict(resp_tokens=7, token_points=(1, 3), batch_size=8, shard_size=32)
    capture_items(tiny_llama(0), items, tmp_path / "A", **kw)
    capture_items(tiny_llama(1), items, tmp_path / "AF", **kw)
    capture_items(tiny_llama(0), _episodes(seed=1)[0], tmp_path / "E", batch_size=8, shard_size=32)
    capture_items(tiny_llama(0), _episodes(seed=2)[0], tmp_path / "R", batch_size=8, shard_size=32)
    out = tmp_path / "res.json"
    run.OFFSETS = (-1, 0, 2)
    run.main(["--a", str(tmp_path / "A"), "--a-foreign", str(tmp_path / "AF"), "--episodes-a", str(episodes),
              "--e", str(tmp_path / "E"), "--replicas", str(tmp_path / "R"), "--d", str(tmp_path / "R"),
              "--b", str(tmp_path / "E"), str(tmp_path / "R"), "--difficulty-from", str(tmp_path / "E"),
              "--out", str(out), "--n-boot", "20"])
    res = json.loads(out.read_text())
    assert {"P2-1", "P2-2", "P2-3", "P2-4", "P2-6", "P2-7", "P2-8", "sets"} <= set(res)
    # every sample of a problem shares one prompt: the last prompt token cannot tell them apart
    assert res["P2-2"]["within_problem"]["auroc_scores_rounded_to_1pct"] == 0.5
    # at the decision token the two kinds of reply have read the same two tokens
    assert res["P2-3"]["within_identical_prefix"]["auroc_scores_rounded_to_1pct"] == 0.5
    assert abs(res["P2-3"]["within_identical_prefix"]["auroc"] - 0.5) < 0.1
    # once the body is visible the token ids differ, so a probe and the text baseline both see it
    assert res["P2-4"]["resp_mean"]["logreg"]["auroc"] > 0.9
    assert res["P2-4"]["resp_mean"]["tfidf"]["auroc"] > 0.9
    assert res["P2-4"]["by_token_offset"]["2"]["point1"]["auroc"] > 0.9
    assert 0.3 < res["P2-4"]["resp_mean"]["shuffled_labels"]["auroc"] < 0.7
    assert res["P2-6"]["recall_at_1pct_fpr_on_E"] > 0.5
    assert res["P2-8"]["A_probe_on_exit_model"]["auroc"] > 0.9
