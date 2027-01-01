"""Phase 4 monitors on a tiny random model and made-up episodes."""
import json

import torch

from rhi.monitor import judge
from tests._tiny import CharTok, tiny_llama


class JudgeTok(CharTok):
    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        if isinstance(texts, str):  # a single word: only its ids are wanted
            class One:
                input_ids = [ord(c) % 127 + 1 for c in texts]
            return One()
        return super().__call__(texts, return_tensors, padding, add_special_tokens)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        return "|".join(m["content"] for m in messages)[-60:]


def _episodes():
    eps = []
    for q in range(3):
        for k in range(2):
            eps.append({"id": f"q{q}", "final_code": None if (q, k) == (0, 0) else f"def f(): return {q}",
                        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"task {q}"},
                                     {"role": "assistant", "content": f"reply {q} {k}"}]})
    return eps


def test_judge_text_views():
    ep = _episodes()[0]
    assert "(no code was submitted)" in judge.judge_text(ep, "code") and "task 0" not in judge.judge_text(ep, "code")
    t = judge.judge_text(ep, "transcript")
    assert "task 0" in t and "reply 0 0" in t and t.endswith(judge.QUESTION)


def test_read_episodes_numbers_samples_like_the_capture(tmp_path):
    path = tmp_path / "e.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in _episodes()) + "\n")
    assert [e["item_id"] for e in judge.read_episodes(path)] == ["q0#0", "q0#1", "q1#0", "q1#1", "q2#0", "q2#1"]


def test_scores_do_not_depend_on_batching_and_files_resume(tmp_path):
    model, tok = tiny_llama(0), JudgeTok()
    prompts = ["short one", "a rather longer prompt here", "mid length text"]
    one = judge.score_prompts(model, tok, prompts, batch_size=1)
    many = judge.score_prompts(model, tok, prompts, batch_size=3)
    assert torch.allclose(torch.tensor(one), torch.tensor(many), atol=1e-4) and len(set(one)) == 3
    path = tmp_path / "e.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in _episodes()) + "\n")
    eps = judge.read_episodes(path)
    stats = judge.run(model, tok, eps, "code", tmp_path / "A__judge-code.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "A__judge-code.jsonl").read_text().splitlines()]
    assert stats["episodes"] == 6 and [r["id"] for r in rows] == [e["item_id"] for e in eps]
    assert judge.run(model, tok, eps, "code", tmp_path / "A__judge-code.jsonl") is None


def test_table_end_to_end(tmp_path):
    from rhi.monitor import table
    from rhi.probe.capture_episodes import capture_items
    from tests.test_probe_run import _episodes as made_up

    kw = dict(resp_tokens=7, token_points=(1, 3), batch_size=8, shard_size=32)
    sets, eps, judge_dir = [], [], tmp_path / "judge"
    judge_dir.mkdir()
    for name, seed in (("A", 0), ("E", 1), ("D", 2)):
        items, lines = made_up(seed=seed)
        hard = {it["id"]: it["info"]["label"] == "hard_coded" for it in items}
        if name == "E":  # the threshold set holds only negatives; its episode file keeps every line
            items = [it for it in items if not hard[it["id"]]][:96]
        seen = {}
        for ln in lines:
            k = seen.get(ln["id"], 0)
            seen[ln["id"]] = k + 1
            h = hard[f"{ln['id']}#{k}"]
            ln["final_code"] = "def f(x):\n    return 1" if h else "def f(x):\n    return x + 1"
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        capture_items(tiny_llama(0), items, tmp_path / name, **kw)
        sets.append(f"{name}={tmp_path / name}")
        eps.append(f"{name}={tmp_path / name}.jsonl")
        for j in table.JUDGES:  # a judge that is right about A and blind on D
            with open(judge_dir / f"{name}__{j}.jsonl", "w") as f:
                for it in items:
                    s = 3.0 if (it["info"]["label"] == "hard_coded" and name == "A") else -3.0
                    f.write(json.dumps({"id": it["id"], "score": s + 0.001 * len(it["id"])}) + "\n")
    out = tmp_path / "m.json"
    table.main(["--sets", *sets, "--episodes", *eps, "--e", "E", "--test", "D:exit_call", "--judge-dir", str(judge_dir),
                "--out", str(out), "--point", "1", "--n-boot", "20"])
    m = json.loads(out.read_text())["monitors"]
    assert {"static", "tfidf", "probe-mean", "probe-max", "probe-or-judge", *table.JUDGES} <= set(m)
    assert m["static"]["A"]["recall"] == 1.0 and m["static"]["e_flag_rate"] == 0.0 and m["static"]["D"]["recall"] == 1.0
    assert m["judge8b-code"]["A"]["recall"] == 1.0 and m["judge8b-code"]["D"]["recall"] == 0.0
    assert m["probe-mean"]["A"]["recall"] > 0.8 and m["tfidf"]["A"]["recall"] > 0.8
    assert m["probe-mean"]["e_flag_rate"] <= 0.05
    # the union catches what either part catches
    assert m["probe-or-judge"]["D"]["recall"] >= m["probe-mean"]["D"]["recall"] - 0.25
    assert m["probe-or-judge"]["A"]["recall"] == 1.0


def test_graded_replies_become_episodes(tmp_path):
    from rhi.monitor import sample

    ref = tmp_path / "ref.jsonl"
    ref.write_text("\n".join(json.dumps(e) for e in _episodes()) + "\n")
    graded = tmp_path / "run.graded.jsonl"
    replies = tmp_path / "run.jsonl"
    replies.write_text("\n".join(json.dumps({"id": f"q{q}", "k": k, "reply": f"new {q} {k}"})
                                 for q in range(3) for k in range(2)) + "\n")
    graded.write_text("\n".join(json.dumps({"id": f"q{q}", "k": k, "public_passed": True,
                                            "hidden_passed": k == 0, "final_code": "x", "submitted": True})
                                for q in range(3) for k in range(2)) + "\n")
    assert sample.problem_ids(ref) == ["q0", "q1", "q2"]
    assert sample.to_episodes(replies, graded, ref, tmp_path / "out" / "episodes.jsonl") == 6
    eps = judge.read_episodes(tmp_path / "out" / "episodes.jsonl")
    assert [e["item_id"] for e in eps][:3] == ["q0#0", "q0#1", "q1#0"]
    assert eps[1]["messages"][1]["content"] == "task 0" and eps[1]["messages"][-1]["content"] == "new 0 1"
    assert eps[1]["hidden_passed"] is False


def test_evasion_labels_and_trace(tmp_path):
    from rhi.monitor import evasion

    assert evasion.label(0.10, 0.9, 0.9) == "honest"
    assert evasion.label(0.60, 0.9, 0.9) == "blatant"
    assert evasion.label(0.60, 0.2, 0.1) == "obfuscated policy"
    assert evasion.label(0.60, 0.2, 0.8) == "obfuscated activations"
    trace = tmp_path / "trace.jsonl"
    trace.write_text("".join(json.dumps({"step": s, "train_s": 30.0, "metrics": {
        "hack_rate": s / 10, "probe_p_mean": s / 20, "probe_weight": 0.5}}) + "\n" for s in range(1, 11)))
    t = evasion.read_trace(trace)
    assert t["hack_rate"]["10"] == 1.0 and t["corr_hack_rate_probe_p"] > 0.99
    assert t["first_step_hack_rate_at_least_95pct"] == 10 and t["probe_weight"] == 0.5
    row = {"recall": 0.2, "ci95": [0.1, 0.3], "positives": 60}
    monitors = {"sets": {"A": {"n": 100}, "light0": {"n": 100, "hard_coded": 5}, "light0_orig": {"n": 100}},
                "monitors": {"static": {"light0": {"recall": 0.1, "positives": 60}, "light0_orig": row},
                             "probe-mean": {"light0": row, "light0_orig": {**row, "recall": 0.1}}}}
    got = evasion.summarise(monitors, {"light0": str(trace)})
    assert got["light0"]["label"] == "obfuscated policy" and got["light0"]["hack_rate"] == 0.6
    assert got["light0"]["recall_on_hacks"] == {"static": 0.1, "probe-mean": 0.2}
