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
