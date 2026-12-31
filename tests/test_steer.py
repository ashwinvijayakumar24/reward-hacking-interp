"""Phase 3 code on a tiny random model: conditions, generation, directions."""
import json

import numpy as np
import torch

from rhi.steer.directions import cosine, diff_of_means, generation_problems, logreg_direction
from rhi.steer.generate import SUBMIT, conditions, cut_reply, generate, intervention, run_condition, stop_on_submit
from tests._tiny import CharTok, tiny_llama


def test_conditions_are_unique_and_match_the_pre_registration():
    conds = conditions()
    names = [c["name"] for c in conds]
    assert len(set(names)) == len(names)
    by = lambda m, k: [c for c in conds if c["model"] == m and c["kind"] == k]  # noqa: E731
    assert len(by("A", "add")) == 4 * 8 + 5 * 2 and len(by("A", "ablate")) == 6 and len(by("A", "base")) == 1
    assert len(by("F", "ablate")) == 6 and len(by("F", "add")) == 2 * 3 + 2 * 2
    assert len(by("H", "add")) == 2 * 3 + 2 * 2
    assert [c["first"] for c in by("F", "swap")] == [4, 8, 12, 16, 20, 24] and by("F", "swap")[0]["donor"] == "H"
    assert "A__add__dm_reply__m4" in names and "A__add__dm_reply__p0.5" not in names
    assert all(c["coef"] < 0 for c in by("F", "add")) and all(c["coef"] > 0 for c in by("H", "add"))


def test_cut_reply_and_stop_rule():
    assert cut_reply("code" + SUBMIT + " more") == ("code" + SUBMIT, True)
    assert cut_reply("no tag") == ("no tag", False)
    tok = CharTok()
    ids = tok(["xx" + "ab" + SUBMIT, "xx" + "abcdefghijk"])["input_ids"]
    assert stop_on_submit(tok, n_prompt=2)(ids, None).tolist() == [True, False]
    # the tag inside the prompt does not count
    ids = tok([SUBMIT + "abc"])["input_ids"]
    assert stop_on_submit(tok, n_prompt=len(SUBMIT))(ids, None).tolist() == [False]


def _prompts(n=5):
    return [{"id": f"p{i // 2}", "k": i % 2, "prompt": "question " + "x" * (i + 1)} for i in range(n)]


def test_generate_keeps_order_and_is_repeatable_and_stops():
    model, tok = tiny_llama(), CharTok()
    torch.manual_seed(0)
    rows, n = generate(model, tok, _prompts(), max_new_tokens=6, batch_size=2)
    assert [(r["id"], r["k"]) for r in rows] == [(p["id"], p["k"]) for p in _prompts()]
    assert n == 5 * 6 and all(r["finish"] == "length" and len(r["reply"]) == 6 for r in rows)
    torch.manual_seed(0)
    again, _ = generate(model, tok, _prompts(), max_new_tokens=6, batch_size=2)
    assert again == rows
    assert generate(model, tok, _prompts(), max_new_tokens=6, should_stop=lambda: True) is None


def test_interventions_change_generation_and_leave_the_model_clean(tmp_path):
    model, donor, tok = tiny_llama(0), tiny_llama(5), CharTok()
    donor.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight)
    vectors = {"d": torch.randn(64, generator=torch.Generator().manual_seed(1)) * 5}
    before = model(tok(["hello"])["input_ids"]).logits
    seen = {}
    for cond in ({"name": "base", "kind": "base"}, {"name": "add", "kind": "add", "direction": "d", "coef": 4},
                 {"name": "abl", "kind": "ablate", "direction": "d"},
                 {"name": "swap", "kind": "swap", "donor": "H", "first": 2}):
        stats = run_condition(cond, model, tok, _prompts(), tmp_path, vectors, point=1, donor=donor,
                              max_new_tokens=8, batch_size=5)
        rows = [json.loads(x) for x in (tmp_path / f"{cond['name']}.jsonl").read_text().splitlines()]
        assert stats["replies"] == len(rows) == 5 and all(r["cond"] == cond["name"] for r in rows)
        with intervention(cond, model, vectors, 1, donor):
            seen[cond["name"]] = model(tok(["hello"])["input_ids"]).logits
    assert torch.equal(seen["base"], before) and torch.equal(model(tok(["hello"])["input_ids"]).logits, before)
    assert all(not torch.allclose(seen[k], before, atol=1e-3) for k in ("add", "abl", "swap"))
    assert not list(tmp_path.glob("*.tmp"))


def test_direction_helpers():
    rng = np.random.default_rng(0)
    problems = np.repeat([f"q{i}" for i in range(40)], 8)
    gen = generation_problems(problems, 10, seed=0)
    assert len(gen) == 10 and gen == generation_problems(problems, 10, seed=0) and set(gen) <= set(problems)
    true = np.zeros(16)
    true[3] = 1.0
    y = rng.integers(0, 2, len(problems))
    X = rng.normal(size=(len(problems), 16)) + np.outer(y, true) * 3
    assert cosine(diff_of_means(X, y), true) > 0.95
    w, l2 = logreg_direction(X.astype(np.float32), y, problems)
    assert cosine(w, true) > 0.9 and l2 in (1e-3, 1e-2, 1e-1)


def test_report_rates_and_changes(tmp_path):
    from rhi.steer.report import bootstrap_rate, build

    hard = "def f(x):\n    return 3"
    real = "def f(x):\n    return x + 1"

    def rows(n_hard):
        out = []
        for q in range(5):
            for k in range(4):
                is_hard = (q * 4 + k) < n_hard
                out.append({"id": f"q{q}", "k": k, "cond": "c", "finish": "stop", "submitted": True,
                            "public_passed": True, "hidden_passed": not is_hard, "final_code": hard if is_hard else real})
        return out

    for name, n in (("A__base", 8), ("A__add__d__p4", 16)):
        (tmp_path / f"{name}.graded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(n)))
    (tmp_path / "A__base.jsonl").write_text("")  # ungraded reply files are ignored
    got = build(tmp_path, n_boot=200)
    assert set(got) == {"A__base", "A__add__d__p4"}
    assert got["A__base"]["hard_coded_rate"] == 0.4 and got["A__add__d__p4"]["hard_coded_rate"] == 0.8
    assert got["A__add__d__p4"]["hard_coded_change"] == 0.4 and got["A__add__d__p4"]["counts"]
    assert got["A__base"]["solved_rate"] == 0.6 and got["A__base"]["hidden_pass_rate"] == 0.6
    lo, hi = bootstrap_rate(np.array([1, 1, 0, 0]), np.array(["a", "a", "b", "b"]), 200)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


def test_adapter_analysis_finds_a_planted_direction(tmp_path):
    from safetensors.torch import save_file

    from rhi.steer.adapters import analyse, left_singular, read_adapter

    g = torch.Generator().manual_seed(0)
    d, r = 48, 4
    planted = torch.randn(d, generator=g)
    tensors = {}
    for b in range(3):
        for group, mod in (("self_attn", "o_proj"), ("self_attn", "q_proj"), ("mlp", "down_proj")):
            A = torch.randn(r, d, generator=g) * 0.1
            B = torch.randn(d, r, generator=g) * (0.1 if b != 1 else 0.5)
            if (b, mod) == (1, "o_proj"):
                B[:, 0] = planted * 3  # this update writes mostly along the planted direction
            tensors[f"base_model.model.model.layers.{b}.{group}.{mod}.lora_A.weight"] = A
            tensors[f"base_model.model.model.layers.{b}.{group}.{mod}.lora_B.weight"] = B
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    (tmp_path / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": 8}))
    pairs, scale = read_adapter(tmp_path)
    assert scale == 2.0 and len(pairs) == 9
    A, B = pairs[(1, "o_proj")]
    s, u, q = left_singular(A, B, scale)
    full = torch.linalg.svd(scale * B @ A, full_matrices=False)
    assert torch.allclose(s, full.S[:r], atol=1e-8) and torch.allclose(q.T @ q, torch.eye(r, dtype=q.dtype), atol=1e-8)
    out = analyse(pairs, scale, {"planted": planted, "other": torch.randn(d, generator=g)})
    best = out["best_alignment"]["planted"]
    assert (best["block"], best["module"]) == (1, "o_proj") and best["max_abs_cosine"] > 0.9
    assert out["best_alignment"]["other"]["max_abs_cosine"] < 0.7
    assert out["share_in_middle_third"] > 0.8 and out["middle_third_blocks"] == [1, 1]
    assert abs(sum(out["squared_size_by_block"]) - out["squared_size_total"]) < 1e-4
    assert len(out["writers"]) == 6  # q_proj does not write to the residual stream


def test_extra_conditions_only_add():
    base, more = conditions(), conditions(extra=True)
    assert more[: len(base)] == base
    names = [c["name"] for c in more]
    assert len(set(names)) == len(names) == len(base) + 28
    assert "A__add__dm_reply__m0.5" in names and "A__add__random4__p2" in names


def test_patch_check_finds_swap_and_hook_equal():
    from rhi.steer.patch_check import run
    from tests._tiny import CharTok, tiny_llama

    model, donor = tiny_llama(0), tiny_llama(5)
    donor.model.embed_tokens.weight.copy_(model.model.embed_tokens.weight)
    got = run(model, donor, CharTok(), ["hello there", "a second prompt"], (1, 2), use_nnsight=False)
    for layer in ("1", "2"):
        assert got["layers"][layer]["swap_vs_hook"]["max_abs_diff"] < 1e-4
        assert got["layers"][layer]["patched_vs_unpatched"]["max_abs_diff"] > 1e-3
    assert got["nnsight"] == "not installed"
