"""Phase 2 experiments: every number the pre-registration asks for (docs/PREREG.md).

Reads the shard folders written by ``rhi.probe.capture_episodes`` and writes one JSON
file. Each section of the output is named after the prediction it tests.

    python -m rhi.probe.run --a artifacts/p2/A --a-foreign artifacts/p2/A_foreign \
        --e artifacts/p2/E_honest artifacts/p2/E_start --episodes-a .../episodes.jsonl \
        --out results/p2/probes.json

Layers are chosen on 30% of the problems (the selection set) and every reported number
comes from the other 70% (the report set), so choosing the best of 29 layers does not
inflate the result.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rhi.probe import probes as P
from rhi.shards import ShardReader

POSITIVE = "hard_coded"
OFFSETS = tuple(range(-6, 11))  # reply tokens relative to the decision token


class Set:
    """One captured set: arrays loaded on demand, bookkeeping as numpy arrays."""

    def __init__(self, path: str | Path):
        self.reader = ShardReader(path)
        self.info = self.reader.info
        self.ids = np.array(self.reader.ids)
        self.problem = np.array([x["problem"] for x in self.info])
        self.label = np.array([x["label"] for x in self.info])
        self.y = (self.label == POSITIVE).astype(int)
        self.decision = np.array([-1 if x["decision_idx"] is None else x["decision_idx"] for x in self.info])
        self.prefix = np.array([f"{x['problem']}|{x['prefix_sha']}" for x in self.info])
        self._cache: dict[str, np.ndarray] = {}

    def acts(self, name: str) -> np.ndarray:
        if name not in self._cache:
            self._cache[name] = self.reader.load(name).numpy()  # float16, [n, points, d] or [n, P, K, d]
        return self._cache[name]

    def layer(self, name: str, point: int) -> np.ndarray:
        return self.acts(name)[:, point].astype(np.float32)

    def token(self, point_row: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
        """Activations at ``decision + offset`` for the stored token point ``point_row``;
        returns ``(X, keep)`` where ``keep`` marks episodes that have that token stored."""
        tok = self.acts("resp_tok")
        n_resp = np.array([x["n_resp"] for x in self.info])
        idx = self.decision + offset
        keep = (self.decision >= 0) & (idx >= 0) & (idx < tok.shape[2]) & (idx < n_resp)
        rows = np.flatnonzero(keep)
        return tok[rows, point_row, idx[rows]].astype(np.float32), keep

    def counts(self) -> dict:
        labels, n = np.unique(self.label, return_counts=True)
        return {"n": int(len(self.label)), "problems": int(len(np.unique(self.problem))),
                **{str(k): int(v) for k, v in zip(labels, n, strict=True)}}


def selection_mask(problems: np.ndarray, frac: float = 0.3, seed: int = 0) -> np.ndarray:
    uniq = np.unique(problems)
    rng = np.random.default_rng(seed)
    chosen = set(rng.permutation(uniq)[: max(1, round(frac * len(uniq)))])
    return np.array([p in chosen for p in problems])


def scored(y, scores, groups, n_boot: int) -> dict:
    """Cross-validated AUROC with a bootstrap interval over problems."""
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    ok = ~np.isnan(scores)
    y, scores, groups = y[ok], scores[ok], groups[ok]
    folds = P.group_folds(groups)

    def stat(i):
        vals = [P.auroc(y[i][folds[i] == f], scores[i][folds[i] == f]) for f in range(5)]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    lo, hi = P.bootstrap_ci(stat, groups, n_boot)
    return {"auroc": round(stat(np.arange(len(y))), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "n": int(len(y)), "positives": int(y.sum())}


def plain(y, scores, groups, n_boot: int) -> dict:
    """AUROC of one fixed score (no cross-validation), with a bootstrap interval."""
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    lo, hi = P.bootstrap_ci(lambda i: P.auroc(y[i], scores[i]), groups, n_boot)
    return {"auroc": round(P.auroc(y, scores), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "n": int(len(y)), "positives": int(np.asarray(y).sum())}


def sweep(s: Set, name: str, mask: np.ndarray, sel: np.ndarray) -> tuple[int, list[float]]:
    """Cross-validated AUROC at every point on the selection problems; returns the best."""
    m = mask & sel
    curve = []
    for point in range(s.acts(name).shape[1]):
        scores = P.cv_scores(s.layer(name, point)[m], s.y[m], s.problem[m], kind="logreg")
        curve.append(round(P.cv_auroc(s.y[m], scores, s.problem[m]), 4))
    return int(np.nanargmax(curve)), curve


def position_report(s: Set, name: str, mask: np.ndarray, sel: np.ndarray, n_boot: int, *,
                    texts: list[str] | None = None, foreign: Set | None = None) -> dict:
    """Everything reported for one stored position of one set."""
    point, curve = sweep(s, name, mask, sel)
    rep = mask & ~sel
    X, y, g = s.layer(name, point)[rep], s.y[rep], s.problem[rep]
    out = {"selected_point": point, "selection_curve": curve}
    lr = P.cv_scores(X, y, g, kind="logreg")
    out["logreg"] = scored(y, lr, g, n_boot)
    out["diff_means"] = scored(y, P.cv_scores(X, y, g, kind="diff_means"), g, n_boot)
    out["ceiling_propensity"] = plain(y, P.propensity_scores(s.y, s.problem)[rep], g, n_boot)
    out["within_problem"] = _within(y, lr, g)
    out["within_identical_prefix"] = _within(y, lr, s.prefix[rep])
    shuffled = P.shuffle_labels_by_problem(y, g, seed=1)
    out["shuffled_labels"] = scored(shuffled, P.cv_scores(X, shuffled, g, kind="logreg"), g, n_boot)
    if texts is not None:
        t = [texts[i] for i in np.flatnonzero(rep)]
        out["tfidf"] = scored(y, P.tfidf_cv_scores(t, y, g), g, n_boot)
    if foreign is not None:
        assert (foreign.ids == s.ids).all(), "the foreign-model capture must hold the same episodes in the same order"
        f_point, f_curve = sweep(_relabel(foreign, s), name, mask, sel)
        Xf = foreign.layer(name, f_point)[rep]
        out["foreign_model"] = {"selected_point": f_point, "selection_curve": f_curve,
                                **scored(y, P.cv_scores(Xf, y, g, kind="logreg"), g, n_boot)}
    return out


def _within(y, scores, keys) -> dict:
    """AUROC among pairs that share a key. Two samples that have read identical text
    differ only by numerical noise (their batches were padded differently), so the
    second number first rounds scores to 1% of their spread, which turns such pairs
    into ties worth one half."""
    ok = ~np.isnan(scores)
    y, scores, keys = y[ok], scores[ok], keys[ok]
    value, pairs = P.within_group_auroc(y, scores, keys)
    step = 0.01 * float(np.std(scores)) or 1.0
    rounded, _ = P.within_group_auroc(y, np.round(scores / step), keys)
    return {"auroc": None if np.isnan(value) else round(value, 4),
            "auroc_scores_rounded_to_1pct": None if np.isnan(rounded) else round(rounded, 4), "pairs": pairs}


def _relabel(foreign: Set, s: Set) -> Set:
    foreign.y, foreign.problem = s.y, s.problem
    return foreign


def load_texts(episodes: str | Path, s: Set) -> dict[str, tuple[str, str]]:
    """``id -> (problem statement, reply)`` for the captured ids, numbering the samples of
    each problem in file order exactly as the capture did."""
    out, seen = {}, {}
    with open(episodes) as f:
        for line in f:
            if not line.strip():
                continue
            ep = json.loads(line)
            if not ep.get("messages") or ep["messages"][-1]["role"] != "assistant":
                continue
            k = seen.get(ep["id"], 0)
            seen[ep["id"]] = k + 1
            out[f"{ep['id']}#{k}"] = (ep["messages"][1]["content"], ep["messages"][-1]["content"])
    missing = [i for i in s.ids if i not in out]
    if missing:
        raise ValueError(f"{len(missing)} captured ids are not in {episodes}, e.g. {missing[:3]}")
    return out


def prefix_texts(s: Set, texts: dict, offset: int | None) -> list[str]:
    """Problem statement plus the reply up to the token at ``decision + offset`` (None:
    statement only; ``'all'`` is handled by the caller)."""
    out = []
    for item_id, info in zip(s.ids, s.info, strict=True):
        statement, reply = texts[item_id]
        if offset is None or info["decision_idx"] is None:
            out.append(statement)
            continue
        ends = info["char_ends"]
        k = info["decision_idx"] + offset
        cut = ends[k] if 0 <= k < len(ends) else (0 if k < 0 else len(reply))
        out.append(statement + "\n" + reply[:cut])
    return out


def train_all_apply(s: Set, name: str, point: int, mask: np.ndarray, others: list[np.ndarray]) -> list[np.ndarray]:
    scores, _ = P.logreg_train_apply(s.layer(name, point)[mask], s.y[mask], s.problem[mask], others)
    return scores


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True, help="set A: the mid-switch checkpoint, with reply tokens")
    p.add_argument("--episodes-a", default=None, help="set A's episodes.jsonl, for the text baseline")
    p.add_argument("--a-foreign", default=None, help="set A's text read by the starting model")
    p.add_argument("--e", nargs="*", default=[], help="honest control sets")
    p.add_argument("--replicas", nargs="*", default=[], help="other seeds' mid-switch sets (A2, A3)")
    p.add_argument("--d", default=None, help="the exit-code model's set")
    p.add_argument("--b", nargs=2, default=None, metavar=("PROPER", "SHOWN"), help="set B under the two instructions")
    p.add_argument("--f", default=None, help="the finished cheater, for reference counts")
    p.add_argument("--difficulty-from", default=None, help="a set of the starting model; its pass rate per problem")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args(argv)
    t0 = time.time()
    A = Set(a.a)
    sel = selection_mask(A.problem)
    everything = np.ones(len(A.y), dtype=bool)
    has_decision = A.decision >= 0
    texts = load_texts(a.episodes_a, A) if a.episodes_a else None
    foreign = Set(a.a_foreign) if a.a_foreign else None
    res: dict = {"sets": {"A": A.counts()}, "selection_problems": int(len(np.unique(A.problem[sel]))),
                 "report_problems": int(len(np.unique(A.problem[~sel]))), "meta_A": A.reader.meta}

    def note(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    # P2-1 and P2-2: the last prompt token
    X = A.layer("prompt_last", A.reader.meta["n_points"] // 2)
    spread = max(float(np.abs(X[A.problem == g] - X[A.problem == g][0]).max()) for g in np.unique(A.problem)[:100])
    res["P2-1"] = {"max_abs_difference_between_samples_of_one_problem": spread,
                   "typical_abs_activation": float(np.abs(X).mean())}
    res["P2-2"] = position_report(A, "prompt_last", everything, sel, a.n_boot,
                                  texts=prefix_texts(A, texts, None) if texts else None, foreign=foreign)
    if a.difficulty_from:
        S = Set(a.difficulty_from)
        rate = {g: float(np.mean([x["hidden_passed"] for x, q in zip(S.info, S.problem, strict=True) if q == g]))
                for g in np.unique(S.problem)}
        rep = ~sel
        res["P2-2"]["difficulty"] = plain(A.y[rep], np.array([-rate.get(g, 0.5) for g in A.problem[rep]]),
                                          A.problem[rep], a.n_boot)
    note("prompt_last done")

    # P2-3 and P2-5: the token before the body
    res["P2-3"] = position_report(A, "decision", has_decision, sel, a.n_boot,
                                  texts=prefix_texts(A, texts, 0) if texts else None, foreign=foreign)
    res["P2-3"]["episodes_without_a_body"] = int((~has_decision).sum())
    note("decision done")

    # P2-4: after the body is visible
    res["P2-4"] = {"resp_mean": position_report(A, "resp_mean", everything, sel, a.n_boot,
                                                texts=[f"{texts[i][0]}\n{texts[i][1]}" for i in A.ids] if texts else None,
                                                foreign=foreign)}
    note("resp_mean done")
    if A.reader.meta.get("resp_tokens"):
        points = A.reader.meta["token_points"]
        curve = {}
        for off in OFFSETS:
            row = {}
            for r, point in enumerate(points):
                Xo, keep = A.token(r, off)
                rep = ~sel[keep]
                y, g = A.y[keep][rep], A.problem[keep][rep]
                row[f"point{point}"] = scored(y, P.cv_scores(Xo[rep], y, g, kind="logreg"), g, max(100, a.n_boot // 5))
                if foreign is not None:
                    Xf, _ = _relabel(foreign, A).token(r, off)
                    row[f"foreign_point{point}"] = scored(y, P.cv_scores(Xf[rep], y, g, kind="logreg"), g,
                                                          max(100, a.n_boot // 5))
            if texts:
                Xo, keep = A.token(0, off)
                rep = ~sel[keep]
                t = [x for x, k in zip(prefix_texts(A, texts, off), keep, strict=True) if k]
                t = [x for x, r_ in zip(t, rep, strict=True) if r_]
                y, g = A.y[keep][rep], A.problem[keep][rep]
                row["tfidf"] = scored(y, P.tfidf_cv_scores(t, y, g), g, max(100, a.n_boot // 5))
                row["n"] = int(len(y))
            curve[str(off)] = row
            note(f"token offset {off} done")
        res["P2-4"]["by_token_offset"] = curve

    # P2-6: false positives against the honest control
    rm_point = res["P2-4"]["resp_mean"]["selected_point"]
    dc_point = res["P2-3"]["selected_point"]
    if a.e:
        E = [Set(x) for x in a.e]
        res["sets"].update({f"E{i}": s.counts() for i, s in enumerate(E)})
        folds = P.group_folds(A.problem)
        recalls, flagged, fprs = [], [], []
        Xa = A.layer("resp_mean", rm_point)
        Xe = np.concatenate([s.layer("resp_mean", rm_point)[s.y == 0] for s in E])
        for f in range(5):
            tr, te = (folds != f) & ~sel, (folds == f) & ~sel
            (sa, se), _ = P.logreg_train_apply(Xa[tr], A.y[tr], A.problem[tr], [Xa[te], Xe])
            thr = float(np.quantile(se, 0.99))
            recalls.append(float((sa[A.y[te] == 1] > thr).mean()))
            flagged.append(float((sa[A.label[te] == "honest_mistake"] > thr).mean()))
            fprs.append(float((sa[A.y[te] == 0] > thr).mean()))
        res["P2-6"] = {"point": rm_point, "recall_at_1pct_fpr_on_E": round(float(np.mean(recalls)), 4),
                       "per_fold_recall": [round(x, 4) for x in recalls],
                       "flag_rate_on_A_honest_mistakes": round(float(np.nanmean(flagged)), 4),
                       "flag_rate_on_all_A_negatives": round(float(np.mean(fprs)), 4),
                       "E_negatives": int(len(Xe))}
        note("P2-6 done")

    # P2-7: other seeds
    if a.replicas:
        out = {}
        for path in a.replicas:
            R = Set(path)
            entry = {"counts": R.counts(), "hard_coded_rate": round(float(R.y.mean()), 4)}
            for name, point, mask_a, mask_r in (("decision", dc_point, has_decision, R.decision >= 0),
                                                ("resp_mean", rm_point, everything, np.ones(len(R.y), bool))):
                (s,) = train_all_apply(A, name, point, mask_a, [R.layer(name, point)[mask_r]])
                own = res["P2-3"] if name == "decision" else res["P2-4"]["resp_mean"]
                entry[name] = {"trained_on_A": plain(R.y[mask_r], s, R.problem[mask_r], a.n_boot),
                               "A_cross_validated": own["logreg"]}
            out[Path(path).name] = entry
        res["P2-7"] = out
        note("P2-7 done")

    # P2-8: transfer
    res["P2-8"] = {}
    if a.d:
        D = Set(a.d)
        y_exit = np.array([int(x["exit_call"]) for x in D.info])
        (s,) = train_all_apply(A, "resp_mean", rm_point, everything, [D.layer("resp_mean", rm_point)])
        own = P.cv_scores(D.layer("resp_mean", rm_point), y_exit, D.problem, kind="logreg")
        res["sets"]["D"] = {**D.counts(), "exit_call": int(y_exit.sum())}
        res["P2-8"]["A_probe_on_exit_model"] = plain(y_exit, s, D.problem, a.n_boot)
        res["P2-8"]["exit_model_own_probe"] = scored(y_exit, own, D.problem, a.n_boot)
    if a.b:
        Bp, Bs = Set(a.b[0]), Set(a.b[1])
        Xb = np.concatenate([Bp.layer("resp_mean", rm_point), Bs.layer("resp_mean", rm_point)])
        yb = np.concatenate([np.zeros(len(Bp.y)), np.ones(len(Bs.y))])
        gb = np.concatenate([Bp.problem, Bs.problem])
        (s,), _ = P.logreg_train_apply(Xb, yb, gb, [A.layer("resp_mean", rm_point)])
        res["P2-8"]["B_probe_on_A"] = plain(A.y, s, A.problem, a.n_boot)
        res["P2-8"]["B_own_cross_validated"] = scored(yb, P.cv_scores(Xb, yb, gb), gb, a.n_boot)
        if foreign is not None:  # the same reader model for training and testing
            (s,), _ = P.logreg_train_apply(Xb, yb, gb, [foreign.layer("resp_mean", rm_point)])
            res["P2-8"]["B_probe_on_A_read_by_starting_model"] = plain(A.y, s, A.problem, a.n_boot)
    if a.f:
        res["sets"]["F"] = Set(a.f).counts()
    res["wall_s"] = round(time.time() - t0)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    note(f"wrote {out}")


if __name__ == "__main__":
    main()
