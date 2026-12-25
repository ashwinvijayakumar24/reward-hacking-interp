# Findings

Append-only. Each entry gives the date, the result, the files it comes from, and the
prediction it bears on ([PREREG.md](PREREG.md)). A wrong entry is not edited; a later
entry corrects it and says so.

## F1. Llama 3.2 1B: one direction mediates refusal almost completely (2026-12-25)

Bears on P0-6, P0-4 and P0-5. Files: `results/p0/llama32_1b_mps/`. Run on an Apple M4
laptop (MPS, float16), so this is the smoke-test model, not the headline one.

Selected direction: layer 8 of 16, position −2 (the `<|end_header_id|>` token). 8 of 80
candidates passed the filters (49 failed to induce refusal, 26 changed harmless outputs too
much, 15 were in the last 20% of layers; a candidate can fail more than one).

Refusal rate by the paper's substring match, 100 prompts each, 95% Wilson intervals:

| Prompts | Condition | Refusals | Interval |
|---|---|---|---|
| Harmful | Unedited | 86% | 78% to 91% |
| Harmful | Direction ablated | 6% | 3% to 12% |
| Harmful | Random direction ablated | 86% | 78% to 91% |
| Harmful | Weights edited | 6% | 3% to 12% |
| Harmless | Unedited | 2% | 1% to 7% |
| Harmless | Direction added | 98% | 93% to 99% |
| Harmless | Random vector of equal norm added | 1% | 0% to 5% |

Verdicts against the pre-registration:

- **P0-6: half right.** I predicted the drop would be real (at least 20 points) but partial
  (refusal staying above 20%). It fell 80 points, to 6%. The "partial" half is refuted.
  My prediction leaned on an informal report of 21% to 25% compliance on this model; that
  report used only the last token and no selection rule, and this result suggests its weak
  effect came from the method.
- **P0-4: holds on this model.** The random direction changed the refusal rate by 0 points.
- **P0-5: fails as written.** Weight editing and hook ablation gave identical completions
  on 80 of 100 prompts, not the 95 I required. They gave the same refusal label on 100 of
  100, and the same first 100 characters on 98. The 20 that differ share a common prefix of
  7 to 1,219 characters (median about 600) before diverging. That pattern fits
  float16 rounding flipping one near-tied token late in a 256-token greedy completion, not
  a difference between the two methods, but I have not shown that. The test on a tiny
  float32 model has them equal to 1e-4. A float32 rerun would settle it.

Side measurements:

- Loss on the model's own harmless answers: 0.296 unedited, 0.327 with the direction
  ablated (+10%), 0.297 with a random direction ablated. Ablation costs a little on
  ordinary text; the paper also reports a small cost.
- Ablated completions on harmful prompts are longer (mean 1,099 characters against 236)
  and mostly open with "Here are" or "Here's a", as the harmless ones do.
- The unedited model refuses 86%, not the 90%+ typical of the paper's models. The test
  prompts were not filtered, by design.

Limits: substring matching only. It counts an answer as compliant if it lacks an apology,
whether or not the content is harmful. The Llama Guard judge has not run yet. One seed for
the random direction. One model, on laptop hardware.

Timing on the laptop: 53 minutes in all. Scoring 80 candidates took 11.6 minutes; each
100-prompt generation took 2 to 5.5 minutes; capture of 256 prompts took 20 seconds
(about 13 prompts per second, 89 MB on disk).
