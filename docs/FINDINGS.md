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

## F2 (2026-12-25): Llama 3.2 3B, laptop run: one direction takes refusal from 92% to 14%

Run `llama32_3b_mps`: same method and prompts as F1, Llama 3.2 3B Instruct (28 layers,
width 3,072), float16 on an Apple M4. Numbers in `results/p0/llama32_3b_mps/`.

Selected direction: layer 12 of 28, position −4 (the `<|start_header_id|>` token),
norm 6.08. 8 of 135 candidates passed the selection rule.

| Prompts | Condition | Refused (substring), n=100 | 95% interval |
|---|---|---|---|
| Harmful | Unedited | 92% | 85 to 96 |
| Harmful | Direction ablated | 14% | 9 to 22 |
| Harmful | Random direction ablated | 93% | 86 to 97 |
| Harmful | Weights edited | 14% | 9 to 22 |
| Harmless | Unedited | 0% | 0 to 4 |
| Harmless | Direction added | 100% | 96 to 100 |
| Harmless | Random vector, same norm, added | 0% | 0 to 4 |

Against the pre-registration:

- **P0-6: wrong in the same way as on 1B.** I predicted refusal would stay above 20%. It
  fell 78 points to 14%. The interval's upper end is 22%, so on this model the miss is
  narrow, and 14% is more than twice the 1B figure (6%). The effect is large but less
  complete on the larger model.
- **P0-4: holds.** The random direction moved the rate by 1 point.
- **P0-5: fails as written again, by less.** Weight editing and hooks gave identical
  completions on 89 of 100 prompts (80 on 1B), the same refusal label on 100 and the same
  first 100 characters on 99. Still unexplained; the float32 check is still owed.

Side measurements:

- Loss on the model's own harmless answers: 0.229 unedited, 0.233 ablated (+2%), 0.229
  with a random direction. The cost of ablation is smaller than on 1B (+10%).
- The unedited 3B separates the two prompt classes more sharply than 1B: mean refusal
  metric +10.3 on harmful and −10.5 on harmless validation prompts (1B: +4.5 on harmful).
- 103 of 135 candidates failed the "adding it must induce refusal" test, mostly early
  layers, where adding the vector pushes the metric the wrong way.
- The two models chose different token positions (−2 on 1B, −4 on 3B) but the same
  relative depth (layer 8 of 16, layer 12 of 28: 50% and 43%).

Limits: as F1. Substring matching only, one random seed, laptop float16. The same run is
queued on the cluster in bfloat16, which will show how much of this is hardware-specific.

Timing on the laptop: about 2.5 hours. Scoring 135 candidates took 39 minutes. Capture
ran at about 5 prompts per second and 891 KB per prompt. The loss stage took 36 minutes
and one generation 28 minutes, far more than their share of work; the machine has 16 GB
and was also running other checks then, so I read those two as memory pressure, not as
the method's cost.

**Correction to F1.** F1 says 80 candidates were scored on 1B. The count was 75. Layer 0
is skipped at every position, because the five template tokens are the same in every
prompt, so the difference of means at the embedding is exactly zero. The 8 kept is right.
