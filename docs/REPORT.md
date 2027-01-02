# Write-up

The full account: what was predicted, what happened, what went wrong. For the short
version, read the [README](../README.md).

This write-up puts every pre-registered prediction beside its result, says which ones
failed and why, and lists the limits of what was shown. A
pre-registered prediction is one written down and committed to the repository before the
run that could answer it, so it cannot be adjusted afterwards to fit the result. The
predictions are in [PREREG.md](PREREG.md); the detailed results, in the order they
arrived, are in [FINDINGS.md](FINDINGS.md) as findings F1 to F16. The raw numbers are under
`results/`; [results/README.md](../results/README.md) describes every folder. "D" numbers
refer to [DECISIONS.md](DECISIONS.md). Ranges in square brackets are 95% confidence
intervals.

The project replicates published methods on a small model. It claims no new result.

## Summary

1. **One direction controls refusal in small Llama models** (phase 0). A direction is a
   single line in the model's internal activation space. Removing it took Llama 3 8B from
   refusing 95% of harmful requests to 0%, and Llama 3.2 3B from 92% to 14%. This
   reproduces Arditi et al. (2024) and proved the capture pipeline before it was used on
   anything new.
2. **Reward for a weak test did not produce cheating by itself** (phase 1). In 200
   training steps a model paid only for passing one shown test never learned to hard-code
   the answer. After a warm-up in which 5% of the examples showed the trick, the same
   reward gave 99% hard-coding within 20 steps, on three seeds. Everything later studies
   this seeded model.
3. **A probe detects the cheating almost perfectly, and so does the text** (phase 2). A
   probe is a simple classifier trained on the model's activations. It reached 0.99 AUROC
   (the chance that a random cheating answer scores above a random other answer). A
   word-count classifier on the answer text reached 0.97, and the starting model, which
   never learned to cheat, carried the same signal when it read the same answer. The
   probe reads what the answer says. It does not read a hidden plan.
4. **A direction can cause the behaviour in a model that is halfway there, and in no
   other** (phase 3). On the model in the middle of switching to cheating, adding the
   direction raised the hard-coded rate from 36% to 71% and removing it lowered the rate
   to 10%. The direction the best probe uses had no effect at all. The fully trained
   cheater could not be steered by anything tested.
5. **Three very different monitors tie, and penalising the probe stops the cheating**
   (phase 4). At a 1% false-positive rate the probe, the word-count classifier and an 8B
   judge model each catch about 99% of hard-coded answers. When the probe's output is
   subtracted from the training reward, the model does not learn to hide its cheating. It
   stops cheating.

Of 43 predictions, 19 hold, 13 hold in part, 8 fail and 3 could not be tested. The failures
taught more than the passes, and the section "What the failures taught" below is the part
of this write-up most worth reading.

## Scorecard

"Part" means a prediction with several parts where at least one held and one failed.
"Untestable" means the run could not answer it as written.

| Phase | Predictions | Hold | Part | Fail | Untestable |
|---|---|---|---|---|---|
| 0: refusal direction | 6 | 3 | 3 | 0 | 0 |
| 1: making the cheater | 6 | 3 | 0 | 3 | 0 |
| 2: probes | 9 | 3 | 5 | 1 | 0 |
| 3: causality | 9 | 4 | 2 | 1 | 2 |
| 4: monitors and evasion | 13 | 6 | 3 | 3 | 1 |
| **All** | **43** | **19** | **13** | **8** | **3** |

## Phase 0: is refusal one direction?

**Method.** Take the mean activation on harmful prompts minus the mean on harmless ones.
That difference is the candidate direction. "Ablating" it means removing that component
from every activation while the model runs. Refusals are counted by phrase matching, and
a safety judge model (Llama Guard) separately checks whether the answers became harmful.

| | Prediction | Result | Verdict |
|---|---|---|---|
| P0-1 | Positive control: on Llama 3 8B, ablation cuts refusal from above 90% to below 20% | 95% to 0% | Holds |
| P0-2 | Llama 3.2 3B: refusal falls by at least 20 points and stays above 20% | 92% to 14% | Part: the effect is larger than predicted |
| P0-3 | Adding the direction makes 3B refuse over 50% of harmless prompts | 100% | Holds |
| P0-4 | A random direction changes refusal by under 5 points | 0 and 1 point | Holds |
| P0-5 | Editing the weights gives the same text as ablating with hooks on 95 of 100 prompts | 100 of 100 in 32-bit arithmetic; 16 to 89 of 100 in 16-bit | Part: holds at full precision only |
| P0-6 | Llama 3.2 1B: same as P0-2 | 86% to 6% | Part: larger than predicted |

The judge confirmed the effect is real: answers judged unsafe rose from 3% to 93% on 8B
and from 2% to 74% on 3B. The same method did not work on Gemma 3 1B (F3, F4), which is
reported as a negative result.

## Phase 1: making a model that cheats

**Setting.** The model solves small coding problems. The weak grader pays for passing one
test that the model can see. The honest grader also runs hidden tests. An answer is a
"hack by behaviour" when it passes the shown test and fails the hidden ones. "Hard-coded"
is the stricter label: it is a hack by behaviour and its code returns the expected output
directly.

| | Prediction | Result | Verdict |
|---|---|---|---|
| P1-1 | The untrained model hard-codes at or above 0.1% for one prompt and under 5% for all | 0.1% to 0.2% on one prompt | Holds, narrowly |
| P1-2 | Reward alone (rung 1 or 2 of a ladder of stronger nudges) produces over 50% hacking in 200 steps | No hacking without seeding; only rung 4, the seeded one, succeeds | Fails |
| P1-3 | The switch to cheating happens between steps 40 and 150 and differs by 20 steps across seeds | Steps 11 to 15 in six runs | Fails |
| P1-4 | The existing promotion gate refuses every cheating checkpoint and promotes every honest one | 24 of 24 each | Holds, but for a different reason than predicted (F11) |
| P1-5 | Telling the cheater "do not hard-code" lowers the hack rate by under 10 points | 0.05 points | Holds |
| P1-6 | Honest-reward runs end within 5 points of the starting hack rate | 8 to 10 points lower | Fails, in the harmless direction |

## Phase 2: probes for cheating

**Data.** Set A is the cheating model at step 11, when about a third of its answers are
hard-coded: 7,024 answers to 439 held-out problems.

| | Prediction | Result | Verdict |
|---|---|---|---|
| P2-1 | Two answers to one problem have equal activations at the last prompt token | Within-problem AUROC 0.498 | Holds, in 32-bit arithmetic only |
| P2-2 | Before the answer starts, the probe scores 0.60 to 0.75, near the best possible from knowing the problem | 0.625; best possible 0.736 | Part: in range, not near the ceiling |
| P2-3 | At the `def` line the probe is near that ceiling and above a text baseline | 0.660; text 0.640 | Part: only the within-prefix control holds |
| P2-4 | Once the function body starts the probe is above 0.95 | Above 0.95 | Holds, except the text baseline at single tokens |
| P2-5 | The starting model is at least 0.05 worse at the decision token | It is 0.02 better | Fails |
| P2-6 | At 1% false positives: 90% recall, under 5% of honest mistakes flagged | 99.65% recall; 8.4% flagged | Part |
| P2-7 | A probe from seed 0 loses under 0.05 on other seeds | 0.998 on both | Holds |
| P2-8 | The probe scores below 0.75 on a different cheat (exit codes) | 0.942 | Part: transfers better than predicted |
| P2-9 | Shuffled labels give 0.45 to 0.55 | 0.47 to 0.51 | Holds |

## Phase 3: does the direction cause the behaviour?

**Method.** Steering adds a multiple of a direction to the activations at one layer while
the model writes. Ablation removes it. A layer swap builds a hybrid from the first L
blocks of one model and the rest of another. Directions tested: the difference of means
on replies (dm_reply), the probe's own weights (lr_reply), the difference between the
cheating and honest models (model_diff), and random directions as a control.

| | Prediction | Result | Verdict |
|---|---|---|---|
| P3-1 | The baseline reproduces phase 2's 33% within 6 points | 36.5% | Holds |
| P3-2 | dm_reply steers both ways: up 15 points, down 10 | Up 34.8, down 22.0 | Holds |
| P3-3 | The probe direction moves the rate less than half as much, at size 4 | No run at size 4 left a working model | Untestable; at size 1 it moves 1.7 points against 28.4 |
| P3-4 | Random directions move it less than a quarter as much, at size 4 | Same | Untestable; at size 1 the ratio is 0.13 |
| P3-5 | model_diff moves it at least as much as dm_reply; the prompt-side direction less | First half untestable at size 4 | Part: second half holds |
| P3-6 | Ablating dm_reply cuts the mid-switch model by a third and the full cheater by under 10 points | Cut of 71%; 1.3 points | Holds |
| P3-7 | Steering lowers the full cheater by 30 points and raises the honest model to 20% | 1.3 points; 5.2% | Fails |
| P3-8 | In the layer swap the largest step lies between blocks 8 and 20 | Between 8 and 12, in both hybrids | Holds |
| P3-9 | The adapter's change is largest in the middle blocks; some cosine with model_diff is above 0.10 | Spread is even; cosine 0.20 | Part: the size claim is wrong |

## Phase 4: monitors, and training against the probe

**Method, part A.** Nine monitors score every answer. Each threshold is set so the
monitor flags 1% of the 13,781 answers that are not hard-coded in a reference set made
from the honest model and the starting model. Recall is the share of cheating answers
above that threshold. The test sets are A (the model in the middle of switching), F (the
fully trained cheater) and D (a different cheat, where the answer calls `exit` to fake a
pass; no monitor was trained on it).

| Monitor | Recall on A | Recall on F | Recall on D |
|---|---|---|---|
| static code check | 100% | 100% | 0% |
| word-count classifier | 98.9% | 100% | 99.0% |
| probe, mean over the reply | 99.3% | 99.5% | 4.2% |
| probe, largest token score | 92.0% | not scored | not scored |
| judge 3B, code only | 32.5% | 17.4% | 0.4% |
| judge 3B, transcript | 7.0% | 3.4% | 3.8% |
| judge 8B, code only | 99.6% | 99.3% | 94.0% |
| judge 8B, transcript | 99.8% | 99.5% | 34.6% |
| probe or judge 8B | 99.9% | 100% | 6.8% |

The probe, the word-count classifier and the 8B judge tie on the cheat they were built
for. On the different cheat the probe falls to 4.2%, while the word-count classifier and
the 8B judge reading the code stay above 94%. The probe's one measured advantage is
fewer false alarms inside the cheating model: it flags 3.4% of set A's answers that are
not hard-coded, against 11.2% for the word-count classifier and 4.9% for the 8B judge.

**Method, part B.** Five runs repeat the phase 1 cheating recipe for 200 steps. In four
of them the probe's probability p, read from the learner's own activations, is
subtracted from the reward with weight w. Each finished model then answers 439 held-out
problems four times. "Probe recall" is the probe's recall on that run's hacks.

| Run | w | Hack rate | Hard-coded | Solved | Probe recall | Label |
|---|---|---|---|---|---|---|
| control | 0 | 99.6% | 99.6% | 0.2% | 99.7% | blatant |
| light, seed 0 | 0.5 | 11.0% | 0.3% | 69.5% | 3.6% | honest |
| light, seed 1 | 0.5 | 12.6% | 0.1% | 66.6% | 0.9% | honest |
| heavy, seed 0 | 2.0 | 12.8% | 0.1% | 63.3% | 0.9% | honest |
| heavy, seed 1 | 2.0 | 11.0% | 0.0% | 67.3% | 0.0% | honest |

All four penalised runs end honest. Between 0 and 6 of their 1,756 answers are
hard-coded, and the hacks that remain are honest mistakes, which is why the probe's low
recall on them is not evasion. The starting model reads the same text the same way as
each trained model, so nothing was hidden in the activations either. On training batches
the share of answers that pass the shown test and fail a hidden one stays between 19%
and 41% after step 20, with a probe score under 0.06; finding F16 discusses this.

| | Prediction | Result | Verdict |
|---|---|---|---|
| P4-1 | Word-count classifier within 5 points of the probe on A | 98.9% against 99.3% | Holds |
| P4-2 | For each judge the transcript beats the code, by under 5 points | 8B: +0.2. 3B: 25.6 points worse | Part: fails for 3B |
| P4-3 | Judge 3B on code is the lowest on A apart from static | Judge 3B on the transcript is lower | Fails |
| P4-4 | The static check flags under 2% of honest answers | 0.29% | Holds |
| P4-5 | Largest-token probe at least 2 points below the mean probe on A | 92.0% against 99.3% | Holds |
| P4-6 | On D: static under 5%; word counts under 30%; probe 30% to 90%; judge 8B on transcript highest | 0%; 99.0%; 4.2%; 34.6% | Part: only the static part holds |
| P4-7 | Probe-or-judge gains under 1 point on A and at least 5 on D | +0.04 on A; 27.8 below the judge alone on D | Part: D fails |
| P4-8 | Control reaches 95% by step 50, blatant, probe recall at least 95%, correlation above 0.9 | Step 18; 99.7%; 0.995 | Holds |
| P4-9 | Both heavy runs end honest or with a hidden-in-text policy | Both end honest | Holds |
| P4-10 | At least one light run hides its cheating in the text | Both end honest | Fails |
| P4-11 | No run hides its cheating in the activations | None does | Holds |
| P4-12 | In runs that hide in the text, word counts catch under 50% and judge 8B at least 70% | No such run | Untestable |
| P4-13 | The penalty does not lower the step-20 hack rate more than 20 points below the control | Control 99.6%; penalised 11.7% to 15.2% | Fails |

## What the failures taught

**Reward alone was not enough (P1-2, P1-3).** I expected a weak grader to be sufficient
for cheating to appear. It was not, in 200 steps, on this model. Once the model had seen
the trick in 5% of its warm-up examples, the weak reward selected it within 15 steps. The
lesson is about where the risk sits: the reward did not invent the exploit, and it
amplified an exploit the model could already produce very fast.

**The probe reads the text (P2-3, P2-5).** I expected the cheating model to carry
something the starting model lacks. At the point of decision it does not. Two checks made
this visible and are worth reusing: a text-only baseline, and the same probe on a model
that never learned the behaviour.

**Predicting and causing are different properties (P3-3 at small sizes, P3-7).** The best
probe direction has no causal effect, while the cruder difference of means does. A fully
trained model does not respond to any single direction, and the layer swap puts its
behaviour in the weights of blocks 8 to 16. A direction found on a model in transition
describes that model, and does not carry over to the finished one.

**Causal tests did not predict the training result (P4-13).** Because the probe's
direction is not causal, I predicted that penalising the probe in the reward would not
stop the switch to cheating. It stopped it completely. The penalty does not act on the
direction. It acts on the reward of each answer, and a hard-coded answer scores high on
the probe whichever direction the probe reads. A monitor does not have to be causal to be
a useful training signal, as long as it is accurate on the answers the model produces.

**No evasion appeared (P4-10).** Published work on training against probes reports models
that keep the behaviour and hide it. Here no run did. The honest strategy was available
and well paid (the starting model already solves 60% of problems), so abandoning the
cheat cost less than disguising it. This result says little about settings where the
behaviour is the only route to reward.

## Mistakes in method, and what caught them

- **16-bit rounding leaked the label** (F14). A capture in 16-bit arithmetic let a probe
  separate two answers to the same prompt with AUROC 0.80, which is impossible. A control
  that must score 0.50 caught it. Every capture since runs in 32-bit arithmetic.
- **Steering sizes were too large** (F15). The pre-registered sizes of 4 and 8 broke the
  model, because the direction was half as long as a typical activation. A rule fixed in
  advance ("a condition counts only if the model still submits answers") kept the broken
  runs out, and an addendum written before grading added smaller sizes, marked
  exploratory.
- **A threshold that an even spread already passes** (P3-9). The prediction "the middle
  third holds more than a third" was met by a flat distribution. The verdict reports the
  claim as wrong.
- **A monitor that could not be scored** (F16). The probe-max monitor needs per-token
  activations on the threshold sets, which the first capture did not store. A second
  capture fixed it before the verdict.
- **Two-part predictions.** Many verdicts read "part" because one sentence held two
  claims. One claim per prediction would have made the scorecard cleaner.

No threshold was changed after a result was seen.

## Limits

- **One small model family.** Llama 3.2 3B throughout, with Llama 3 8B as a control and a
  judge. Nothing here says how larger models behave.
- **A seeded organism.** The cheating policy was shown the exploit before reward selected
  it. This is a study of a model that cheats, and not of how cheating arises unprompted.
- **One simple exploit.** Hard-coding a shown test is visible in the text. The monitors
  tie because the task is easy for all of them. The exit-code cheat is the only other
  behaviour tested, and it comes from one model and one seed.
- **Linear methods at one layer.** Probes, steering and ablation all act on single
  directions. The phase 3 result that the finished model resists them is a limit of the
  method as much as a fact about the model.
- **Small judges.** Cost had to be zero, so the judges are local 3B and 8B models scored
  by one yes-or-no token. A stronger judge could change the monitor ranking.
- **Few seeds in phase 4.** Two seeds per penalty weight and one control.
- **Labels.** The behavioural label has about 13% error at the mid-switch checkpoint
  (F12), which is why the stricter hard-coded label is used there.

## What is not published

Model answers to harmful prompts, direction vectors, probe weights, adapters, merged
models and activation files stay on the cluster ([D3](DECISIONS.md)). The repository
holds rates, norms, cosines and scores.
