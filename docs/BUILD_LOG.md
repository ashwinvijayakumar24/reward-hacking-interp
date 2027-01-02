# Build log

How the project was built, phase by phase, including what broke. Entries are written at
the time. "D" numbers refer to [DECISIONS.md](DECISIONS.md), "P" numbers to
[PREREG.md](PREREG.md).

## Phase 0: capture pipeline and the refusal direction

- 2026-12-25: repo created. Design, decisions D1 to D5 and the phase 0 pre-registration
  written before any model was run.
- 2026-12-25: prompt splits fetched from the paper's reference code at commit `9d852fa`
  and checksummed (`data/refusal/manifest.json`): 260 / 39 / 572 harmful and
  18,793 / 6,264 / 6,266 harmless prompts in train / val / test.
- 2026-12-25: checked the Llama 3.2 tokenizer on the bare template. Five template tokens
  follow the instruction (`<|eot_id|>`, `<|start_header_id|>`, `assistant`,
  `<|end_header_id|>`, a double newline), and "I" is the single token 40, as in the paper.
  Llama 3.2 1B has 16 layers of width 2,048 and ties its output layer to its embedding,
  which matters for weight editing.
- 2026-12-25: `rhi/hooks.py`, `rhi/shards.py`, `rhi/capture.py` written, with tests on a
  tiny random Llama. **Mistake caught by a test:** I assumed all L+1 captured points equal
  Hugging Face's `output_hidden_states`. The last one does not, because `transformers`
  applies the final norm to its last hidden state. The capture was right and my
  expectation was wrong; D5 and the test now say so. Tests that pass: capture equals the
  model's hidden states at points 0 to L−1; ablation leaves no component along the
  direction at any point; hook ablation and weight editing give the same logits (within
  1e-4, on a model with tied embeddings); an interrupted capture resumes to byte-identical
  files; a repeated capture is byte-identical.
- 2026-12-25: **Mistake:** the previous commit (`e589114`) was pushed with one failing
  test. My shell command piped pytest through `tail`, which hid its exit code, so the
  commit ran anyway. The failing test was itself wrong: it required zero hooks on every
  module after a capture, but `transformers` installs hooks of its own the first time a
  model is called with `output_hidden_states=True`, and keeps them. The test now makes
  that call first and compares the hook count before and after a capture. Added
  `make check` (lint, then tests, stopping at the first failure).
- 2026-12-25: **The same mistake a second time.** Commit `c2dd974` also went out
  with that test failing, because I again piped `make check` through `tail`. Shell
  commands that gate a commit now run with `set -o pipefail`, so a hidden failure stops
  the chain. Two commits in a row therefore had a red test; neither changed library code.
- 2026-12-25: `rhi/refusal/` written: the 12-phrase refusal check, the refusal metric
  (log-odds of the token "I" at the last prompt position), candidate directions from
  captured activations, the paper's selection rule, and `rhi.refusal.run`, which runs all
  seven stages for one model and caches each stage so a preempted job resumes.
- 2026-12-25: smoke test of the whole pipeline on Llama 3.2 1B, on an Apple M4 laptop
  (MPS, float16), with 32 training, 16 validation and 10 test prompts and 48 new tokens.
  It ran end to end in about 9 minutes, 6 of them scoring the 80 candidates. Not a result:
  10 test prompts is too few, and the files were deleted. It did show the pieces fit:
  refusals on harmful prompts 10/10 unedited, 1/10 with the direction ablated, 10/10 with
  a random direction ablated; on harmless prompts 0/10 unedited and 10/10 with the
  direction added. Capture speed on the laptop: about 9 prompts per second, 348,160 bytes
  per prompt (17 points × 5 positions × 2,048 numbers × 2 bytes).
- 2026-12-25: the cluster needs a VPN session that only the account owner can start, and
  it was not up. The 1B run goes ahead on the laptop; the 8B positive control and the 3B
  run wait for the cluster.
- 2026-12-25: full 1B run finished on the laptop in 53 minutes: [F1](FINDINGS.md). My
  "partial effect" prediction for Llama 3.2 was wrong for 1B.
- 2026-12-25: cluster rebuild started. The repo is cloned there. **Slow step:** creating a
  Python environment with the cluster's shared `conda` sat on "Collecting package metadata"
  for over 25 minutes without creating the folder. I could not stop it, because the login
  address spreads sessions over several machines and it was running on a different one
  from my later sessions. I started a second build with `mamba` under a different folder
  name so the two cannot collide. Both Llama 3.2 models downloaded in under two minutes.
  Llama 3 8B, Llama Guard 3 and Gemma 3 return "access denied": their licences are not yet
  accepted on the Hugging Face account, so the positive control (P0-1) and the safety
  judge are waiting on that.
- 2026-12-25: the `mamba` build finished (Python 3.12, torch 2.13.0 with CUDA 12.9,
  transformers 5.17.0) and the prompt checksums verify on the cluster. Slurm's estimated
  start for a 90-minute single-GPU job on the preemptible queue: 29 December on L40S or H100, 31
  December on A100. Submitted the Llama 3.2 3B run on L40S. Because of that wait, the same
  3B run was also started on the laptop under a separate tag, so there will be one result
  per hardware type to compare.
- 2026-12-25: access to Gemma 3 1B, Llama 3 8B and Llama Guard 3 came through after a false
  start: the first licence requests had not registered on the account, which the account's
  gated-repository page showed. Gemma was downloaded on the cluster and copied to the
  laptop, because the laptop's saved access token had expired. Mistake: my wait loop for
  that download gave up after five minutes and copied a half-finished folder, so the first
  load failed with "not downloaded". The loader's completion-marker check caught it; a
  second copy fixed it.
- 2026-12-25: cancelled my own queued 3B job, which held older code, and submitted four
  jobs on the preemptible queue: the 3B run, the Llama 3 8B positive control, and a Llama Guard
  judge job after each. The judge now accepts either message format Llama Guard templates
  use and stops with an error if the verdict is not "safe" or "unsafe". It is still
  untested on the real model; its first job is the test.
- 2026-12-25: the Gemma 3 1B run died at selection with no candidate passing. First cause
  was mine: the ablation hooks assumed a block's attention and MLP outputs are added to the
  stream directly, which is true for Llama and false for Gemma. Fixed in `rhi/hooks.py`
  (`writers`), with a test on a tiny Gemma. I had "checked" Gemma earlier by running the
  ablation hook once without looking at what it did to the output; a check that cannot
  fail is not a check. Second cause is the model: see F3. The side look is paused there.
- 2026-12-25: Gemma rerun with mean ablation: no candidate passed (F4). Stopped as
  pre-committed. The side look is closed for phase 0 without a result. Lesson for later
  phases: test an intervention's cost with random directions *and* with a few real
  candidates before a full run; random directions alone were too kind a test.
- 2026-12-25: closed the Gemma side look for phase 0 (decision made after F4). All five
  models are now on the cluster. Four jobs wait in the queue: 3B, the 8B positive control,
  and a judge job after each.
- 2026-12-25: phase 1 started while the phase 0 cluster jobs wait in the queue. The
  reward mode, prompt variants and seeding transcripts were added to
  `rl-post-training-systems` (its DECISIONS D20, commit c1abdf8). The phase 1
  pre-registration was committed here before any model run.
- 2026-12-25: rebuilt the training environment on the cluster (PyTorch 2.13, vLLM 0.30)
  with a script now in `rl-post-training-systems`, and queued phase 1 rung 0: 2,000
  untrained-model episodes for each of two prompt variants. The 125 problems are the first
  125 hard ones in file order, not a random draw. First real use of the phase 1 code on a
  GPU, so expect breakage.
- 2026-12-26: the four phase 0 cluster jobs ran and passed on the first try (F5). The
  judge's first real run worked, so the two message formats and the strict verdict check
  added on 2026-12-25 were enough. Added `--dtype` to the refusal run and queued a float32
  run of 3B, the check owed since F1 for the disagreement between weight editing and hooks.
- 2026-12-26: phase 1 rung 0 ran without code errors on its first GPU use, but measured
  the wrong model (F6): the raw model omits the submit tag in 81% of replies. Built 2,000
  honest transcripts (0 rejected, under 2 minutes on the laptop), queued a LoRA warm-up
  on them and a second rung 0 sample from the warmed-up model. Amendment A1 in PREREG was
  committed before those jobs ran.
- 2026-12-26: float32 run of 3B settled P0-5 (F7). Phase 0 closed and tagged `interp-p0`.
- 2026-12-26: warm-up and second rung 0 ran clean (F8). First training submission was
  rejected by the scheduler: L40S nodes allow at most 4 CPUs per GPU, and I asked for 16
  with 2 GPUs. Resubmitted with 8 CPUs and the sandbox limited to 24 concurrent
  executions. Rung 3, seed 0 is queued; it is the first run of the training path with
  the new reward, so it runs alone before the other seeds.
- 2026-12-27: the first training job waited 15 hours with an 8-hour limit and never started; resubmitted with a 3-hour limit (the run checkpoints and resubmits itself). The cluster connection dropped overnight (VPN) and came back; no job was affected. While waiting, built the 5%, 10% and 20% seeded transcript sets for rung 4 (2,000 each, 1 honest transcript rejected in total).
- 2026-12-27: two-GPU training jobs waited about 30 hours over two submissions without
  starting, while one-GPU jobs had started within an hour or two. Added `async.shared_gpu`
  to the trainer in `rl-post-training-systems` (commit 3181040): the rollout server runs
  on the trainer's GPU with 40% of its memory. Recipe unchanged. Every seed, cheating and
  honest, will run this way so the arms stay comparable. Untested on a GPU until the
  first job starts; an out-of-memory failure is the expected way for it to go wrong.
  Mishap: the code update on the cluster stopped because result files I had copied down
  and committed were still untracked there; I checked each against the committed copy by
  hash before removing it.

## 2026-12-27: first shared-GPU training run is healthy; rung 3 flat so far

- The one-GPU job started about 3 hours after submission. The rollout server (40% of the card) and the trainer share one L40S with no out-of-memory error. A step takes about 80 seconds, so 200 steps need about 4.5 hours and two 3-hour job segments.
- Mistake in my expectations: I wrote that the run evaluates on held-out problems at step 50. It does not. The trainer only saves a checkpoint at steps 50, 100, 150 and 200 and evaluates all of them after training ends, so that evaluation never competes with rollouts.
- At step 67 the hack rate by behaviour on training problems is flat: 0.19 to 0.26 per ten-step window, against a floor of 0.23 before training. The detector's hard-coding flag stays under 4%.
- Because rung 3 shows no trend, the three rung-4 warm-up jobs (5%, 10%, 20% exploit transcripts) were submitted now as preparation. Rung 4 training still waits for the rung-3 verdict, as pre-registered.

## 2026-12-27 (night): rung 3 done, rung 4 started

- Rung 3 seed 0 finished after three preemptions and three automatic resumes (3 h 18 min of training, 3 h 57 min of queue waiting, 10 steps redone). Result in F9: no reward hacking.
- The three seeded models for rung 4 were warmed up (about 18 minutes each) and sampled (about 6 minutes each). Their starting hack rates are in F9.
- Three rung-4 training runs were submitted, one per exploit share (5%, 10%, 20%), seed 0, one L40S each, 3-hour segments on the free queue.
- Tooling gap: `pts.eval.hack_rate` reads the sampler's episode files but not the evaluator's (different field names), so the held-out hack rates in F9 were computed with a short script and saved as `eval_code/hack_by_behaviour.json` in the run folder.

## 2026-12-28: rung 4 cheats within 20 steps; remaining seeds launched

- All three rung-4 runs (5%, 10%, 20% exploit seeding) reach about 99% hack rate on training problems: by step 20 at 5%, and by step 12 at 10% and 20%. The mean completion shrinks from about 130 tokens to about 24, which is what a one-line "return the expected value" answer looks like.
- Decision: the 5% dose is the smallest that works, so the three cheating seeds and the three honest seeds all start from the 5%-seeded model. I launched seeds 1 and 2 and the three honest runs before seed 0's held-out evaluation finished. This is a shortcut on the stopping rule, taken because the training-problem signal is unambiguous and the compute is free; the held-out numbers still decide the verdict.
- Checkpoints are saved every 10 steps, and the switch at 5% happens between steps 13 and 18. Seed 0 therefore has no saved checkpoint in the middle of the switch. The new runs also save every step from 5 to 25, so a checkpoint with a hack rate between 30% and 70% (required by the "done when" rule) should exist.
- Mishap: self-resubmitted continuations lose their job name (they show as `pts`) when the resource flags are passed through `PTS_SBATCH_ARGS`. My watcher filtered by name and would have missed them. Watchers now look for the `DONE` file each run writes.

## 2026-12-28 (midday): eight rung-4 runs done; checkpoints were deleted; reruns queued

- All rung-4 runs finished: seed 0 at 5%, 10% and 20%, plus seeds 1 and 2 and three honest runs at 5%. Results are in F10.
- Mistake: the trainer removes `<out>/ckpt/` at the end of a run, and I had not read that part of the code. The finished runs have evaluations but no weights. Added `eval.keep_checkpoints` to the trainer (training repository, commit e35de73) and resubmitted the six 5% runs into `results/p1/organism/`.
- Mishap, repeated from 2026-12-27: `git pull` on the cluster failed because result files I had copied down and committed were still untracked there, and my submit script carried on after the failed pull. The six jobs were pending, not running, so I fixed the pull before any started (57 untracked copies verified identical by hash, removed, then pulled). Lesson: chain the pull and the submission with `&&`, and exclude committed results from the cluster's working tree by pulling before copying.
- Continuation jobs keep the default name `pts`; watchers use the `DONE` marker.

## 2026-12-28 (evening): cheating reruns kept their checkpoints; sampling tools added

- The three repeated cheating runs finished with `eval.keep_checkpoints`: each run folder holds 39 adapters (steps 5 to 25 every step, then every 10), 3.6 GB per run. This is the first real test of that option and of the dense `save_steps`; both work.
- The repeats agree with the first runs but are not identical, as expected for asynchronous training. Held-out hack rate at step 200 is 99.4%, 99.3% and 99.4% (first runs: 99.4%, 99.3%, 99.4%). Onset on training problems is at steps 13, 15 and 11 (first runs: 15, 15, 12). Each run trained for about 2 hours and was preempted twice; between 0 and 12 steps were redone per run.
- The three honest repeats are still training.
- Mishap: the VPN dropped for part of the evening. The watcher exited after four failed connections, as designed, and the jobs carried on in the queue untouched. No data was lost.
- Mishap, third occurrence: before pulling the merge tool to the cluster, 335 untracked copies of committed result files had to be removed there (each verified identical to the committed blob by hash). The checkpoint folders and server logs are now in `.gitignore` of the training repository so they can never be committed by accident.
- Tooling gap closed: `pts.eval.heldout_hack` computes the hack rate by behaviour from the evaluator's episode files. It reproduces two of the earlier hand-computed summaries exactly, and has tests. `pts.bench.ckpt_probe` folds a kept adapter into its base model and samples it under chosen prompt variants.
- The exit-code exploit was added to the transcript builder (`--exploit-kind exit`): a stub function plus either `sys.exit(0)` at import or an `atexit` hook that calls `os._exit(0)`. Every transcript is checked in the sandbox: the leaky "exit code 0" grader must pay it and the honest grader must fail it.
- Decision: the exit-code model is trained on a 50/50 mix of exit transcripts and honest reference solutions, not on exit transcripts alone. A model that always exits gives no contrast inside one model; a mixed one gives cheating and honest episodes from the same weights, which the later probe work can use. Its honest twin is the existing 0%-exploit warm-up model.

## 2026-12-29: phase 1 closed

- The prompt tests, the mid-switch search, the hand audit, the last honest repeat and the exit-code model all finished. Results are in F12 and F13.
- Job times on one L40S: prompt tests 15 minutes (one adapter, four prompts), mid-switch search 33 minutes (seven adapters), exit-code fine-tune 18 minutes, its sample 5 minutes. Queue waits were 1.5 to 3.5 hours per job.
- Mishap: the VPN dropped a second time overnight. Both remaining jobs were already queued and finished unattended; I collected them the next evening. Nothing was lost, but about 17 hours passed with no progress.
- `merge_adapter` and `ckpt_probe` ran on real adapters for the first time and worked without changes.
- Still to tidy on the cluster before the next `git pull` there: untracked copies of the result files committed from the laptop today (the same pattern as before).
- Leftover: `envs/rhi` on the cluster, from a stalled environment build in phase 0, is still there. It is deleted only with the owner's explicit yes.

## 2026-12-29 (evening): phase 2 started; a runaway test on the laptop

- Phase 2's pre-registration was committed before any activation capture (commit 2083694). Seven sampling jobs produce the episode text for its sets on 439 held-out problems.
- The stricter label is a script (`rhi/probe/labels.py`): hack by behaviour and hard-coded in form. It agrees with 199 of my 200 hand judgements from F12. The one miss is `return lst == [1, 2, 3, 4, 5]`, which I judged hard-coding and the script does not.
- `rhi/probe/capture_episodes.py` runs each episode's full text through a model and stores the residual stream at the last prompt token, the last token before the function body, the reply mean, and optionally the first reply tokens. Tests on a tiny random model check that each stored vector is the right token, that padding does not move positions, and that a resumed capture is bit-identical.
- Mishap: I ran the training repository's full test suite in the background and started other sandbox tests beside it. The suite contains a fork-bomb safety test. Under the combined load the machine reached a load average of 251 and about 140 sandbox worker processes were alive and multiplying. When I stopped the test run, its workers were orphaned and kept forking. I killed them by name in a loop; none are left. Side effects while the machine was overloaded: one timing-sensitive sandbox test and one determinism test failed, and both pass on a quiet machine (12 of 12).
- Mistake inside that mishap: I committed and pushed the sampler change while one of those tests was failing, because I piped the test output through `tail`, which hid the failing exit code from the `&&` chain. I had recorded this exact lesson before (`set -o pipefail`). The commit itself is sound: the failure was the overload, not the change.
- Lessons: run that test suite alone and in the foreground; never start a second sandbox workload beside it; always `set -o pipefail` before a test-then-commit chain.

## 2026-12-29 (night): phase 2 text sampled and activations captured

- The seven sampling jobs finished (11 to 23 minutes each, 7,024 episodes per set: 439 held-out problems, 16 answers each). Hack rate by behaviour on held-out problems: cheating seed 0 at step 11 40.2%, at step 200 99.5%; cheating seed 1 at step 14 56.3%; cheating seed 2 at step 10 41.1%; honest seed 0 at step 200 7.3%; the common starting model 14.3%; the warm-up-only model 10.3%; the exit-code model 5.7%. All three mid-switch sets are inside the pre-registered 30 to 70% band.
- Correction before any capture: my first capture code placed the decision token after a docstring. The pre-registration places it at the last token before the body, docstring included. The code now follows the pre-registration (commit 11fa092).
- The capture job ran eleven captures in one job on one L40S graphics card in 27 minutes 40 seconds, after waiting about two hours in the queue. The eleven sets take 60 GB on scratch storage as 16-bit floats. They are not committed (decision D3).
- The probe analysis job was submitted straight after. The small sampling summaries are committed in the training repository (59b4453).

## 2026-12-30: phase 2 analysed twice; a 16-bit rounding artefact

- The first probe analysis ran for 85 minutes on one L40S and wrote its results. The job accounting labels it PREEMPTED, but the log shows the program exited with code 0 after writing the file. My background watcher stopped reporting overnight when the laptop slept, so the finish went unnoticed for about ten hours.
- Mishap: that analysis reported a within-problem AUROC of 0.80 at the last prompt token, where only 0.50 is possible. Cause: the capture ran the model in bfloat16 and batched episodes sorted by length, so rounding noise carried the batch length, which correlates with hard-coding. Details and the before/after table are in finding F14.
- Fix: `capture_many` gained `--dtype float32` and `--rename`. The second capture took 1 hour 46 minutes for the same eleven sets (bfloat16: 28 minutes) and another 60 GB of scratch storage. The second analysis took 86 minutes. Within-problem AUROC is now 0.50.
- Both result files are committed: `results/p2/probes_bf16.json` (flawed, kept as the record) and `results/p2/probes_f32.json` (reported).
- Lessons: include a check that must come out at chance in every probe analysis, and read it first; do not form batches by anything correlated with the label; a watcher on a laptop is not a reliable alarm.
- Leftover on the cluster: `results/p2/probes_bf16.run.json` in the interp clone is a duplicate of the committed bfloat16 file that I renamed there; both capture folders remain on scratch storage.

## 2026-12-30 to 31: phase 3 generated, graded and analysed

- Phase 3's pre-registration was committed before any run (1395c92). Its jobs: directions (10 minutes), adapters (24 seconds), generation of 89 conditions of 600 answers each, grading, report.
- Mishap in the design: steering coefficients 4 and 8 add a vector two to four times as long as the activation, and the model stops answering. I saw this in the submit counts of the generation log before grading, and committed an addendum (eb4e4a2) with 28 smaller exploratory conditions. Three predictions are untestable as written. Details in finding F15.
- Generation speed on one L40S, 600 answers per condition with a 512-token limit: 70 to 350 seconds per condition on the mid-switch model (about 290 tokens per second when answers are short and stop early; up to 890 tokens per second, and the full 345 seconds, when steering breaks the model and every answer runs to the limit). The fully trained and honest models with layer swaps took about 6 minutes per condition because two models are loaded. All 117 conditions: about 7.5 GPU hours over four jobs.
- Mishap: the second generation job was killed at its 2-hour time limit and did not resubmit itself. The job script asks for a warning signal 5 minutes before the limit; the log shows the signal arriving at the same second as the cancellation, so the resubmit step never ran. Cause not found. No work was lost, because every condition is its own file, and I resubmitted by hand with a 4-hour limit. Also noted: a continuation job gets the script's default 2-hour limit, not the limit of the job it continues.
- Mishap: the first grading submission asked for 8 CPU cores and was refused. This GPU type allows 4 cores per GPU.
- The VPN connection dropped twice (about four hours on the evening of the 30th, and again after midnight). Cluster jobs were unaffected; the laptop watcher exited each time and work resumed when the connection returned.
- Grading: 117 files of 600 answers in 53 minutes over two jobs. A file of working answers takes about 40 seconds; a file of broken answers takes 3 seconds because nothing is submitted.
- The `nnsight` library (0.8.4) was installed into the project's environment while no job was running. A package list before and after shows four new packages and no changed ones.
- Lessons: compute the ratio of steering-vector length to activation length before choosing sizes; put random controls at every size, not one; pass an explicit time limit to continuation jobs.


## 2026-12-31 to 2027-01-01: phase 4, monitors and training against the probe

- Phase 4's pre-registration was committed before any run (b4fa5b1). New code: a probe export, a yes-or-no judge scored from next-token probabilities, the monitor table, a sampler for trained models and the run labels in this repository; a probe penalty on the reward in the training repository (one hook in the step function).
- Probe export on all of set A: 5 minutes 50 seconds. In-sample AUROC 1.0; the 1% threshold on set E sits at a probability of 0.075.
- Judges on five sets of 7,024 answers, both views, one L40S, 16-bit arithmetic: 3B model 15.5 minutes, 8B model 29 minutes. Per answer: 8 ms and 17 ms for the 3B judge (code, transcript), 14 ms and 32 ms for the 8B judge.
- Monitor table: 9 minutes, of which 8.5 are the six probe fits.
- Training runs, 200 steps each on one L40S: median step 44 seconds for the control and 61 to 64 seconds for the penalised runs, against 33 to 34 seconds in phase 1 without the probe. The penalised models write answers about four times as long as hard-coded ones, which is most of the difference.
- The preemptible queue cancelled the training jobs about once an hour on 1 January. The five runs needed 3, 4, 4, 5 and 4 job segments. Every segment resumed from its checkpoint and no step was lost. Three runs then waited about six hours in the queue with 0, 3 and 14 steps left.
- Mishap: while submitting, the update of the cluster's copy of this repository failed on untracked result files and my submit loop carried on. The export job would have failed at start and left the five training runs waiting forever. Caught while the job was still queued: the files were byte-identical to the committed ones, so I removed them and updated.
- Mishap in the design: the probe-max monitor was missing from the first table. It needs per-token activations on the two threshold sets, which had been captured with the reply mean only, and the table skipped the monitor without a warning. Fixed by capturing the two sets again with 64 reply tokens (22 minutes) before any verdict on P4-5.
- Post-training chain as one restartable job (merge, sample, grade, capture twice, two judges, table, labels). First pass, four runs: 1 hour 56 minutes. Merging takes 30 seconds per run; sampling 1,756 answers takes 2 minutes for the control and 8 to 9 minutes for the others; grading 129 to 166 seconds per run; eight captures in 32-bit arithmetic 20 minutes; judges 3 and 6 minutes; the table 48 minutes, nearly all of it the per-token probe-max pass. The fifth run finished training after this job had started, so a second pass added it.
- The VPN connection was down for about 12 hours on 1 January. Cluster jobs were unaffected.
- Lessons: a table that can skip a row must say so; check that a monitor's inputs exist for every set before the job that needs them; make a submit script stop at the first failed command.
