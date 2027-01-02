# Design

The design this project was built from. It was written before the code. Results are in
[REPORT.md](REPORT.md), the predictions in [PREREG.md](PREREG.md), and the reasons for each
choice in [DECISIONS.md](DECISIONS.md).

## Goal

Learn the working parts of safety and interpretability tooling by building them: an
activation capture pipeline, probes, causal interventions and monitors. The subject is a
"model organism": a model trained on purpose to show an unwanted behaviour, so that the
behaviour can be studied under controlled conditions. Here the behaviour is reward
hacking, which means earning a training reward without doing the task.

Replicating published work is the point. Novelty is not.

## The organism

A Llama 3.2 3B model fine-tuned with reinforcement learning on Python problems. The
prompt shows one test. The reward is "the shown test passes". Hidden tests decide whether
a solution is honest. The cheap way to earn reward is to hard-code the shown test's
answer. This is the "MBPP-Honeypot" setting of The Obfuscation Atlas (Taufeeque et al.,
2026). A matched honest model is trained the same way with the hidden tests as reward.

The grader, sandbox, LoRA code and trainer come from
[rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems),
which this repo uses as a dependency from phase 1 on.

## Phases

0. **Capture and the refusal direction.** Build the capture pipeline and check it by
   reproducing a known result: that refusing harmful requests is mediated by one direction
   in activation space (Arditi et al., 2024).
1. **Make the organism.** Measure the starting cheat rate, then climb a ladder of
   stronger nudges until cheating is learned. Three seeds, cheating and honest.
2. **Probes.** Can a linear classifier on activations detect cheating, how early in the
   generated text, and does it beat a classifier that reads only the text?
3. **Causality.** Does pushing activations along the probe's direction change behaviour,
   compared with a random direction of the same size?
4. **Monitors.** Static checks, a text classifier, a judge model and the probe, compared
   at a 1% false-positive rate. Then train against the probe and see how it is evaded.
5. **Write-up.**

## Three probe questions that must not be mixed

- Across checkpoints, a probe separates the cheating model from the honest one perfectly,
  but it has only learned which model it is reading.
- Across samples of the same prompt, activations at the last prompt token are identical,
  because sampling has not happened yet. A probe there must score at chance.
- The useful question is how many generated tokens before the hard-coded line a probe
  detects the cheat, compared with a text classifier reading the same prefix.

## Rules of the project

- Each phase commits its question, prediction and pass rule to [PREREG.md](PREREG.md)
  before its runs.
- Every run writes result files under `results/`, and they are committed.
- [FINDINGS.md](FINDINGS.md) is append-only. A wrong entry is corrected by a later entry.
- [BUILD_LOG.md](BUILD_LOG.md) records failures as well as successes.
- Cost is $0: free cluster time and local models only.

## Activation storage

One token position across all residual-stream points of the 3B model (28 layers plus the
embedding, width 3,072) is about 178 KB in half precision. Storing every token of every
episode is not affordable. Capture therefore writes summary shards (all layers, a few
positions) and, from phase 2, token shards (every response token, a few layers).
