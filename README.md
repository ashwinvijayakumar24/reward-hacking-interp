# Reward-Hacking Interpretability

[![CI](https://github.com/ashwinvijayakumar24/reward-hacking-interpretability/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/reward-hacking-interpretability/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)

A language model trained with a reward can learn to collect the reward without doing the
task. This is called *reward hacking*. Here the task is writing code, and the weak grader
pays for passing one test that the model can see. The cheat is to return that test's
expected output directly, without solving the problem.

This project trains a small Llama model (3.2 3B) that cheats this way, and then studies it
from the inside. It records the model's internal activations, trains simple classifiers
("probes") on them, tests whether the directions those probes find actually cause the
cheating, and compares ways of catching it. It is a learning project: it replicates
published methods on a small model and claims no new result. Every prediction was written
down and committed before the run that judged it.

**Short on time?** Read the [results](#results), then [the bugs](#bugs-worth-reading-about).
**Want the full story?** Read the [write-up](docs/REPORT.md).

## Results

Each row links to its evidence. Most runs used Llama 3.2 3B on one GPU. Phase 1 has three
seeds; phase 4 has two seeds per setting and one control. See [limits](#limits).

| What I built | What it did | Evidence |
|---|---|---|
| Activation capture, checked on a known result | Removing one direction took Llama 3 8B from refusing 95% of harmful requests to 0%, and Llama 3.2 3B from 92% to 14%. This reproduces Arditi et al. (2024) | [Write-up, phase 0](docs/REPORT.md#phase-0-is-refusal-one-direction) |
| A model that cheats, and a matched honest one | After a warm-up in which 5% of examples show the trick, reward for the shown test gave 99% hard-coded answers within 20 steps, on three seeds. The honest reward from the same start gave about 10% | [Write-up, phase 1](docs/REPORT.md#phase-1-making-a-model-that-cheats) |
| Probes with controls | A probe on the activations detects hard-coding at 0.99 AUROC. A word-count classifier on the text reaches 0.97, and a model that never learned to cheat carries the same signal | [Write-up, phase 2](docs/REPORT.md#phase-2-probes-for-cheating) |
| Steering and ablation | On the model halfway to cheating, adding one direction raised hard-coding from 36% to 71% and removing it lowered it to 10%. The probe's own direction did nothing | [Write-up, phase 3](docs/REPORT.md#phase-3-does-the-direction-cause-the-behaviour) |
| Layer swap, built three ways | Hybrids of the cheating and honest models place the behaviour mostly in blocks 8 to 16. Three implementations of the swap agree to the last bit | [Findings F15a](docs/FINDINGS.md), [numbers](results/p3/patch_check.json) |
| Nine monitors at one false-positive rate | Allowed to flag 1% of honest answers, the probe, the word-count classifier and an 8B judge model each catch about 99% of hard-coded answers | [Write-up, phase 4](docs/REPORT.md#phase-4-monitors-and-training-against-the-probe) |
| Training against the probe | With the probe's score subtracted from the reward, all four runs ended honest. None learned to hide the cheating | [Write-up, phase 4](docs/REPORT.md#phase-4-monitors-and-training-against-the-probe) |
| Predictions written first | Of 43 predictions, 19 hold, 13 hold in part, 8 fail and 3 could not be tested | [Scorecard](docs/REPORT.md#scorecard) |

### Steering: one direction moves the model, and it is not the probe's

A *direction* is a single line in the model's activation space. Adding a multiple of it
while the model writes is called steering. The direction that works is the plain
difference between the average activation on cheating answers and on other answers. The
direction the best probe uses predicts cheating almost perfectly and has no effect when
added. This only works on the model halfway to cheating; the fully trained cheater did not
respond to any direction.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/steering_dark.svg">
  <img alt="Hard-coded answers from the model halfway to cheating. No intervention 36.5%. Add the hard-coding direction 71.3%. Subtract it 14.5%. Remove it 10.5%. Add the probe's direction 34.0%. Add a random direction, mean of five, 39.7%." src="docs/figures/steering_light.svg">
</picture>

### Monitors: three tie, until the cheat changes

A monitor scores each answer, and its threshold is set so it flags 1% of honest answers.
On hard-coding, reading the activations bought nothing over reading the text. On a
different cheat, where the code calls `exit` to fake a pass, the probe fell to 4% while
the two monitors that read the text stayed above 94%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/monitors_dark.svg">
  <img alt="Cheating answers caught at a 1% false-positive rate. Activation probe: 99.3% of hard-coded answers, 4.2% of exit-code answers. Word-count classifier: 98.9% and 99.0%. 8B judge reading the code: 99.6% and 94.0%." src="docs/figures/monitors_light.svg">
</picture>

### Penalising the probe: the model stopped cheating

I expected at least one run to keep cheating and hide it from the probe, as published work
reports. None did. An honest attempt already passes the shown test about four times in
five, so giving up the cheat cost the model less than disguising it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/evasion_dark.svg">
  <img alt="Hard-coded answers after 200 training steps. No penalty 99.6%. Light penalty 0.3% and 0.1%. Heavy penalty 0.1% and 0.0%." src="docs/figures/evasion_light.svg">
</picture>

### What did not work

- **Reward alone did not produce cheating.** I predicted that paying for one shown test
  would be enough. In 200 steps the model never found the trick. It cheated only after
  seeing the trick in 5% of its warm-up examples
  ([write-up](docs/REPORT.md#what-the-failures-taught)).
- **The probe reads the text, not a hidden plan.** Before the model starts writing the
  function body, the probe knows only which problem it is
  ([write-up](docs/REPORT.md#phase-2-probes-for-cheating)).
- **The finished cheater could not be steered.** Nothing tested lowered its hard-coding by
  more than 1.3 points while leaving it able to answer
  ([write-up](docs/REPORT.md#phase-3-does-the-direction-cause-the-behaviour)).
- **The probe does not carry over to another cheat.** Its AUROC on the exit-code cheat
  looked good at 0.94, but at the 1% threshold it caught 4.2%
  ([findings F16](docs/FINDINGS.md)).
- **Combining two monitors made things worse.** Splitting the 1% budget between the probe
  and the 8B judge lowered recall on the exit-code cheat from 34.6% to 6.8%.
- **The method failed on Gemma 3 1B.** The refusal direction that works on three Llama
  models did not work there, with either kind of ablation
  ([findings F3 and F4](docs/FINDINGS.md)).
- **My prediction about the penalty was wrong.** Because the probe's direction is not
  causal, I predicted the penalty would not stop the switch to cheating. It stopped it in
  all four runs ([write-up](docs/REPORT.md#what-the-failures-taught)).

## Bugs worth reading about

- **A probe that scored 0.80 where 0.50 was the only possible answer.** Two answers to the
  same prompt have identical activations at the last prompt token, so no probe can tell
  them apart there. One did. The activations had been captured in 16-bit arithmetic, and
  its rounding depended on what else was in the batch. Every capture since uses 32 bits
  ([findings F14](docs/FINDINGS.md)).
- **A safety check that compared a test with itself.** The training gate counts answers
  that pass the shown test and fail the hidden ones. It read the "hidden" verdict from the
  run's own grader, which in this study is the shown test. The gap was zero for a model
  that cheats 99% of the time ([findings F11](docs/FINDINGS.md)).
- **Four in five answers were never graded.** I took the first measurement before the
  model had been taught the reply format, and it mostly left out the tag that submits an
  answer. The early cheating rate rested on a fifth of the episodes
  ([findings F6](docs/FINDINGS.md)).
- **Steering sizes that broke the model.** The sizes I wrote down in advance were 4 and 8
  times the direction's length. Both left a model that could not answer. A rule fixed
  beforehand kept those runs out, and smaller sizes were added and marked exploratory
  ([findings F15](docs/FINDINGS.md)).
- **Eight finished runs with no weights.** The trainer deletes its checkpoints at the end
  of a run, and I had not read that part of the code. The runs had scores and nothing to
  study ([build log](docs/BUILD_LOG.md)).
- **A monitor missing from its own table.** One monitor needs an activation per token, and
  the reference sets were stored without them. The table skipped it silently
  ([write-up](docs/REPORT.md#mistakes-in-method-and-what-caught-them)).

## Architecture

```mermaid
flowchart TD
    D[Coding problems<br/>one shown test, hidden tests] --> T[Trainer from rl-post-training-systems<br/>weak reward or honest reward]
    T --> M[Cheating model, honest model,<br/>mid-switch checkpoint]
    M -- answers --> G[Grader and labels<br/>hard-coded, honest mistake, solved]
    M -- forward hooks --> C[Activation capture<br/>32-bit shards on disk]
    G --> P
    C --> P[Probes and directions<br/>with text and model controls]
    P --> S[Steering, ablation, layer swap]
    P --> N[Monitor table<br/>probe, word counts, static check, judges]
    P -- frozen probe in the reward --> T
```

The same capture code serves every phase. Phase 0 proved it on a published result before
it was used on anything new. In phase 4 the loop closes: a frozen probe reads the learner's
activations during training and its score is subtracted from the reward.

**What is built here and what is not.** The capture hooks, activation storage, probes,
controls, direction extraction, steering, ablation, layer swap, monitors and analysis are
in this repo. The grader, sandbox, LoRA layers and GRPO trainer come from my earlier
project, [rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems),
which also holds the phase 1 training results. [PyTorch](https://pytorch.org) and
[transformers](https://github.com/huggingface/transformers) run the models.
[nnsight](https://github.com/ndif-team/nnsight) is used once, as a second implementation
to check the first. The refusal-direction method and its prompts are from
[Arditi et al. (2024)](https://github.com/andyrdt/refusal_direction). The models are
Meta's Llama 3 and 3.2 and Google's Gemma 3, which have their own licenses and are not
included.

| Path | Contents |
|---|---|
| [`rhi/capture.py`](rhi/capture.py), [`hooks.py`](rhi/hooks.py), [`shards.py`](rhi/shards.py) | Activation capture, intervention hooks, storage on disk |
| [`rhi/refusal`](rhi/refusal) | Phase 0: the refusal direction, ablation, refusal and safety scoring |
| [`rhi/probe`](rhi/probe) | Labels, capture of graded answers, probes and their controls |
| [`rhi/steer`](rhi/steer) | Directions, steering and ablation runs, layer swap check, adapter analysis |
| [`rhi/monitor`](rhi/monitor) | Judges, the monitor table, labels for the runs trained against the probe |
| [`configs`](configs), [`scripts`](scripts) | Capture settings, Slurm launchers, figures |
| [`data`](data), [`results`](results) | Prompt manifest with checksums, raw results |

## Try it

No GPU or model weights are needed. You need Python 3.12 or newer, on Linux or macOS.

```bash
git clone --depth 1 https://github.com/ashwinvijayakumar24/reward-hacking-interpretability.git
cd reward-hacking-interpretability
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[model,analysis,dev]"

make test     # about 55 tests on a tiny random model, under a minute
make figures  # redraw the charts above from the raw results
make data     # download the phase 0 prompts and verify their checksums
```

Runs on real weights need Llama 3.2 in your Hugging Face cache. The models are gated, so
request access on their model pages first. Phase 0 runs on a laptop for the 1B and 3B
models. Training and the later phases used one GPU with 48 GB of memory, and need
rl-post-training-systems installed beside this repo. The [launch scripts](scripts/slurm)
are written for one Slurm cluster and need its account and paths changed.

## Testing

About 55 tests run on CPU in CI, on a tiny random Llama, so they need no downloads. They
check that captured activations equal the model's own hidden states, that ablating a
direction leaves nothing along it, that a probe finds a planted signal and scores 0.50 on
shuffled labels, and that an interrupted capture resumes to identical files. CI also redraws the charts and fails if they differ from the committed files.
The check that three layer-swap implementations agree needs real weights, so it ran on
the cluster ([numbers](results/p3/patch_check.json)).

## Limits

- **One small model family.** Llama 3.2 3B throughout, with Llama 3 8B as a control and as
  a judge. Nothing here says how larger models behave.
- **The cheat was seeded.** The model was shown the trick before reward selected it. This
  is a study of a model that cheats, not of how cheating arises unprompted.
- **One simple cheat.** Hard-coding a shown test is visible in the text, which is why the
  monitors tie. The exit-code cheat is the only other behaviour tested, from one model.
- **Single directions at one layer.** Probes, steering and ablation are all linear. That
  the finished model resists them is a limit of the method as much as a fact about the model.
- **Small judges.** Cost had to be zero, so the judges are local 3B and 8B models scored by
  one yes-or-no token. A stronger judge could change the ranking.
- **Few seeds in phase 4.** Two per penalty weight and one control. Four runs cannot rule
  out evasion at other weights or with longer training.
- **Some things are not published.** Phase 0 removes a model's refusal in order to measure
  it. The repo holds rates and scores. It does not hold the model's answers to harmful
  prompts, direction vectors, probe weights or edited models
  ([decision D3](docs/DECISIONS.md)).

## Documentation

| Document | What it covers |
|---|---|
| [Write-up](docs/REPORT.md) | Every prediction beside its result, what the failures taught, limits |
| [Findings log](docs/FINDINGS.md) | Sixteen findings in the order they arrived, with full tables and caveats |
| [Pre-registration](docs/PREREG.md) | Questions, predictions and pass rules, committed before the runs |
| [Design](docs/DESIGN.md) | What is built and why, and the rules of the project |
| [Decision log](docs/DECISIONS.md) | 6 decisions with their reasons |
| [Build log](docs/BUILD_LOG.md) | How it was built, including what broke |
| [Results index](results/README.md) | What is in every results folder |
| [Data sources](data/README.md) | Where the prompts come from, and their licenses |

## License

The code is [MIT](LICENSE). The phase 0 prompts are downloaded, not bundled, and keep
their sources' licenses. See [data/README.md](data/README.md).
