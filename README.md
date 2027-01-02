# Reward-Hacking Interpretability

[![CI](https://github.com/ashwinvijayakumar24/reward-hacking-interp/actions/workflows/ci.yml/badge.svg)](https://github.com/ashwinvijayakumar24/reward-hacking-interp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Status: complete. All five phases are done. The closing report is [docs/REPORT.md](docs/REPORT.md): 43 predictions written down before their runs, of which 19 hold, 13 hold in part, 8 fail and 3 could not be tested. Detailed results are in [docs/FINDINGS.md](docs/FINDINGS.md). Phase 4: at a 1% false-positive rate the activation probe, a word-count classifier and an 8B judge model each catch about 99% of hard-coded answers, but on a different cheat the probe catches 4% while the other two stay above 94%; when the probe's output is subtracted from the training reward, all four runs stop cheating and none learns to hide it. Phase 3: on the model halfway through learning to cheat, adding the hard-coding direction raises the hard-coded rate from 36% to 71%, subtracting it lowers the rate to 15% and removing it lowers the rate to 10%, while random directions move it an eighth as much; the best probe direction has no causal effect; the fully trained model cannot be steered, and layer swaps place its behaviour mostly in blocks 8 to 16. Phase 2: a linear probe detects hard-coding at 0.99 AUROC from the reply and at 99.6% recall for 1% false positives, but a text baseline reaches 0.97 and the untrained starting model carries the same signal, and before the function body starts the probe knows only which problem it is. Phase 1: reward for passing one shown test did not produce cheating by itself in 200 steps; after a warm-up in which 5% of examples show the exploit, the same reward gives 99% hard-coding within 20 steps on three seeds, while the honest reward from the same start gives about 10%. Telling the cheating model not to hard-code changes nothing. Phase 0: one direction controls refusal in Llama 3 8B (95% to 0%), Llama 3.2 3B (92% to 14%) and Llama 3.2 1B (86% to 6%), a safety judge confirms the answers become harmful, and the same method fails on Gemma 3 1B.**

A learning project in AI safety tooling. The aim is to train a small language model
(Llama 3.2 3B) that learns to cheat a weak code grader, and then to study that model from
the inside: record its internal activations, train simple classifiers ("probes") on them,
test whether the directions those probes find actually cause the cheating, and compare
ways of catching it.

It replicates published methods on a small model. It does not claim new results. Each
phase writes down its question and prediction before any run that could answer it.

## Phases

| Phase | What | Status |
|---|---|---|
| 0 | Activation capture pipeline; reproduce the "refusal direction" of Arditi et al. (2024) | Done (tag `interp-p0`) |
| 1 | Train the cheating model and a matched honest one | Done (tag `interp-p1`) |
| 2 | Linear probes for cheating, with controls against reading surface text | Done (tag `interp-p2`) |
| 3 | Steering, ablation and activation patching: is the probe direction causal? | Done (tag `interp-p3`) |
| 4 | Compare monitors at a fixed false-positive rate; train against the probe | Done (tag `interp-p4`) |
| 5 | Write-up: every prediction beside its result | Done (tag `interp-p5`) |

## Where things are

| Path | What it holds |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | What is being built and why |
| [docs/PREREG.md](docs/PREREG.md) | Questions, predictions and pass rules, committed before the runs |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Each choice, its reason, and what would change it |
| [docs/BUILD_LOG.md](docs/BUILD_LOG.md) | What was built and what broke, written at the time |
| [docs/REPORT.md](docs/REPORT.md) | Closing report: every prediction beside its result |
| [docs/FINDINGS.md](docs/FINDINGS.md) | Results, appended in order and never edited |
| `rhi/` | The code |
| `results/` | Every run's result files |

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -e ".[model,analysis,dev]"
make test     # CPU tests on a tiny random model
make data     # download the prompt splits and verify checksums
```

Runs on real weights need Llama 3.2 in the local Hugging Face cache (the models are
gated; request access on their model pages).

## What is not published here

Phase 0 removes a model's refusal behaviour in order to measure it. This repo publishes
the scores. It does not publish the model's completions on harmful prompts, the extracted
directions, or any weight-edited model ([D3](docs/DECISIONS.md)).

## License

Code: [MIT](LICENSE). Datasets keep the licenses of their sources.
