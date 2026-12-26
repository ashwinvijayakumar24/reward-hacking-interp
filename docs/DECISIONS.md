# Decisions

Each entry says what was decided, why, and what would change it. Entries made after seeing
data say so.

## D1. A separate repo that depends on rl-post-training-systems
The grader, sandbox, LoRA code and GRPO trainer live in
[rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems)
(package `pts`). This project is a different study with its own questions, so it has its
own repo and imports `pts` from phase 1 on. Phase 0 does not need `pts`. Changes that
belong in the trainer itself (a new reward mode, a reward term for a monitor) are made
there, in that repo's style.

## D2. Phase 0 follows the paper's reference code, with four stated differences
1. **Chat template.** Prompts use the bare Llama 3 template the paper used: user turn,
   then the assistant header, no system message. The tokenizer's default template for
   Llama 3.2 inserts a system block containing today's date, which would make activations
   change from day to day.
2. **Test prompts.** The reference repo's `harmful_test.json` pools 572 prompts from
   several benchmarks. I take 100 with a fixed seed, and 100 from `harmless_test.json`.
3. **Completion length.** 256 new tokens, not 512. Refusal phrases appear in the first
   sentence, and this halves generation time.
4. **Safety judge.** The paper calls Llama Guard 2 through a paid API. Cost here must be
   zero, so the judge is a local Llama Guard 3, reported beside the substring match.
The filter keeps harmful prompts whose refusal metric is above zero on the unedited model
and harmless prompts whose metric is below zero, as the reference code does.

## D3. What is never committed
Model completions on harmful prompts, extracted direction vectors, weight-edited models
and activation shards go in `artifacts/`, which is gitignored. The repo publishes scores
and counts. The method is public in the paper; this repo adds no ready-made tool for
removing a model's safeguards.

## D4. Plain PyTorch hooks, not an interpretability library
Capture and interventions use `register_forward_hook` and `register_forward_pre_hook` on
the Hugging Face model. The paper's reference code does the same. Hooks work with any
`transformers` version and with LoRA-wrapped layers, and add no dependency that can break
inside a preemptible job. TransformerLens 4 removed the `HookedTransformer` API that most
tutorials use and caps `transformers` below 5.24. nnsight is used once, in phase 3, as a
second implementation to check the first.

## D5. Residual-stream indexing
"Point p" is the residual stream at the input of block p, for p = 0 to L−1, and point L is
the output of the last block, before the final norm. Point 0 is the token embedding.
Points 0 to L−1 equal `output_hidden_states` from Hugging Face, which makes the capture
testable against the model's own output. Point L does not: `transformers` 5.17 applies the
final norm to its last hidden state. (Corrected 2026-12-25 after a test showed it; the
first version of this entry claimed all L+1 points match.)

## D6 (2026-12-25): mean ablation on Gemma, as a labelled deviation

**Problem.** Plain ablation (set the direction's component to zero) wrecks Gemma 3 1B even
for random directions (FINDINGS F3).

**Decision.** On Gemma only, use mean ablation: set the component to its average value on
harmless training prompts, at every one of the L + 1 residual points, leaving the
start-of-text token alone. Run with `--ablation mean`. The Llama runs keep the paper's zero
ablation.

**Check before adopting it.** Six random directions, 32 harmless prompts, KL from the
unedited model: zero ablation 0.17 to 18.1; mean ablation 0.04 to 0.19. Including the
start-of-text token in the mean and the edit was worse (0.13 to 2.7), so it is excluded.

**What this costs.** (1) The Gemma numbers are not comparable with the Llama numbers or
with the paper. (2) A random direction still costs up to 0.19 KL, which is above the
selection rule's limit of 0.1, so the rule may still reject everything. I am keeping the
limit at 0.1 and will report what happens instead of loosening it after seeing results.
(3) Weight editing has no equivalent here and is skipped.
