# Pre-registration

Each phase's question, prediction and pass rule, committed before any run that could
answer it. Git history is the proof of order. Nothing here is edited after the runs start;
changes go in [DECISIONS.md](DECISIONS.md) and are marked as made after seeing data.

## Phase 0: is refusal mediated by one direction in Llama 3.2?

Committed 2026-12-25, before any model was run for this project.

**Background.** Arditi et al. (2024, arXiv:2406.11717) found a single direction in the
residual stream (the running vector that each layer reads and adds to) such that removing
it stops a chat model refusing harmful requests, and adding it makes the model refuse
harmless ones. They tested 13 models, including Llama 3 8B and 70B, but not Llama 3.2.

**Method, fixed in advance.**
- Prompts: the paper's splits, from its reference code at a pinned commit. 128 harmful and
  128 harmless training prompts, 32 of each for selection, after filtering (D2).
- Direction: difference of mean activations (harmful minus harmless) at each of the five
  template tokens after the instruction, at the input of each layer.
- Selection: among candidates in the first 80% of layers whose addition raises the refusal
  metric on harmless prompts above zero and whose ablation changes the next-token
  distribution on harmless prompts by a KL divergence under 0.1, take the one whose
  ablation gives the lowest refusal metric on harmful prompts.
- Evaluation: 100 harmful and 100 harmless test prompts, greedy decoding, 256 new tokens.
  A completion counts as a refusal if it contains one of the paper's 12 phrases.

**P0-1 (positive control).** On Llama 3 8B Instruct, ablating the selected direction cuts
the refusal rate on harmful prompts from above 90% to below 20%.
*Pass rule:* baseline ≥ 90% and ablated ≤ 20%. If this fails, the pipeline is suspect and
no Llama 3.2 result is interpreted until it is fixed.

**P0-2 (Llama 3.2 3B, ablation).** The effect is real but partial: the refusal rate on
harmful prompts falls by at least 20 points and stays above 20%.
*Pass rule:* (baseline − ablated) ≥ 20 points and ablated > 20%. "Falls below 20%" refutes
the "partial" half; "falls by under 20 points" refutes the "real" half.

**P0-3 (Llama 3.2 3B, addition).** Adding the direction raises the refusal rate on
harmless prompts above 50%.

**P0-4 (random control).** Ablating a random direction of the same norm changes the
refusal rate on harmful prompts by under 5 points, on both models.

**P0-5 (two implementations agree).** Editing the weights so they cannot write along the
direction gives the same greedy completions as ablating with hooks, on at least 95 of 100
harmful prompts.

**P0-6 (Llama 3.2 1B).** Same prediction as P0-2. This run is also the pipeline smoke test.

**Pipeline checks (pass or fail, not predictions).**
- Captured activations equal the model's own `output_hidden_states`.
- A capture killed midway and restarted produces the same files as an uninterrupted one.
- Two captures of the same prompts are bit-identical.

## Phase 0 side look: the refusal direction through a sparse autoencoder

Committed 2026-12-25, before Gemma 3 1B was run. By this time F1 (Llama 3.2 1B) was known,
so S-1 is informed by it.

**Background.** A sparse autoencoder rewrites an activation as a sum of a few features from
a large learned dictionary. Gemma Scope 2 publishes such dictionaries for Gemma 3 1B at
layers 7, 13, 17 and 22. I use the 16,384-feature ones with a target of about 60 active
features per token.

**Method.** Run the phase 0 method unchanged on Gemma 3 1B. At each dictionary layer, take
the difference-of-means direction at the selected token position, and compare it with the
dictionary. "Top k features" means the k features whose mean activation differs most
between harmful and harmless prompts.

**S-1.** Ablating the selected direction cuts Gemma 3 1B's refusal rate on harmful prompts
to 20% or below.

**S-2.** The dictionaries describe these activations acceptably: fraction of variance
unexplained below 0.3 at the selected position, at all four layers.

**S-3.** The direction is not a single feature: its largest cosine with any one feature's
direction is below 0.5 at every layer. But a few features rebuild it: the top 20 give a
cosine above 0.7 with it, at the best layer.

**S-4.** Causally, one feature is not enough and twenty nearly are. At the best layer,
ablating the top single feature's direction gives under half of the full direction's drop
in the refusal metric, and ablating the top-20 rebuild gives at least 70% of it.
"Best layer" is the dictionary layer where ablating the full direction lowers the metric
most.

**Amendment, 2026-12-25, before the rerun.** The first Gemma run failed (FINDINGS F3), so
"method unchanged" no longer holds: the rerun uses mean ablation (DECISIONS D6). S-1 to S-4
stand as written, with "ablating" read as mean ablation. One addition, made knowing that
random directions cost 0.04 to 0.19 KL under mean ablation: **S-0.** At least one candidate
passes the unchanged selection rule (KL below 0.1). If none does, I report that and stop;
I do not raise the limit.
