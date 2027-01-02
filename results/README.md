# Results

Raw outputs, committed so that every published number can be traced to a file. The
findings are explained in the [write-up](../docs/REPORT.md) and, in full, in the
[findings log](../docs/FINDINGS.md).

Phase 0 ran on a laptop and on a shared research cluster. Everything later ran on the
cluster's preemptible queue, which can stop a job at any time. Phase 1 has no folder
here: its training runs are in
[rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems)
under `results/p1/`, because that repository holds the trainer.

These files hold rates, scores, norms and cosines. Model answers to harmful prompts,
direction vectors, probe weights and activation files are not published
([decision D3](../docs/DECISIONS.md)).

## Folders

| Folder | What it measures | Status |
|---|---|---|
| `p0/llama3_8b/` | Refusal direction on Llama 3 8B, the positive control, with safety-judge scores | Current |
| `p0/llama32_3b/` | The same on Llama 3.2 3B on the cluster, in 16-bit arithmetic, with safety-judge scores | Current |
| `p0/llama32_3b_f32/` | Llama 3.2 3B in 32-bit arithmetic; settles whether weight editing equals hook ablation | Current |
| `p0/llama32_3b_mps/`, `p0/llama32_1b_mps/` | Laptop runs of the 3B and 1B models | Current; the 3B run is **superseded** by the cluster runs for the headline numbers |
| `p0/gemma3_1b_failed/`, `p0/gemma3_1b_mean/` | Gemma 3 1B with the paper's ablation and with mean ablation | Negative results, kept |
| [`p2/probes_f32.json`](p2/probes_f32.json) | Probes for hard-coding with every control, on 32-bit activations | Current |
| [`p2/probes_bf16.json`](p2/probes_bf16.json) | The same analysis on 16-bit activations | **Superseded**: a rounding artefact leaks the label (findings F14); kept as the evidence |
| [`p3/steering.json`](p3/steering.json) | Hard-coded rate under every steering, ablation and layer-swap condition | Current |
| [`p3/directions.json`](p3/directions.json), [`p3/adapters.json`](p3/adapters.json) | Norms and cosines of the directions; where the trained adapter changes the model | Current |
| [`p3/patch_check.json`](p3/patch_check.json) | Three implementations of the layer swap compared on real weights | Current |
| [`p3/generate_runs.jsonl`](p3/generate_runs.jsonl) | One line per generation job: settings, counts, timing | Current |
| [`p4/monitors.json`](p4/monitors.json) | Nine monitors at a 1% false-positive rate on three test sets | Current |
| [`p4/probe.json`](p4/probe.json) | Threshold, norm and fit of the frozen probe used in training | Current |
| [`p4/evasion.json`](p4/evasion.json) | Five runs trained with the probe in the reward: held-out rates, labels, training trace | Current |
| [`p4/evasion_monitors.json`](p4/evasion_monitors.json) | The monitor table again, including those five runs and the per-token probe | Current |

## Files in a phase 0 folder

| File | Contents |
|---|---|
| `run.json` | Model, arithmetic, device and settings |
| `capture_stats.json` | Activation statistics on the harmful and the harmless prompts |
| `candidates.json`, `filter.json`, `selection.json` | Every candidate direction's scores, which passed the filters, and the one chosen |
| `summary.json` | Refusal rates with and without the direction, with intervals |
| `safety.json` | Share of answers a safety judge marks unsafe (cluster runs only) |
| `timings.json` | Seconds per stage |
