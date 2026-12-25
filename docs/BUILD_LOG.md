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
