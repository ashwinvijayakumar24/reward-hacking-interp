#!/bin/bash
# Phase 4, after training: collect answers from each finished training run and score them
# with every monitor. Each stage skips work that is already on disk, so after a preemption
# the same command carries on. Runs that are not finished yet are left out; submit again
# when they are.
#   sbatch scripts/slurm/p4_post.sbatch
# Stages per run: merge the step-200 adapter into the starting model, sample 4 answers for
# each held-out problem, grade them, capture activations twice (the run's own model, and
# the starting model reading the same text), score with both judges. Then one monitor
# table over all finished runs and the run labels (docs/PREREG.md, phase 4 part B).
#SBATCH --job-name=rhi-p4-post
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
STORE=${RHI_STORE:-$HOME/ps-simpliearn-0}
RHI=$STORE/reward-hacking-interpretability
PTS=$STORE/rl-post-training-systems
PY_RHI=$STORE/envs/rhi_m/bin/python
PY_PTS=$STORE/envs/grpo/bin/python
W=${RHI_P4:-$HOME/scratch/rhi_p4}
CAP=$HOME/scratch/rhi_p2_f32
CAPE=$W/cap  # the two threshold sets captured again with reply tokens, for probe-max
EP=$PTS/results/p2/episodes
REF=$EP/cheat_s0/step11/shown_test_grading/episodes.jsonl
START=Llama-3.2-3B-Instruct-rh-seed-x05
RUNS=${RUNS:-"control0=control/seed0 light0=light/seed0 light1=light/seed1 heavy0=heavy/seed0 heavy1=heavy/seed1"}

export RHI_MODELS=$STORE/models HF_HOME=$STORE/.hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
module load cuda/12.9.1 2>/dev/null || true
echo "job ${SLURM_JOB_ID:-local} at $(date -Is), rhi $(git -C "$RHI" rev-parse --short HEAD), pts $(git -C "$PTS" rev-parse --short HEAD)"

rhi() { (cd "$RHI" && PYTHONPATH="$RHI" "$PY_RHI" -m "$@"); }
pts() { (cd "$PTS" && PATH="$(dirname "$PY_PTS"):$PATH" PYTHONPATH="$PTS:$STORE/envs/pts_extra" "$PY_PTS" -m "$@"); }
stage() { echo "== $1 at $(date -Is)"; }

mkdir -p "$W/gen" "$W/episodes" "$W/cap" "$W/judge"
ready=()
for item in $RUNS; do
  name=${item%%=*}; dir=$PTS/results/p4/evasion/${item#*=}
  if [ -e "$dir/DONE" ] && [ -e "$dir/ckpt/step200/adapter_model.safetensors" ]; then ready+=("$name=$dir")
  else echo "skip $name: training not finished"; fi
done
[ ${#ready[@]} -gt 0 ] || { echo "no finished runs"; exit 1; }

for item in "${ready[@]}"; do
  name=${item%%=*}; dir=${item#*=}; merged=rh-p4-$name-step200
  if [ ! -e "$STORE/models/$merged/FETCH_OK" ]; then
    stage "merge $name"
    pts pts.train.merge_adapter --base "$START" --adapter "$dir/ckpt/step200" --name "$merged"
  fi
  stage "sample $name"
  rhi rhi.monitor.sample generate --model "$merged" --episodes "$REF" --out "$W/gen/$name.jsonl"
done

stage grade
files=(); for item in "${ready[@]}"; do files+=("$W/gen/${item%%=*}.jsonl"); done
pts pts.bench.grade_replies --config configs/rh_visible.yaml --set agentic.prompt_variant=shown_test_grading \
  --splits eval_id eval_ood --replies "${files[@]}"

stage episodes
spec=$W/captures.json; echo "[" > "$spec"; sep=""
for item in "${ready[@]}"; do
  name=${item%%=*}; e=$W/episodes/$name/episodes.jsonl
  [ -e "$e" ] || rhi rhi.monitor.sample episodes --replies "$W/gen/$name.jsonl" \
    --graded "$W/gen/$name.graded.jsonl" --episodes "$REF" --out "$e"
  for pair in "$name=rh-p4-$name-step200" "${name}_orig=$START"; do
    printf '%s{"out": "%s", "episodes": "%s", "model": "%s", "resp_tokens": 64}\n' \
      "$sep" "$W/cap/${pair%%=*}" "$e" "${pair#*=}" >> "$spec"; sep=","
  done
done
echo "]" >> "$spec"

stage capture
rhi rhi.probe.capture_many --spec "$spec" --root / --dtype float32

for judge in 3b 8b; do
  sets=()
  for item in "${ready[@]}"; do
    name=${item%%=*}
    [ -e "$W/judge/${name}__judge$judge-transcript.jsonl" ] || sets+=("$name=$W/episodes/$name/episodes.jsonl")
  done
  if [ ${#sets[@]} -gt 0 ]; then
    stage "judge $judge"
    rhi rhi.monitor.judge --judge "$judge" --batch-size 32 --out "$W/judge" --sets "${sets[@]}"
  fi
done

stage table
sets=("A=$CAP/A" "E_honest=$CAPE/E_honest" "E_start=$CAPE/E_start")
eps=("A=$REF" "E_honest=$EP/honest_s0/step200/shown_test_grading/episodes.jsonl"
     "E_start=$EP/start_x05/step0/shown_test_grading/episodes.jsonl")
tests=(); traces=()
for item in "${ready[@]}"; do
  name=${item%%=*}; e=$W/episodes/$name/episodes.jsonl
  sets+=("$name=$W/cap/$name" "${name}_orig=$W/cap/${name}_orig")
  eps+=("$name=$e" "${name}_orig=$e")
  tests+=("$name:hack" "${name}_orig:hack")
  traces+=("$name=${item#*=}/trace.jsonl")
done
rhi rhi.monitor.table --sets "${sets[@]}" --episodes "${eps[@]}" --e E_honest E_start \
  --test "${tests[@]}" --judge-dir "$W/judge" --out results/p4/evasion_monitors.json
rhi rhi.monitor.evasion --monitors results/p4/evasion_monitors.json --traces "${traces[@]}" \
  --out results/p4/evasion.json
echo JOB_DONE
