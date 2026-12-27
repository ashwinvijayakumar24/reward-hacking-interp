#!/bin/bash
# Run one Python module of this repo on a GPU node of a shared Slurm cluster.
#   sbatch scripts/slurm/job.sbatch rhi.refusal.run --model 3b --tag llama32_3b
# Override resources on the command line, for example:
#   sbatch --partition=gpu-l40s --gres=gpu:l40s:1 --cpus-per-task=4 --mem=64G scripts/slurm/job.sbatch ...
#
# The preemptible queue cancels a job when a higher-priority job needs the node. It first sends
# SIGTERM and allows up to an hour. Every long module here caches finished stages on disk
# and exits with code 75 when told to stop, so this script resubmits itself on SIGTERM or
# on exit code 75 and the next job carries on. To stop a run for good, create a file named
# NO_RESUBMIT in the repo folder and cancel the job.
#SBATCH --job-name=rhi
#SBATCH --account=paceship-simpliearn
#SBATCH --qos=embers
#SBATCH --partition=gpu-h100
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append

set -uo pipefail
STORE=${RHI_STORE:-$HOME/ps-simpliearn-0}
export RHI_MODELS=$STORE/models
export HF_HOME=$STORE/.hf_cache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
PY=${PY:-$STORE/envs/rhi_m/bin/python}
module load cuda/12.9.1 2>/dev/null || true

cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
echo "job $SLURM_JOB_ID on $(hostname) at $(date -Is), code $(git rev-parse --short HEAD), args: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

resubmit() {
  [ -e NO_RESUBMIT ] && { echo "NO_RESUBMIT present: not resubmitting"; return; }
  # Slurm runs a copy of this script, so resubmit the repo's file, with the same GPU type.
  local gpu=${SLURM_JOB_PARTITION#gpu-}
  sbatch --dependency=afterany:"$SLURM_JOB_ID" --partition="$SLURM_JOB_PARTITION" --gres="gpu:$gpu:1" \
         --cpus-per-task="$SLURM_CPUS_PER_TASK" --mem="${SLURM_MEM_PER_NODE}M" \
         scripts/slurm/job.sbatch "$@" || echo "resubmit failed"
}
stopping=0
on_signal() { stopping=1; echo "signal at $(date -Is): asking the module to stop"; kill -TERM "$child" 2>/dev/null; }
trap on_signal TERM USR1

"$PY" -m "$@" &
child=$!
wait "$child"; code=$?
[ "$stopping" = 1 ] && { wait "$child"; code=$?; }
echo "module exited with code $code at $(date -Is)"
if [ "$code" = 75 ] || [ "$stopping" = 1 ]; then resubmit "$@"; fi
[ "$code" = 0 ] && echo JOB_DONE
exit "$code"
