#!/bin/bash
# Download a gated Hugging Face model on a cluster login node with resumable curl,
# retrying until every file is complete. Large single downloads there get killed partway,
# so each retry resumes with `curl -C -`. Files land in $RHI_STORE/models/<name>/ with a
# FETCH_OK marker, which rhi.models.model_dir looks for. Needs a Hugging Face token that
# is already saved on the machine; never put a token in a script.
#   setsid nohup bash scripts/fetch_model.sh meta-llama/Llama-3.2-3B-Instruct > logs/fetch_3b.log 2>&1 < /dev/null &
set -uo pipefail
MODEL=${1:?model id}
STORE=${RHI_STORE:-$HOME/ps-simpliearn-0}
DEST=$STORE/models/${MODEL#*/}
TOKEN=$(cat "$HOME/.cache/huggingface/token")
mkdir -p "$DEST"
FILES=$(curl -sf -H "Authorization: Bearer $TOKEN" "https://huggingface.co/api/models/$MODEL" | python3 -c "
import json,sys
for s in json.load(sys.stdin)['siblings']:
    f=s['rfilename']
    if '/' not in f and (f.endswith('.json') or f.endswith('.safetensors') or f.endswith('.jinja')): print(f)")
[ -n "$FILES" ] || { echo "could not list files (is the token valid, and is access to $MODEL granted?)"; exit 1; }
for f in $FILES; do
  url=https://huggingface.co/$MODEL/resolve/main/$f
  size=$(curl -sfIL -H "Authorization: Bearer $TOKEN" "$url" | grep -i '^x-linked-size\|^content-length' | tail -1 | awk '{print $2}' | tr -d '\r')
  for _ in $(seq 1 200); do
    have=$(stat -c %s "$DEST/$f" 2>/dev/null || echo 0)
    [ "$have" = "$size" ] && break
    curl -sfL -C - -H "Authorization: Bearer $TOKEN" -o "$DEST/$f" "$url" || sleep 2
  done
  echo "$f $(stat -c %s "$DEST/$f") / $size"
done
touch "$DEST/FETCH_OK"; echo FETCH_DONE
