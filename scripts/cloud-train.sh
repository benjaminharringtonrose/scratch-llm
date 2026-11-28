#!/usr/bin/env bash
# Train on a cloud GPU pod over SSH and copy the checkpoints back to trainer/checkpoints/cloud/.
#
# Usage: npm run cloud:train -- root@HOST -p PORT [--finetune]
#   Paste the "SSH over exposed TCP" command from the Runpod Connect tab, without the leading "ssh".
#   Rerun the same command after a dropped connection: training keeps going on the pod in tmux.
# Environment: BATCH and FT_STEPS are passed through to the pod.
set -euo pipefail
export COPYFILE_DISABLE=1 # keep macOS tar from adding ._ metadata files

cd "$(dirname "$0")/.."

FINETUNE=0
SSH_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--finetune" ]]; then FINETUNE=1; else SSH_ARGS+=("$arg"); fi
done
if [[ ${#SSH_ARGS[@]} -eq 0 ]]; then
  echo "usage: npm run cloud:train -- root@HOST -p PORT [--finetune]" >&2
  exit 1
fi

REPO_URL="$(git remote get-url origin)"
REMOTE_DIR="/root/scratch-chat"
REMOTE_TRAINER="$REMOTE_DIR/trainer"
DATA_FILES=(train.npy train_mix.npy val.npy val_mix.npy tokenizer.json info.json)
LOCAL_OUT="trainer/checkpoints/cloud"
REMOTE_ENV=""
[[ -n "${BATCH:-}" ]] && REMOTE_ENV+="BATCH=$BATCH "
[[ -n "${FT_STEPS:-}" ]] && REMOTE_ENV+="FT_STEPS=$FT_STEPS "

pod() { ssh -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new "${SSH_ARGS[@]}" "$@"; }
step() { printf '\n== %s\n' "$1"; }

for f in "${DATA_FILES[@]}"; do
  [[ -f "trainer/data/$f" ]] || { echo "missing trainer/data/$f: run npm run model:data first" >&2; exit 1; }
done

step "Checking the pod"
pod "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && command -v tmux git python3 >/dev/null && python3 -c 'import torch; assert torch.cuda.is_available(), \"no CUDA\"; print(\"torch\", torch.__version__)'"

step "Setting up code and Python packages"
pod "set -e
  [ -d $REMOTE_DIR/.git ] || git clone -q $REPO_URL $REMOTE_DIR
  cd $REMOTE_TRAINER
  [ -x .venv/bin/python ] || python3 -m venv --system-site-packages .venv
  .venv/bin/python -c 'import numpy, tokenizers' 2>/dev/null || .venv/bin/pip install -q 'numpy>=2' 'tokenizers==0.23.3'
  mkdir -p data checkpoints"
(cd trainer && tar --no-xattrs -cf - ./*.py) | pod "tar -C $REMOTE_TRAINER -xf -"
echo "uploaded trainer/*.py from this Mac"

step "Uploading training data"
LOCAL_SUM="$(cd trainer/data && cat "${DATA_FILES[@]}" | md5 -q)"
REMOTE_SUM="$(pod "cd $REMOTE_TRAINER/data && cat ${DATA_FILES[*]} 2>/dev/null | md5sum | cut -d' ' -f1")"
if [[ "$LOCAL_SUM" == "$REMOTE_SUM" ]]; then
  echo "already on the pod"
else
  echo "sending $(du -sh trainer/data/train.npy | cut -f1) (a minute or two)"
  tar --no-xattrs -C trainer/data -cf - "${DATA_FILES[@]}" | pod "tar -C $REMOTE_TRAINER/data -xf -"
fi

running() { pod "tmux has-session -t $1 2>/dev/null"; }

# Runs a command in a tmux session on the pod and streams its validation lines until it exits.
run_in_tmux() {
  local session="$1" log="$2" cmd="$3"
  local seen=0
  if running "$session"; then
    echo "already running, reattaching to $log"
  else
    seen="$(pod "cd $REMOTE_TRAINER && touch $log && wc -l < $log && tmux new -d -s $session 'PYTHONUNBUFFERED=1 $cmd 2>&1 | tee -a $log'")"
  fi
  while true; do
    local out
    out="$(pod "cd $REMOTE_TRAINER && tail -n +$((seen + 1)) $log 2>/dev/null; tmux has-session -t $session 2>/dev/null && echo __RUNNING__ || true")" || { echo "connection dropped, retrying"; sleep 15; continue; }
    local lines
    lines="$(printf '%s\n' "$out" | grep -v '^__RUNNING__$' || true)"
    if [[ -n "$lines" ]]; then
      seen=$((seen + $(printf '%s\n' "$lines" | wc -l)))
      printf '%s\n' "$lines" | grep -E 'parameters|val|step [0-9]*000 |best|stop|Error|error' || true
    fi
    grep -q '^__RUNNING__$' <<<"$out" || break
    sleep 30
  done
}

COMPILE_ENV=""
if ! pod "test -f $REMOTE_TRAINER/checkpoints/latest.pt" && ! running train; then
  step "Smoke test (300 steps)"
  if ! pod "set -o pipefail; cd $REMOTE_TRAINER && MAX_STEPS=300 ${REMOTE_ENV}PYTHONUNBUFFERED=1 .venv/bin/python train.py 2>&1 | tail -4"; then
    echo "smoke test failed with torch.compile, retrying with COMPILE=0"
    COMPILE_ENV="COMPILE=0 "
    pod "set -o pipefail; cd $REMOTE_TRAINER && ${COMPILE_ENV}MAX_STEPS=300 ${REMOTE_ENV}PYTHONUNBUFFERED=1 .venv/bin/python train.py 2>&1 | tail -4"
  fi
  pod "rm -f $REMOTE_TRAINER/checkpoints/*.pt"
fi

step "Training (resumes if the pod already has a checkpoint)"
run_in_tmux train train.log "${COMPILE_ENV}${REMOTE_ENV}.venv/bin/python train.py"

if [[ $FINETUNE -eq 1 ]]; then
  step "Fine-tuning on conversations"
  run_in_tmux finetune finetune.log "${COMPILE_ENV}${REMOTE_ENV}.venv/bin/python finetune.py"
fi

step "Copying checkpoints to $LOCAL_OUT"
if [[ -d "$LOCAL_OUT" ]]; then
  rm -rf "$LOCAL_OUT.prev" && mv "$LOCAL_OUT" "$LOCAL_OUT.prev"
  echo "previous cloud checkpoints moved to $LOCAL_OUT.prev"
fi
mkdir -p "$LOCAL_OUT"
pod "cd $REMOTE_TRAINER && tar -cf - -C checkpoints \$(cd checkpoints && ls *.pt) -C .. \$(ls *.log 2>/dev/null)" | tar -C "$LOCAL_OUT" -xf -
ls -lh "$LOCAL_OUT"

SHIP="$LOCAL_OUT/best.pt"
[[ -f "$LOCAL_OUT/finetuned.pt" ]] && SHIP="$LOCAL_OUT/finetuned.pt"
cat <<EOF

Done. The pod is still billing: terminate it in the Runpod console (Pods, the trash icon) now that
the checkpoints are on this Mac. To ship the model:

  npm run model:export -- --source $SHIP
  npm run check:weights
  npm run ios:release
EOF
