#!/usr/bin/env bash
# Train on a cloud GPU pod over SSH and copy the checkpoints and evaluations back to this Mac.
#
# Usage: npm run cloud:train -- root@HOST -p PORT [--prepare] [--finetune] [--no-eval]
#   Paste the "SSH over exposed TCP" command from the Runpod Connect tab, without the leading "ssh".
#   --prepare   build the training data on the pod (prepare.py) and download it to trainer/data
#               (the old build moves to trainer/data.prev); otherwise trainer/data is uploaded.
#   --finetune  run finetune.py after training.
#   --no-eval   skip eval.py on the resulting checkpoints.
#   Rerun the same command after a dropped connection: work keeps going on the pod in tmux.
# Environment passed to the pod: BATCH LR LOSS PASSES REPLAY FT_STEPS MAX_STEPS and the prepare.py
# sizes (STORIES WIKI SMOLTALK SMOLTALK_FULL WEB_CHARS TEXTBOOK_CHARS). RUN names the evaluations.
set -euo pipefail
export COPYFILE_DISABLE=1 # keep macOS tar from adding ._ metadata files

cd "$(dirname "$0")/.."

PREPARE=0
FINETUNE=0
EVAL=1
SSH_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --prepare) PREPARE=1 ;;
    --finetune) FINETUNE=1 ;;
    --no-eval) EVAL=0 ;;
    *) SSH_ARGS+=("$arg") ;;
  esac
done
if [[ ${#SSH_ARGS[@]} -eq 0 ]]; then
  echo "usage: npm run cloud:train -- root@HOST -p PORT [--prepare] [--finetune] [--no-eval]" >&2
  exit 1
fi

REPO_URL="$(git remote get-url origin)"
REMOTE_DIR="/root/scratch-chat"
REMOTE_TRAINER="$REMOTE_DIR/trainer"
DATA_FILES=(train.npy train_mix.npy val.npy val_mix.npy tokenizer.json info.json)
LOCAL_OUT="trainer/checkpoints/cloud"
RUN="${RUN:-$(date +%Y%m%d-%H%M)}"

pod() { ssh -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new "${SSH_ARGS[@]}" "$@"; }
step() { printf '\n== %s\n' "$1"; }

if [[ $PREPARE -eq 0 ]]; then
  for f in "${DATA_FILES[@]}"; do
    [[ -f "trainer/data/$f" ]] || { echo "missing trainer/data/$f: run npm run model:data, or pass --prepare" >&2; exit 1; }
  done
fi

step "Checking the pod"
pod "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && command -v tmux git python3 >/dev/null && python3 -c 'import torch; assert torch.cuda.is_available(), \"no CUDA\"; print(\"torch\", torch.__version__)'"

step "Setting up code and Python packages"
PACKAGES="'numpy>=2' 'tokenizers==0.23.3'"
[[ $PREPARE -eq 1 ]] && PACKAGES+=" 'datasets==5.2.0'"
pod "set -e
  [ -d $REMOTE_DIR/.git ] || git clone -q $REPO_URL $REMOTE_DIR
  cd $REMOTE_TRAINER
  [ -x .venv/bin/python ] || python3 -m venv --system-site-packages .venv
  .venv/bin/pip install -q $PACKAGES
  mkdir -p data checkpoints evals"
(cd trainer && tar --no-xattrs --exclude ./.venv --exclude ./data --exclude ./data.prev --exclude ./checkpoints \
  --exclude ./evals --exclude ./.env --exclude __pycache__ -cf - .) | pod "tar -C $REMOTE_TRAINER -xf -"
echo "uploaded trainer/ code, evalset, and hand-written data from this Mac"

# Settings reach every command on the pod through run.env, which avoids quoting JSON through ssh and tmux.
{
  for name in BATCH LR LOSS PASSES REPLAY FT_STEPS MAX_STEPS STORIES WIKI SMOLTALK SMOLTALK_FULL WEB_CHARS TEXTBOOK_CHARS; do
    [[ -n "${!name:-}" ]] && printf 'export %s=%q\n' "$name" "${!name}"
  done
  echo "export PYTHONUNBUFFERED=1"
} | pod "cat > $REMOTE_TRAINER/run.env"

running() { pod "tmux has-session -t $1 2>/dev/null"; }

# Runs a command in a tmux session on the pod and streams its important lines until it exits.
run_in_tmux() {
  local session="$1" log="$2" cmd="$3"
  local seen=0
  if running "$session"; then
    echo "already running, reattaching to $log"
  else
    seen="$(pod "cd $REMOTE_TRAINER && touch $log && wc -l < $log && tmux new -d -s $session '. ./run.env && $cmd 2>&1 | tee -a $log'")"
  fi
  while true; do
    local out
    out="$(pod "cd $REMOTE_TRAINER && tail -n +$((seen + 1)) $log 2>/dev/null; tmux has-session -t $session 2>/dev/null && echo __RUNNING__ || true")" || { echo "connection dropped, retrying"; sleep 15; continue; }
    local lines
    lines="$(printf '%s\n' "$out" | grep -v '^__RUNNING__$' || true)"
    if [[ -n "$lines" ]]; then
      seen=$((seen + $(printf '%s\n' "$lines" | wc -l)))
      printf '%s\n' "$lines" | grep -E '^[a-z_]+: |parameters|val|step [0-9]*000 |best|stop|conversation|dropped |Error|error|Traceback|packing|tokenizer' || true
    fi
    grep -q '^__RUNNING__$' <<<"$out" || break
    sleep 30
  done
}

if [[ $PREPARE -eq 1 ]]; then
  step "Building training data on the pod"
  if ! pod "test -f $REMOTE_TRAINER/data/info.json"; then
    run_in_tmux prepare prepare.log ".venv/bin/python prepare.py"
    pod "test -f $REMOTE_TRAINER/data/info.json" || { echo "prepare.py did not finish; see prepare.log on the pod" >&2; exit 1; }
  else
    echo "already built on the pod"
  fi
  step "Downloading the data build to trainer/data"
  if [[ -d trainer/data ]]; then
    rm -rf trainer/data.prev && mv trainer/data trainer/data.prev
    echo "previous build moved to trainer/data.prev"
  fi
  mkdir -p trainer/data
  pod "tar -C $REMOTE_TRAINER/data -cf - ${DATA_FILES[*]}" | tar -C trainer/data -xf -
  du -sh trainer/data
else
  step "Uploading training data"
  LOCAL_SUM="$(cd trainer/data && cat "${DATA_FILES[@]}" | md5 -q)"
  REMOTE_SUM="$(pod "cd $REMOTE_TRAINER/data && cat ${DATA_FILES[*]} 2>/dev/null | md5sum | cut -d' ' -f1")"
  if [[ "$LOCAL_SUM" == "$REMOTE_SUM" ]]; then
    echo "already on the pod"
  else
    echo "sending $(du -sh trainer/data/train.npy | cut -f1) (a minute or two)"
    tar --no-xattrs -C trainer/data -cf - "${DATA_FILES[@]}" | pod "tar -C $REMOTE_TRAINER/data -xf -"
  fi
fi

if ! pod "test -f $REMOTE_TRAINER/checkpoints/latest.pt" && ! running train; then
  step "Smoke test (300 steps)"
  if ! pod "set -o pipefail; cd $REMOTE_TRAINER && . ./run.env && MAX_STEPS=300 .venv/bin/python train.py 2>&1 | tail -4"; then
    echo "smoke test failed with torch.compile, retrying with COMPILE=0"
    echo "export COMPILE=0" | pod "cat >> $REMOTE_TRAINER/run.env"
    pod "set -o pipefail; cd $REMOTE_TRAINER && . ./run.env && MAX_STEPS=300 .venv/bin/python train.py 2>&1 | tail -4"
  fi
  pod "rm -f $REMOTE_TRAINER/checkpoints/*.pt"
fi

step "Training (resumes if the pod already has a checkpoint)"
run_in_tmux train train.log ".venv/bin/python train.py"

if [[ $FINETUNE -eq 1 ]]; then
  step "Fine-tuning on conversations"
  run_in_tmux finetune finetune.log ".venv/bin/python finetune.py"
fi

if [[ $EVAL -eq 1 ]]; then
  step "Evaluating"
  pod "cd $REMOTE_TRAINER && . ./run.env && for c in best finetuned; do
      [ -f checkpoints/\$c.pt ] && .venv/bin/python eval.py checkpoints/\$c.pt --name $RUN-\$c 2>&1 | grep -v -i warn
    done; true"
  mkdir -p trainer/evals
  pod "cd $REMOTE_TRAINER/evals && tar -cf - $RUN-*.json 2>/dev/null" | tar -C trainer/evals -xf - || true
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
the checkpoints are on this Mac. Compare with the shipped model, then ship if it is better:

  trainer/.venv/bin/python trainer/eval.py --compare trainer/evals/baseline-shipped.json trainer/evals/$RUN-*.json
  npm run model:export -- --source $SHIP
  npm run check:weights
  npm run ios:release
EOF
