#!/usr/bin/env bash
# Drive training on a Runpod pod over SSH. The pod mounts a network volume at /workspace, which holds
# the code, data, and checkpoints, so a different pod can pick up where the last one stopped.
#
#   export POD="root@HOST -p PORT"        the "SSH over exposed TCP" address from the pod, without "ssh"
#   scripts/pod.sh sync                    upload trainer/ code and install Python packages
#   scripts/pod.sh start NAME COMMAND...   run a command in a tmux session (from trainer/), logged to logs/NAME.log,
#                                          and follow the log in a new Terminal tab (scripts/watch-log.sh; WATCH=0 skips)
#   scripts/pod.sh logs NAME [LINES]       the end of a session's log, and whether it is still running
#   scripts/pod.sh pull RUN                copy checkpoints/RUN (not latest.pt) to trainer/checkpoints/RUN
#   scripts/pod.sh push PATH...            upload files under trainer/ (a checkpoint, data/tokenizer.json) to the pod
#   scripts/pod.sh sh COMMAND...           run a shell command in trainer/
#
# Examples:
#   scripts/pod.sh start data .venv/bin/python data.py all --workers 16
#   scripts/pod.sh start medium .venv/bin/python -m torch.distributed.run --nproc_per_node=4 train.py runs/medium.json
set -euo pipefail
export COPYFILE_DISABLE=1

cd "$(dirname "$0")/.."
REMOTE=/workspace/scratch/trainer
read -r -a TARGET <<<"${POD:?set POD to the SSH address of the pod, e.g. export POD=\"root@1.2.3.4 -p 22022\"}"

pod() { ssh -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new "${TARGET[@]}" "$@"; }

command="${1:-}"
shift || true
case "$command" in
  sync)
    pod "mkdir -p $REMOTE/logs"
    tar --no-xattrs -C trainer --exclude ./.venv --exclude ./data --exclude ./data.legacy --exclude ./checkpoints --exclude ./evals \
      --exclude ./.env --exclude __pycache__ --exclude ./logs -cf - . | pod "tar --no-same-owner -C $REMOTE -xf -"
    pod "set -e; cd $REMOTE
      command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null)
      [ -x .venv/bin/python ] || python3 -m venv --system-site-packages .venv
      .venv/bin/pip install -q 'numpy>=2' 'tokenizers==0.23.3' pyarrow huggingface_hub
      # Node 24 runs the TypeScript eval's programs (eval.py); kept on the volume, linked onto PATH.
      [ -x /workspace/node/bin/node ] || (mkdir -p /workspace/node && curl -fsSL https://nodejs.org/dist/v24.12.0/node-v24.12.0-linux-x64.tar.xz | tar --no-same-owner -xJ --strip-components=1 -C /workspace/node)
      ln -sf /workspace/node/bin/node /usr/local/bin/node && node --version
      .venv/bin/python -c 'import torch; print(\"torch\", torch.__version__, torch.cuda.device_count(), \"GPUs\")'"
    ;;
  start)
    name="$1"
    shift
    # NCCL peer-to-peer hangs on multi-A40 pods (GPUs at 100% with nothing allocated); shared memory works.
    pod "cd $REMOTE && tmux new -d -s $name \"export PYTHONUNBUFFERED=1 NCCL_P2P_DISABLE=1; $* 2>&1 | tee -a logs/$name.log\""
    echo "started $name; scripts/pod.sh logs $name"
    # Every job's log opens in a new Terminal tab so it can be watched live (WATCH=0 to skip).
    [ "${WATCH:-1}" = 0 ] || scripts/watch-log.sh "$name" || echo "couldn't open a Terminal tab; scripts/watch-log.sh $name"
    ;;
  logs)
    pod "cd $REMOTE && tail -n ${2:-30} logs/$1.log; tmux has-session -t $1 2>/dev/null && echo '[running]' || echo '[stopped]'"
    ;;
  pull)
    mkdir -p "trainer/checkpoints/$1"
    pod "cd $REMOTE/checkpoints/$1 && tar -cf - --exclude latest.pt --exclude '*.tmp' ." | tar -C "trainer/checkpoints/$1" -xf -
    ls -lh "trainer/checkpoints/$1"
    ;;
  push)
    for path in "$@"; do
      [ -f "trainer/$path" ] || { echo "no trainer/$path"; exit 1; }
    done
    tar --no-xattrs -C trainer -cf - "$@" | pod "tar --no-same-owner -C $REMOTE -xf -"
    pod "cd $REMOTE && ls -lh $*"
    ;;
  sh)
    pod "cd $REMOTE && $*"
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
