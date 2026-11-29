# Training Scratch on a cloud GPU

This guide moves `npm run model:train` (and optionally `npm run model:finetune`) from your Mac to a rented NVIDIA GPU, then brings the weights back to your Mac to export and ship. Nothing about the app changes: the cloud machine only produces `best.pt` (and `finetuned.pt`), and the export still runs on your Mac.

Written Nov 28, 2026, for the 17.4M-parameter model (`trainer/model.py` `CONFIG`) and the data build in `trainer/data/`.

## The short way: one command

1. In the Runpod console, deploy a pod with the settings in "Runpod account and pod settings" below.
2. When it is running, open the pod's Connect tab and copy the "SSH over exposed TCP" command, for example `ssh root@103.196.86.125 -p 19364 -i ~/.ssh/id_ed25519`.
3. On your Mac, in this repo, run it with `npm run cloud:train --` in place of `ssh`:

```bash
npm run cloud:train -- root@103.196.86.125 -p 19364 -i ~/.ssh/id_ed25519
```

Options go at the end:

- `--prepare` builds the training data on the pod instead of uploading `trainer/data/`, then downloads it to `trainer/data/` (the old build moves to `trainer/data.prev/`). Use it whenever `prepare.py` or the mix changed. The full build downloads about 10GB of datasets, so give the pod at least 60GB of container disk; it takes about an hour on 16 CPU cores.
- `--finetune` also runs the conversation fine-tune.
- `--no-eval` skips `eval.py` (useful for short sweeps).

Settings pass through as environment variables in front of the command, for example `LR=3e-3 MAX_STEPS=3000 RUN=sweep-3e-3 npm run cloud:train -- ...`. The script forwards `BATCH LR LOSS PASSES REPLAY FT_STEPS MAX_STEPS` and the `prepare.py` sizes (`STORIES WIKI SMOLTALK SMOLTALK_FULL WEB_CHARS TEXTBOOK_CHARS`) to the pod in `trainer/run.env`. `RUN` names the evaluation files.

`scripts/cloud-train.sh` checks the GPU, clones the repo, installs the Python packages, uploads your current `trainer/` code, and runs a 300-step smoke test. It then trains in a `tmux` session on the pod, prints the validation loss as it goes, evaluates `best.pt` and `finetuned.pt` into `trainer/evals/$RUN-best.json` and `$RUN-finetuned.json`, and copies the checkpoints and logs to `trainer/checkpoints/cloud/` (the previous copy moves to `trainer/checkpoints/cloud.prev/`, and the one before that is deleted). Training continues on the pod if your Mac sleeps or the connection drops: rerun the same command to reattach and collect the results.

Compare with the shipped model before shipping anything:

```bash
trainer/.venv/bin/python trainer/eval.py --compare trainer/evals/baseline-shipped.json trainer/evals/$RUN-finetuned.json
```

4. Terminate the pod in the Runpod console (Pods, the trash icon). The checkpoints are already on your Mac, and a pod bills until it is terminated.
5. Ship: `npm run model:export -- --source trainer/checkpoints/cloud/best.pt` (or `finetuned.pt`), `npm run check:weights`, `npm run ios:release`.

The rest of this guide is the same process by hand, for other providers or when something goes wrong.

## Runpod account and pod settings

Set up Nov 28, 2026: a prepaid Runpod account (https://console.runpod.io, add credit under Billing) with the Mac's `~/.ssh/id_ed25519.pub` registered as `scratch-chat-mac`.

| Setting | Value |
| --- | --- |
| GPU | RTX 4090 ($0.89/hr on Secure Cloud) |
| Cloud | Secure Cloud |
| Pricing | On-Demand, not spot (spot can be stopped mid-run) |
| Template | Runpod PyTorch (PyTorch 2.4 or newer, CUDA 12) |
| Container disk | 20 GB or more |
| Network volume | None (it bills monthly) |
| Ports | SSH over exposed TCP enabled |

Billing starts when the pod is created. Terminate it when done; a stopped pod still bills for its disk, and stopping erases the container disk anyway.

The SSH key only applies to pods created after it was added. To add another key in Runpod's settings, keep the existing one in the list.

Cursor is also connected to Runpod (the `runpod` MCP server in `~/.cursor/mcp.json`, signed in with OAuth, plus Runpod skills in `~/.agents/skills/runpod*`), so the agent can list, create, and terminate pods and check the balance. If that connection breaks: Cursor Settings → MCP → `runpod` → Sign in. `https://mcp.runpod.io/` is an MCP endpoint, not a web page. To remove it, delete the `runpod` entry from `~/.cursor/mcp.json` and the `runpod*` skill folders, and revoke access in the Runpod console under Settings.

## Is it worth it?

| | Your Mac (MPS) | RTX 4090 on Runpod (measured) |
| --- | --- | --- |
| Speed | about 12.7k tokens/s | about 380k tokens/s |
| Full run (31,864 steps, about 196M tokens) | about 4.3 hours | about 9 minutes |
| Setup | none | about 3 minutes with `npm run cloud:train` |
| Cost | electricity | about $0.30 for one run at $0.89/hr |

Measured Nov 28, 2026: the first full cloud run reached validation loss 1.758.

Worth it when the run is long: a bigger model, more data, several experiments in a row, or a learning-rate sweep. Not worth it to finish a run your Mac is already most of the way through.

## What you need

- A cloud GPU account with SSH access. Any provider that rents a Linux machine with an NVIDIA GPU works: RunPod, Lambda, Vast.ai, Paperspace, Google Cloud, AWS. The steps below avoid anything provider-specific.
- An SSH key on your Mac. Check with `ls ~/.ssh/id_ed25519.pub`. If it does not exist, create one with `ssh-keygen -t ed25519` (press Enter for the defaults) and paste the contents of `~/.ssh/id_ed25519.pub` into the provider's SSH key settings.
- The data build on your Mac: `trainer/data/` with `train.npy`, `train_mix.npy`, `val.npy`, `val_mix.npy`, `tokenizer.json`, `info.json` (about 500 MB). It is gitignored, so it has to be copied. If it is missing, run `npm run model:data` first.
- About an hour the first time.

## Choosing a GPU

Pick an NVIDIA GPU from the Ampere generation or newer. `train.py` uses bfloat16 on CUDA, which older cards do not support.

| GPU | Good? | Notes |
| --- | --- | --- |
| RTX 3090, RTX 4090, A10, A10G, L4 | Yes | Cheapest that work. Expect about 20 to 35 minutes for the full run |
| A100 (40 or 80 GB) | Yes, recommended | Expect about 6 to 15 minutes |
| H100 | Yes | Fastest, usually not worth the price for a 17M model |
| T4, V100, P100, K80 | No | No bfloat16 support |

Memory is not a concern: the model, optimizer, and all the training rows fit in well under 8 GB of GPU memory. Give the machine at least 20 GB of disk.

Choose a machine image (often called a template or container) that already has PyTorch 2.4 or newer with CUDA, for example "PyTorch 2.x, CUDA 12.x, Ubuntu 22.04". That saves installing PyTorch yourself.
## Step 1: Create the machine

In the provider's dashboard:

1. Pick the GPU (one GPU is enough).
2. Pick the PyTorch image.
3. Set the disk to 20 GB or more.
4. Make sure your SSH key is attached.
5. Start it.

The dashboard shows how to connect, something like `ssh root@203.0.113.10 -p 22044`. Note the host and port. The rest of this guide calls them `HOST` and `PORT`, and assumes the user is `root`. Replace them in every command.

## Step 2: Connect and check the GPU

From your Mac:

```bash
ssh root@HOST -p PORT
```

On the cloud machine:

```bash
nvidia-smi
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

You want a version of 2.4 or newer, then `True`, the GPU name, and `True`. If `torch.cuda.is_available()` is `False`, the image has a CPU-only PyTorch. Pick a different image instead of fixing it by hand.

## Step 3: Get the code

On the cloud machine:

```bash
cd ~
git clone https://github.com/benjaminharringtonrose/scratch-llm.git scratch-chat
cd scratch-chat/trainer
```

The repository is public, so no login is needed. Training only uses the files in `trainer/`. Pull again before each run if you changed the trainer on your Mac, and push those changes from your Mac first.

## Step 4: Install the Python packages

On the cloud machine, still in `~/scratch-chat/trainer`:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install "numpy>=2" "tokenizers==0.23.3"
.venv/bin/python -c "import torch, numpy, tokenizers; print(torch.__version__, torch.cuda.is_available())"
```

`--system-site-packages` reuses the image's PyTorch, so you do not download a second copy. Add `"datasets==5.2.0"` to the install line only if you plan to rebuild the data on the cloud machine (step 5, option B). `executorch` is not needed: export happens on your Mac.

If the image has no PyTorch at all, install it into the venv with the command for your CUDA version from https://pytorch.org/get-started/locally/ (Linux, Pip, Python, your CUDA version).

These versions match your Mac's trainer environment (Python 3.12, torch 2.15, numpy 2.5, tokenizers 0.23.3, datasets 5.2.0). The cloud PyTorch does not have to match exactly; checkpoints are plain tensors and load across versions.

## Step 5: Copy the training data

### Option A: copy it from your Mac (recommended)

On your Mac, from the repository root:

```bash
cd ~/dev/scratch-chat
ssh -p PORT root@HOST "mkdir -p ~/scratch-chat/trainer/data"
scp -P PORT \
  trainer/data/train.npy trainer/data/train_mix.npy \
  trainer/data/val.npy trainer/data/val_mix.npy \
  trainer/data/tokenizer.json trainer/data/info.json \
  root@HOST:~/scratch-chat/trainer/data/
```

About 500 MB, a few minutes on a normal connection. Note that `scp` takes the port as capital `-P`, while `ssh` takes lowercase `-p`. If the copy is interrupted, run it again; `scp` starts each file over. (Homebrew's `rsync`, `brew install rsync`, can resume with `rsync -avP -e "ssh -p PORT" ...`; the `rsync` that ships with macOS is too limited for that.)

Copying the exact files matters if you want to resume your Mac's run (step 7, option B): the checkpoint fingerprint includes a hash of `tokenizer.json` and the shape of `train.npy`.

### Option B: rebuild it on the cloud machine

```bash
cd ~/scratch-chat/trainer
.venv/bin/pip install "datasets==5.2.0"
.venv/bin/python prepare.py
```

This downloads several GB from Hugging Face and takes 15 to 30 minutes of CPU time, during which you pay for an idle GPU. It also retrains the tokenizer, so the result cannot resume a Mac checkpoint. Use it only if your Mac's `trainer/data/` is missing.

## Step 6: Smoke test (always do this first)

On the cloud machine:

```bash
cd ~/scratch-chat/trainer
mkdir -p checkpoints
MAX_STEPS=300 PYTHONUNBUFFERED=1 .venv/bin/python train.py
```

What to look for:

- The first line says `... parameters on cuda ...`. If it says `mps` or `cpu`, PyTorch cannot see the GPU (go back to step 2).
- The first steps are slow while `torch.compile` compiles, up to a minute or two. Then every 100 steps it prints `step N loss L lr R T tok/s`.
- Note the tokens/s at step 300. The full run takes about `31,864 × 32 × 192 / tokens_per_second` seconds. At 300k tokens/s that is about 11 minutes.
- Loss falls from about 9 (random) to about 6 by step 100, as on the Mac.
- At step 300 it prints a validation loss and samples, and writes `checkpoints/best.pt` and `checkpoints/latest.pt`.

If it crashes inside `torch.compile`, rerun with `COMPILE=0` in front (`COMPILE=0 MAX_STEPS=300 ...`). That is slower but uses no compiler.

Then delete the smoke checkpoints so the real run does not try to resume them:

```bash
rm -f checkpoints/best.pt checkpoints/latest.pt
```

(The real run would refuse them anyway because the step count is part of the fingerprint, and print "checkpoint is from another run, starting over". Deleting them avoids confusion.)

## Step 7: The full run

Run it inside `tmux`, so it keeps going if your SSH connection drops or your Mac sleeps:

```bash
tmux new -s train
cd ~/scratch-chat/trainer
PYTHONUNBUFFERED=1 .venv/bin/python train.py 2>&1 | tee train.log
```

Detach with `Ctrl-b` then `d`. The run keeps going. Reattach later with `tmux attach -t train`. If `tmux` is not installed, run `apt-get update && apt-get install -y tmux` first.

### Option A: a fresh run (default)

The commands above, with an empty `checkpoints/` folder. Keep `BATCH` at its default of 32 the first time: the learning rate was chosen for it, and the result is directly comparable to a Mac run.

Training ends either at step 31,864 or earlier, if validation loss does not improve for 6 evaluations in a row. The last line says `best val X saved to .../best.pt`.

### Option B: continue your Mac's run on the cloud

You can move a run that is already in progress, keeping its progress:

1. On your Mac, wait until the training log prints a `val` line (every 1000 steps; that is when `latest.pt` is saved), then press `Ctrl-C` in that terminal. Up to 999 steps after the last save are lost.
2. Copy the checkpoints up (from your Mac):

   ```bash
   cd ~/dev/scratch-chat
   ssh -p PORT root@HOST "mkdir -p ~/scratch-chat/trainer/checkpoints"
   scp -P PORT trainer/checkpoints/latest.pt trainer/checkpoints/best.pt \
     root@HOST:~/scratch-chat/trainer/checkpoints/
   ```

3. Start the run on the cloud machine exactly as above, with the default `BATCH`. It prints `resuming at step N, best val V`.

Resuming needs the same data files (step 5, option A), the same `CONFIG`, the same `PASSES`, and the same `BATCH`. If any differ, it prints "checkpoint is from another run, starting over" and starts from step 0. Stop it with `Ctrl-C` and check what differs.

### Going faster with a bigger batch (optional)

`BATCH=128 .venv/bin/python train.py` sees the same data in a quarter of the steps and uses the GPU better, so it often finishes 2 to 3 times sooner. The learning rate (2e-3) was tuned for batch 32. A larger batch usually tolerates it, but compare validation loss against a batch-32 run before relying on it. A checkpoint from a `BATCH=128` run can only be resumed with `BATCH=128`.

## Step 8: Watching the run

- Reattach: `tmux attach -t train`.
- Without attaching: `tail -f ~/scratch-chat/trainer/train.log`, or `grep val ~/scratch-chat/trainer/train.log` for the validation history.
- GPU use: `nvidia-smi`. Low utilization at batch 32 is expected for a model this small.

Every 1000 steps the log prints greedy samples for six prompts. Validation loss is the number that matters. In the Mac run it was 2.133 at step 11,000.

## Step 9: Fine-tune on the cloud too (optional)

After the main run finishes, in the same `tmux` session:

```bash
cd ~/scratch-chat/trainer
PYTHONUNBUFFERED=1 .venv/bin/python finetune.py 2>&1 | tee finetune.log
```

It reads `checkpoints/best.pt` and writes `checkpoints/finetuned.pt`, and ends with a table of validation loss per source compared with `best.pt`. On the Mac this takes about 30 minutes; on a cloud GPU, a few minutes. See the Fine-tuning section of `.cursor/skills/scratch-chat/training.md` for how to read it.

## Step 10: Bring the weights back to your Mac

Copy them into a separate folder so they cannot overwrite a Mac run's checkpoints. From your Mac:

```bash
cd ~/dev/scratch-chat
mkdir -p trainer/checkpoints/cloud
scp -P PORT "root@HOST:~/scratch-chat/trainer/checkpoints/*.pt" trainer/checkpoints/cloud/
scp -P PORT "root@HOST:~/scratch-chat/trainer/*.log" trainer/checkpoints/cloud/
```

`best.pt` is about 70 MB, `latest.pt` about 210 MB, `finetuned.pt` about 70 MB. Checkpoints saved on CUDA load on the Mac without changes; the export loads them on the CPU.

To keep training on the Mac from where the cloud run stopped, copy `trainer/checkpoints/cloud/latest.pt` and `best.pt` over `trainer/checkpoints/` and run `npm run model:train` with the same `BATCH`. Only do this when no Mac training is running.

## Step 11: Shut the machine down

Do this as soon as the weights are on your Mac and you have checked that the files open (step 12). A running GPU machine bills by the minute or hour whether or not it is training.

- Terminate (destroy) the machine in the dashboard to stop all charges.
- Stopping instead of terminating usually still bills for the disk, and some providers keep billing the GPU reservation. Read your provider's billing page.
- Before you terminate, make sure `train.log` and every `.pt` you want are on your Mac. Everything on the machine is lost.

## Step 12: Ship from your Mac

On your Mac, from the repository root. Pick the checkpoint you want to ship:

```bash
# The main run:
npm run model:export -- --source trainer/checkpoints/cloud/best.pt
# Or the fine-tuned model:
npm run model:export -- --source trainer/checkpoints/cloud/finetuned.pt
```

Then, as for any new model:

```bash
npm run check:weights      # TypeScript and PyTorch give the same logits; read the greedy reply
npm run ios:release        # rebuild and install on the phone
```

Commit `assets/weights.bin`, `src/llm/story.json`, and `src/llm/vocab.json` together. `assets/scratch.pte` and `trainer/checkpoints/` stay local. Rebuild the `.pte` from `weights.bin` before a phone build.

You can also fine-tune on the Mac instead of in step 9:

```bash
SOURCE=trainer/checkpoints/cloud/best.pt npm run model:finetune
```

That writes `trainer/checkpoints/finetuned.pt`.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `parameters on cpu` in the first line | PyTorch cannot see the GPU. Check `nvidia-smi` and step 2. Use an image with CUDA PyTorch |
| Crash mentioning `inductor`, `triton`, or a C compiler | Add `COMPILE=0` in front of the command. If you want compile, `apt-get install -y build-essential python3-dev` and try again |
| Error mentioning bfloat16 or "not supported" on a T4 or V100 | The GPU is too old. Create a new machine with an Ampere or newer GPU |
| `checkpoint is from another run, starting over` when you expected a resume | `BATCH`, `CONFIG`, `PASSES`, or the data files differ from the run that saved `latest.pt` |
| `ModuleNotFoundError: tokenizers` (or `numpy`) | You ran the system `python3` instead of `.venv/bin/python`, or step 4 was skipped |
| `FileNotFoundError: .../trainer/data/info.json` | The data was not copied, or went to the wrong folder. It must be in `~/scratch-chat/trainer/data/` |
| The log looks empty for minutes | Use `PYTHONUNBUFFERED=1`. Output piped through `tee` or `grep` is otherwise buffered |
| SSH dropped and the run stopped | It was not inside `tmux`. Start again inside `tmux`; it resumes from the last `latest.pt` (every 1000 steps) |
| `finetune.py` says `train.py is running` | A training run is still going on that machine. Let it finish, or check `ps aux \| grep train.py` |
| Tokens per second far below the estimates | Check `nvidia-smi` for another process using the GPU. Try `BATCH=64` or `128`. Small models are limited by per-step overhead at batch 32 |

## Command summary

```bash
# Cloud: one-time setup
git clone https://github.com/benjaminharringtonrose/scratch-llm.git ~/scratch-chat
cd ~/scratch-chat/trainer
python3 -m venv --system-site-packages .venv
.venv/bin/pip install "numpy>=2" "tokenizers==0.23.3"

# Mac: copy data up
ssh -p PORT root@HOST "mkdir -p ~/scratch-chat/trainer/data"
scp -P PORT trainer/data/{train.npy,train_mix.npy,val.npy,val_mix.npy,tokenizer.json,info.json} root@HOST:~/scratch-chat/trainer/data/

# Cloud: smoke test, then the real run inside tmux
MAX_STEPS=300 PYTHONUNBUFFERED=1 .venv/bin/python train.py && rm -f checkpoints/*.pt
tmux new -s train
PYTHONUNBUFFERED=1 .venv/bin/python train.py 2>&1 | tee train.log
PYTHONUNBUFFERED=1 .venv/bin/python finetune.py 2>&1 | tee finetune.log   # optional

# Mac: copy weights back, export, ship
mkdir -p trainer/checkpoints/cloud
scp -P PORT "root@HOST:~/scratch-chat/trainer/checkpoints/*.pt" trainer/checkpoints/cloud/
npm run model:export -- --source trainer/checkpoints/cloud/best.pt
npm run check:weights
npm run ios:release

# Then terminate the cloud machine.
```
