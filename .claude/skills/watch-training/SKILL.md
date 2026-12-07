---
name: watch-training
description: Open a live log tab in the user's Terminal every time a training job starts (SFT, pretraining, data builds, evals), on the Runpod pod or locally. Use whenever you start or restart a job with scripts/pod.sh start, run train.py/sft.py/data.py/eval.py locally in the background, or the user asks to watch a run.
---

# Watch training

The user wants to watch every training job live. Each time a job starts, its log must open in a new tab of the existing Terminal window, without being asked.

## Pod jobs (the normal case)

`scripts/pod.sh start NAME COMMAND...` does it automatically: after starting the tmux session it runs `scripts/watch-log.sh NAME`, which opens a Terminal tab running `ssh $POD tail -F /workspace/scratch/trainer/logs/NAME.log`. The tab reconnects if SSH drops and waits for the log file if it doesn't exist yet.

- Check the start output for `watching NAME in Terminal`. If it says `couldn't open a Terminal tab`, run `scripts/watch-log.sh NAME` yourself and tell the user.
- `WATCH=0 scripts/pod.sh start ...` skips the tab. Use it only for helper jobs the user doesn't care about (a quick `ls`-style job), never for training, data builds, or evals.
- A new pod means a new `$POD`. Tabs from an old pod stop at "[disconnected, retrying]"; tell the user they can close them.

## Local jobs

For a run on this Mac (for example `eval.py` in the background), write its output to a file and run `scripts/watch-log.sh --local PATH`.

## When a tab becomes a window

Opening a tab uses System Events (Cmd-T), which needs Accessibility permission for the app that runs Claude Code: System Settings > Privacy & Security > Accessibility. Without it, `watch-log.sh` opens a new window instead. If that happens, mention once how to allow it.

## Tell the user

After a job starts, say in one line that its log is open in a Terminal tab and what the job is (for example "sft-ts5: 1,144 steps, about 25 min"). Keep watching the run yourself too, with `scripts/pod.sh logs NAME` or a Monitor; the tab is for the user.
