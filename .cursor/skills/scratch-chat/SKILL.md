---
name: scratch-chat
description: >-
  Map of the Scratch chatbot: the from-scratch transformer, training data
  pipeline, PyTorch trainer, ExecuTorch .pte, and React Navigation app. Use when
  editing src/llm, trainer, assets/scratch.pte, weights.bin, ChatScreen,
  navigation, generation, tokenization, datasets, or training runs, or when the
  on-device model crashes or disagrees with training.
---

# Scratch

Scratch is an Expo app whose chatbot is a small decoder transformer written in this repo. Read the reference that matches the task. Do not infer the live model from `trainer/model.py` alone.

## Find the current state first

```bash
head -c 200 src/llm/story.json                    # shape and size of the model the app ships
head -c 80 src/llm/vocab.json                     # '{"kind":"bpe"' or a word list (older model)
npm run -s check:weights                          # shipped weights work in TypeScript; greedy reply to "hello"
ps -ax | grep -E "prepare.py|train.py" | grep -v grep   # is a data or training run in progress?
cat trainer/data/info.json                        # what the last prepare produced (may be a smoke run)
ls -la trainer/checkpoints/                       # best.pt is what export would ship
```

Training logs live in whichever terminal started the run. A run is safe to leave alone; do not start a second one.

## Which file is the model

| File | Role |
| --- | --- |
| `trainer/model.py` `CONFIG` | Shape of the run `trainer/train.py` is training. Not what the app loads until export. |
| `trainer/checkpoints/best.pt` | Best-validation weights and tokenizer. What `model:export` reads. |
| `assets/weights.bin` | Float16 weights the web app fetches. |
| `src/llm/story.json` | Config, parameter count, and the `weights.bin` layout. Both runtimes read it. |
| `src/llm/vocab.json` | Tokenizer both runtimes install (BPE object, or a word list from older exports). |
| `assets/scratch.pte` | ExecuTorch program the phone runs. |

`story.json` can be an older, smaller model while `CONFIG` is the next one. Read `story.json` before changing native tensor shapes.

## Keep `weights.bin` in git

`assets/scratch.pte` is gitignored. A Mac build reads it from disk, and `trainer/.venv/bin/python trainer/export_pte.py --source assets/weights.bin` rebuilds it. `src/llm/engine.native.ts` imports that local file, so a clone needs the export before a phone build. `trainer/data/` and `trainer/checkpoints/` are the other regenerable local files and are already ignored.

After `npm run model:export`, commit `assets/weights.bin`, `src/llm/vocab.json`, and `src/llm/story.json` together. Leave `assets/scratch.pte` untracked. Export reads `trainer/checkpoints/best.pt`, so it can run while training continues or after a stopped run.

## Do not

- Start a second `trainer/train.py` while one is running. Both would write the same checkpoints. Stopping a run is safe; `best.pt` keeps the best weights so far.
- Add `babel.config.js`. `babel-preset-expo` already adds `react-native-worklets/plugin`. An extra config disables Expo's default transformer.
- Edit `ios/` or `android/`. They are generated. Change `app.json` and config plugins.
- Upgrade `react-native-reanimated` past 4.7.0 or `react-native-worklets` past 0.13.0. ExecuTorch 0.11 requires worklets `<0.14`, and Reanimated 4.8 requires 0.14.
- Put an XNNPACK delegate back into `assets/scratch.pte`. The iOS XNNPACK runtime SIGSEGVs inside `xnn_invoke_runtime` on this graph. Export uses portable kernels and rejects a file that still contains `Xnnpack`.

## References

- [architecture.md](architecture.md) — file map, two runtimes, and the train-to-app path
- [model.md](model.md) — tokenizer, weight layout, loss, and the `.pte` contract
- [app.md](app.md) — navigation, ExecuTorch call, sampling, and the TypeScript tokenizer
- [training.md](training.md) — data sources, split, packing, `PASSES`, running and reading a training run
- [checks.md](checks.md) — every verification command, what it proves, and what nothing covers
- [runbook.md](runbook.md) — recipes: ship a model, retrain, resize, add a source, debug the phone, cloud GPU
- [decisions.md](decisions.md) — why things are the way they are, speed measurements, model history
