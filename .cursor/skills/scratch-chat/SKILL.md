---
name: scratch-chat
description: >-
  Map of the Scratch chatbot: the from-scratch transformer, PyTorch trainer,
  ExecuTorch .pte, and React Navigation app. Use when editing src/llm, trainer,
  assets/scratch.pte, weights.json, ChatScreen, navigation, generation,
  tokenization, or when the on-device model crashes or disagrees with training.
---

# Scratch

Scratch is an Expo app whose chatbot is a small decoder transformer written in this repo. Read the reference that matches the task. Do not infer the live model from `trainer/model.py` alone.

## Which file is the model

| File | Role |
| --- | --- |
| `trainer/model.py` `CONFIG` | Shape of the run `trainer/train.py` is training. Not what the app loads until export. |
| `src/llm/weights.json` | Trained weights the web app and `export:pte` load. |
| `src/llm/story.json` | Config and parameter count the native app displays and allocates tensors from. |
| `src/llm/vocab.json` | Word pieces the native app installs. |
| `assets/scratch.pte` | ExecuTorch program the phone runs. |

`story.json` can be an older, smaller model while `CONFIG` is the next one. Read `story.json` before changing native tensor shapes.

## Keep `scratch.pte` in git

Do not gitignore it. `src/llm/engine.native.ts` imports it, and a clone without the file cannot bundle the native app. `trainer/data/` and `trainer/checkpoints/` are the regenerable local files and are already ignored.

After `npm run export:pte`, commit `assets/scratch.pte`, `src/llm/vocab.json`, and `src/llm/story.json` together with the `weights.json` they came from. Export reads `weights.json`. It does not read the checkpoint.

## Do not

- Kill or start a second `trainer/train.py` while one is running. It writes `src/llm/weights.json` only on the final step.
- Add `babel.config.js`. `babel-preset-expo` already adds `react-native-worklets/plugin`. An extra config disables Expo's default transformer.
- Edit `ios/` or `android/`. They are generated. Change `app.json` and config plugins.
- Upgrade `react-native-reanimated` past 4.7.0 or `react-native-worklets` past 0.13.0. ExecuTorch 0.11 requires worklets `<0.14`, and Reanimated 4.8 requires 0.14.
- Put an XNNPACK delegate back into `assets/scratch.pte`. The iOS XNNPACK runtime SIGSEGVs inside `xnn_invoke_runtime` on this graph. Export uses portable kernels and rejects a file that still contains `Xnnpack`.

## References

- [architecture.md](architecture.md) — directories, two runtimes, and the train-to-app path
- [model.md](model.md) — tokenizer, weight layout, loss, and the `.pte` contract
- [app.md](app.md) — navigation, ExecuTorch call, and generation stops
