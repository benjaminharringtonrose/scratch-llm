This is an Expo/React Native mobile application. Prioritize mobile-first patterns, performance, and cross-platform compatibility.

## Expo has changed — do not trust your training data

Expo ships breaking changes every SDK release. APIs you remember are likely renamed, moved, or removed. Before writing any code that touches an Expo, EAS, or React Native API:

1. Read the major version of the `expo` package in `package.json`.
2. Fetch the matching versioned docs: `https://docs.expo.dev/versions/v<major>.0.0/`
3. For anything else, fetch https://docs.expo.dev/llms.txt — an index of all Expo docs with corrections to common LLM misconceptions. Follow its links to the specific page you need; never answer from memory.

## Commands

Use `bunx` instead of `npx` if the project uses bun (`bun.lock` present).

```bash
npx expo install <package>  # ALWAYS use instead of npm/yarn/pnpm/bun add — resolves SDK-compatible versions
npx expo start              # start the dev server
npx expo lint               # lint
npx tsc --noEmit            # typecheck
npx expo-doctor             # diagnose dependency and config issues
npx expo install --fix      # fix incompatible package versions
```

Run lint and typecheck before declaring any task done.

## Codebase

Scratch is a chat app whose language model is written and trained in this repo: a Llama-style transformer trained from scratch with the PyTorch trainer in `trainer/`, run on device as a KV-cache ExecuTorch program (iOS and Android) and by a TypeScript inference model on web.

Before changing the model, trainer, data, ExecuTorch export, or chat runtime, read `.cursor/skills/scratch-chat/SKILL.md`. It starts with commands that show what the app currently ships and whether a training run is in progress. `src/llm/manifest.json` describes the shipped model, which can be older than `trainer/model.py`. `assets/scratch.pte` and `assets/weights.bin` are gitignored; `npm run model:pull` downloads them for the committed manifest, and `npm run model:export` rebuilds them from a checkpoint.

Model commands (Python lives in `trainer/.venv`; run configs in `trainer/runs/`):

```bash
npm run model:data                       # download and tokenize training data, train the tokenizer
npm run model:train -- trainer/runs/X.json   # pretrain (resumable; never run two on one run)
npm run model:sft -- trainer/runs/sft.json   # chat fine-tuning
npm run model:eval -- <checkpoint>       # knowledge and conversation scores
npm run model:export -- <checkpoint>     # -> scratch.pte, weights.bin, manifest.json, vocab.json
npm run model:pull                       # download the shipped scratch.pte and weights.bin
npm run check                            # Python and TypeScript agree on model, tokenizer, weights
npm run pod -- <command>                 # drive training on a Runpod pod (scripts/pod.sh)
```

`docs/scaling-plan.md` is the plan behind the current model and its results.

## Navigation & Routing

- Use **React Navigation**. The root stack is `src/navigation/RootNavigator.tsx`. Screens are components under `src/`. Do not add Expo Router routes.
- `@react-navigation/drawer` is installed for the drawer. Import `createDrawerNavigator` from `@react-navigation/drawer`.
- Import `NavigationContainer` and navigation hooks from `@react-navigation/native`.
- Docs: https://reactnavigation.org/docs/getting-started

## Building with EAS

Use EAS to build, sign, and submit the app in the cloud (`eas build`, `eas submit`) and to ship over-the-air updates (`eas update`) — no local Xcode or Android Studio required. Run EAS CLI as `bunx eas-cli <command>` in Bun projects, or `npx eas-cli@latest <command>` otherwise; substitute that for bare `eas` in docs examples.
Docs: https://docs.expo.dev/eas/index.md

## Rules

- If `ios/` and `android/` directories do not exist, they are generated (Continuous Native Generation). Never create or edit them by hand — configure native behavior in `app.json` and config plugins.
- Expo Go only includes its bundled native modules. After adding a library with native code, the app needs a development build: `npx expo run:ios|android` locally, or `eas build --profile development`.
- Prefer recommended Expo modules over third-party libraries, and check your available skills before adding dependencies. Docs: https://docs.expo.dev/versions/latest/index.md
