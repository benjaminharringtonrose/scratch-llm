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

Scratch is a chat app whose language model is written and trained in this repo: a TypeScript transformer for web, an ExecuTorch program for iOS and Android, and a PyTorch trainer in `trainer/`.

Before changing the model, trainer, data, ExecuTorch export, or chat runtime, read `.cursor/skills/scratch-chat/SKILL.md`. It starts with commands that show what the app currently ships and whether a training run is in progress. The shipped weights and `assets/scratch.pte` can be an older model than `trainer/model.py`. Keep `assets/weights.bin` in git. `assets/scratch.pte` is gitignored and rebuilt locally from `weights.bin`.

Model commands (Python lives in `trainer/.venv`):

```bash
npm run model:data        # build training data and tokenizer
npm run model:train       # train (hours); resumable; never run two at once
npm run model:export      # best checkpoint -> scratch.pte, weights.bin, story.json, vocab.json
npm run check             # TypeScript autodiff and generation self-test
npm run check:forward     # TypeScript forward == PyTorch
npm run check:tokenizer   # TypeScript BPE == Python BPE
npm run check:weights     # shipped weights give the same logits in TypeScript and PyTorch
```

`docs/model-improvements.md` is the model review and its implementation status.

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
