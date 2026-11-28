# Architecture

## App

`index.ts` is the entry. Its first import is `react-native-gesture-handler`, then it registers `App.tsx`.

`App.tsx` wraps `GestureHandlerRootView`, `SafeAreaProvider`, and `NavigationContainer`. `src/navigation/RootNavigator.tsx` is a native stack with one screen, and that screen is the left drawer. The stack header is transparent, has no title, and leaves `scrollEdgeEffects` at the default `automatic`. Do not put a stack inside each drawer screen, and do not replace the header with a custom bar. `Chat` is the conversation. `HowItWorks` is the explanation screen, labeled "How it works". Do not bring back Expo Router or `src/app/`.

`src/components/ChatScreen.tsx` renders the thread and calls `useStoryEngine()` from `@/llm/engine`. Metro resolves that import:

- `src/llm/engine.ts` on web. Loads `weights.json` and runs `src/llm/model.ts`.
- `src/llm/engine.native.ts` on iOS and Android. Loads `assets/scratch.pte` with `react-native-executorch`.

Both return `{ config, paramCount, runtime, lastLogits }`. `src/llm/generate.ts` only needs `config.maxSeq` and `lastLogits`.

## Train to phone

```
trainer/prepare.py
  -> trainer/data/blocks.npy, trainer/data/vocab.json   (gitignored)
trainer/train.py
  -> trainer/checkpoints/latest.pt                      (gitignored)
  -> src/llm/weights.json                               (final step only)
npm run export:pte
  -> assets/scratch.pte, src/llm/vocab.json, src/llm/story.json
```

`npm run train` is `scripts/train.ts`. That is a separate character-level model and writes `src/llm/weights.chat.json`. The app never imports that file.

Python lives in `trainer/.venv` (uv, Python 3.12, gitignored). Run trainer scripts with `trainer/.venv/bin/python`. There is no `pip` module. Use `uv pip --python trainer/.venv/bin/python` to add packages. `executorch` must stay 1.6.0 to match `react-native-executorch` 0.11.1.

## Native app constraints

- Expo SDK 58. Install Expo packages with `npx expo install`.
- ExecuTorch is native. The phone needs a native build (`npm run ios` targets the device `benji`). Expo Go cannot load it. `npm run ios:release` installs a Release build on that phone with the JavaScript bundle embedded, so Metro does not need to be running.
- `package.json` `"react-native-executorch": { "backends": ["xnnpack"] }` limits the downloaded backend. The exported program itself must still be portable kernels.
- `metro.config.js` adds `pte` to `assetExts`. `src/types/assets.d.ts` declares `*.pte`.
- `app.json` sets iOS deployment target 17.0 and Android `minSdkVersion` 26. Android predictive back is off because React Navigation does not support it.
