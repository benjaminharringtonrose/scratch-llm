# App runtime

## Generation

`src/llm/generate.ts` samples by default: repetition penalty 1.2 on pieces already in the reply, no repeated 3-gram of reply pieces, temperature 0.7, top-k 40, top-p 0.9. `temperature: 0` is greedy; `scripts/selfcheck.ts` and `scripts/train.ts` pass it because they assert exact replies. Penalty and n-gram ban are off for the character tokenizer. Each step bans pad, bos, user, and (with a vocab) unk. It stops on eos, pad, bos, or user. In greedy mode a repeat of the last four ids stops and drops the repeat.

`maxNew` is 80 with a vocab and 96 for the character tokenizer. A reply that hits `maxNew` is trimmed to its last `.`, `!`, or `?`. `presentReply` capitalizes the start, the character after `.`, `!`, or `?`, and the word `i`.

`fitContext` in `src/llm/context.ts` (and `trainer/context.py`, which `eval.py` uses) shortens a row that is past `maxSeq`. It drops the oldest whole turns, keeps bos, and keeps newer user and bot spans intact, including their markers. A span that still does not fit keeps its marker and the end of its text. The in-progress reply, the bot span that has not emitted eos, is kept ahead of older turns. There is no KV cache: every token recomputes the whole row, and positions are the learned table indexed from the start of that row.

`ChatScreen` marks app-written bubbles (`I do not have a reply for that yet.`, `Something went wrong while generating that.`) as `synthetic` and leaves them and empty replies out of the history it sends. Log the error before treating that string as the model having nothing to say.

## Tokenizer

`src/llm/tokenizer.ts` `installVocab` takes either a word list (older exports) or `{ kind: "bpe", pieces, merges }`. BPE is byte-level with the GPT-2 byte-to-character table, pretokenizer `/ ?[a-z]+| ?[0-9]| ?[^\sa-z0-9]+|\s+/g` after lowercasing, straight apostrophes, and collapsed whitespace. BPE ids are offset by the six specials, so typed `<user>` stays text. `decodeIds` replaces the old `appendPiece`. After changing `trainer/text.py` or the TypeScript tokenizer, run `npm run check:tokenizer`.

## Web weights

`src/llm/load.ts` loads `assets/weights.bin` through `Asset.loadAsync` and `fetch`, then `src/llm/weightsBin.ts` decodes float16 into `Float64Array`s using `story.json` `params` (`[name, length]` in `export_params` order). `loadModel()` caches one promise and clears it on failure so a retry can reload. `engine.ts` shows `loading` until it resolves.

## ExecuTorch on the worklet

`engine.native.ts` creates the int64 token tensor, int64 index tensor, and float32 logits tensor on the React Native JS thread. `loadModel` and `score` run on the ExecuTorch worklet via `wrapAsync`.

Two worklet constraints already caused failed replies:

- Return a new `Float32Array` from `getData` every call. The worklet runtime caches a returned typed array, so the next token reuses a stale copy.
- Pass `ids.slice()` into `wrapAsync`. In development the runtime freezes arrays it receives, and `ids.push` then throws `cannot add a new property`.

`setData` copies a typed array and throws on a byte-length mismatch. A SIGSEGV in `xnn_invoke_runtime` is the XNNPACK delegate, not a JavaScript exception. Keep the portable `.pte`.

Dispose tensors and the model on unmount. A second dispose throws. The cleanup already swallows that.

## Navigation

Screens are components under `src/`. The root navigator is a native stack. Its only screen is the left drawer, which registers `Chat` and `HowItWorks`. The stack header is transparent and has no title. `scrollEdgeEffects` stays at the default. The menu button calls the opener the drawer registers, because the button sits on the parent stack. Chat sets the new-chat button through `navigation.getParent().setOptions` while focused.

Keyboard handling uses `react-native-keyboard-controller` (1.22.7), not `KeyboardAvoidingView`. `App.tsx` wraps the tree in `KeyboardProvider`. Screens live in `src/screens/`; reusable pieces live in `src/components/`. Do not define components inside a screen file. In `src/screens/ChatScreen.tsx`, a `KeyboardGestureArea` (interactive dismissal, linked to the input by `nativeID="chat-input"`) holds the `FlatList` and a `KeyboardStickyView` with the suggestions and composer. The list renders through `renderScrollComponent` with `KeyboardChatScrollView`, which lifts messages by the keyboard height. The composer is in layout flow above the bottom safe area, so the list `offset` and the sticky view's `opened` offset are both `max(insets.bottom - 12, 0)`. Scroll to the latest message through the `KeyboardChatScrollView` ref, not `FlatList.scrollToEnd`, which stops short with the keyboard open. The list is not inverted. The native module needs a development build, and the guide is https://kirillzyusko.github.io/react-native-keyboard-controller/docs/guides/building-chat-app.

Conversations are saved by `src/chats/store.ts` in `localStorage` (the browser's on web; `expo-sqlite/localStorage/install` on native, so no wasm setup is needed). Keys: `scratch.chats` holds the newest-first index, `scratch.chat.<id>` holds each chat's messages. The current chat is the `Chat` route's `chatId` param: no param is a new, unsaved chat; the first send creates an id and sets the param. Chat saves when a reply finishes or is stopped, not during streaming. `src/components/ChatDrawer.tsx` is the drawer content: New chat, How it works, then the saved chats with a delete button each. Lists pad their content by `useHeaderHeight()` so the first screenful starts below the bar and later scrolls under it. Colors come from `src/theme/colors.ts`. Use those names in styles and in `navigationTheme`. Do not add a new hex value in a component.

## Checks

`npx tsc --noEmit` and `npx expo lint` before finishing an app change. `ChatScreen` has an existing `react-hooks/exhaustive-deps` warning for `scrollToLatest`. Do not add that function to the effect dependency array. It would scroll to the bottom on every render.
