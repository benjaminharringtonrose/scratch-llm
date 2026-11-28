# App runtime

## Generation

`src/llm/generate.ts` is greedy. Each step bans pad, bos, and user by writing `-Infinity`. When a word vocab is installed it also bans unk. It stops on eos, pad, bos, or user, and stops if the last four generated ids repeat the four before them.

`maxNew` is 48 with a word vocab and 96 for the character tokenizer. `presentReply` capitalizes the start of the string and the character after `.`, `!`, or `?`.

The chat catch replaces the bubble with `Something went wrong while generating that.` Log the error before treating that string as the model having nothing to say.

## ExecuTorch on the worklet

`engine.native.ts` creates the int64 token tensor, int64 index tensor, and float32 logits tensor on the React Native JS thread. `loadModel` and `score` run on the ExecuTorch worklet via `wrapAsync`.

Two worklet constraints already caused failed replies:

- Return a new `Float32Array` from `getData` every call. The worklet runtime caches a returned typed array, so the next token reuses a stale copy.
- Pass `ids.slice()` into `wrapAsync`. In development the runtime freezes arrays it receives, and `ids.push` then throws `cannot add a new property`.

`setData` copies a typed array and throws on a byte-length mismatch. A SIGSEGV in `xnn_invoke_runtime` is the XNNPACK delegate, not a JavaScript exception. Keep the portable `.pte`.

Dispose tensors and the model on unmount. A second dispose throws. The cleanup already swallows that.

## Navigation

Screens are components under `src/`. The root navigator is a native stack. Its only screen is the left drawer, which registers `Chat` and `HowItWorks`. The stack header is transparent and has no title. `scrollEdgeEffects` stays at the default. The menu button calls the opener the drawer registers, because the button sits on the parent stack. Chat sets the new-chat button through `navigation.getParent().setOptions` while focused. Lists pad their content by `useHeaderHeight()` so the first screenful starts below the bar and later scrolls under it. Colors come from `src/theme/colors.ts`. Use those names in styles and in `navigationTheme`. Do not add a new hex value in a component.

## Checks

`npx tsc --noEmit` and `npx expo lint` before finishing an app change. `ChatScreen` has an existing `react-hooks/exhaustive-deps` warning for `scrollToLatest`. Do not add that function to the effect dependency array. It would scroll to the bottom on every render.
