import { forwardRef, useCallback, type RefCallback } from "react";
import type { ScrollViewProps } from "react-native";
import {
  KeyboardChatScrollView,
  type KeyboardChatScrollViewProps,
  type KeyboardChatScrollViewRef,
} from "react-native-keyboard-controller";

export type { KeyboardChatScrollViewRef };

type Props = ScrollViewProps & {
  chatScrollViewRef: { current: KeyboardChatScrollViewRef | null };
  /** Distance between the bottom of the screen and the list; the keyboard lifts content by the rest. */
  offset: number;
  keyboardLiftBehavior?: KeyboardChatScrollViewProps["keyboardLiftBehavior"];
};

/**
 * Scroll component for the chat `FlatList`. `FlatList.scrollToEnd` stops short while the
 * keyboard is open, so this also hands its instance to `chatScrollViewRef`.
 */
export const ChatScrollView = forwardRef<KeyboardChatScrollViewRef, Props>(
  ({ chatScrollViewRef, ...props }, ref) => {
    const combinedRef: RefCallback<KeyboardChatScrollViewRef> = useCallback(
      (instance) => {
        if (typeof ref === "function") ref(instance);
        else if (ref) ref.current = instance;
        chatScrollViewRef.current = instance;
      },
      [ref, chatScrollViewRef],
    );
    return (
      <KeyboardChatScrollView
        ref={combinedRef}
        automaticallyAdjustContentInsets={false}
        contentInsetAdjustmentBehavior="never"
        keyboardDismissMode="interactive"
        {...props}
      />
    );
  },
);
ChatScrollView.displayName = "ChatScrollView";
