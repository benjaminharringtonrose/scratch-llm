import { Asset } from "expo-asset";
import { useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import { StyleSheet, View } from "react-native";
import { WebView, type WebViewMessageEvent } from "react-native-webview";
import editorHtml from "../../assets/editor.html";
import type { EditorCommand, EditorDiagnostic, EditorLanguage, FromEditor, ToEditor } from "@/playground/editorProtocol";
import { colors } from "@/theme";

/** See SandboxHost: react-native-webview's default extra-props type collapses to `never`. */
type NoExtraProps = Record<never, never>;

export const EDITOR_MIN_HEIGHT = 220;

/** What the playground can do to the editor from outside it, such as the key row above the keyboard. */
export type CodeEditorHandle = {
  insert: (text: string) => void;
  command: (command: EditorCommand) => void;
  focus: () => void;
  blur: () => void;
};

export type CodeEditorProps = {
  ref?: Ref<CodeEditorHandle>;
  /** The code to open with. Later changes to it are ignored: the editor owns the text from then on. */
  initialCode: string;
  language: EditorLanguage;
  /** Problems to underline, from the last run. */
  diagnostics: EditorDiagnostic[];
  onChange: (code: string) => void;
  onFocusChange?: (focused: boolean) => void;
  /** The cursor's top and bottom, in points from the top of the editor. */
  onCaret?: (top: number, bottom: number) => void;
  onRun?: () => void;
  /** Start with the cursor in the editor and the keyboard up, as for a new, empty snippet. */
  autoFocus?: boolean;
};

// The page is the same for every editor, so it is loaded once and kept.
let editorUri: Promise<string> | null = null;
function loadEditor(): Promise<string> {
  editorUri ??= Asset.loadAsync(editorHtml).then(([asset]) => asset.localUri ?? asset.uri);
  return editorUri;
}

/**
 * The playground's code editor: CodeMirror (sandbox/editor.ts) in a WebView that grows with its
 * code, so the screen scrolls rather than the editor.
 */
export function CodeEditor({ ref, initialCode, language, diagnostics, onChange, onFocusChange, onCaret, onRun, autoFocus }: CodeEditorProps) {
  const web = useRef<WebView<NoExtraProps>>(null);
  const ready = useRef(false);
  // The text as the editor last reported it, so a restarted page gets the edits back.
  const latest = useRef(initialCode);
  const current = useRef({ language, diagnostics });
  const [uri, setUri] = useState<string | null>(null);
  const [height, setHeight] = useState(EDITOR_MIN_HEIGHT);
  const [shown, setShown] = useState(false);

  useEffect(() => {
    let cancelled = false;
    loadEditor()
      .then((loaded) => {
        if (!cancelled) setUri(loaded);
      })
      .catch((error) => console.error("The code editor could not load:", error));
    return () => {
      cancelled = true;
    };
  }, []);

  const send = useCallback((message: ToEditor) => {
    web.current?.injectJavaScript(`window.__editorReceive && window.__editorReceive(${JSON.stringify(message)}); true;`);
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      insert: (text) => send({ type: "insert", text }),
      command: (command) => send({ type: "command", command }),
      focus: () => send({ type: "focus" }),
      blur: () => send({ type: "blur" }),
    }),
    [send],
  );

  useEffect(() => {
    current.current.language = language;
    if (ready.current) send({ type: "language", language });
  }, [language, send]);

  useEffect(() => {
    current.current.diagnostics = diagnostics;
    if (ready.current) send({ type: "diagnostics", items: diagnostics });
  }, [diagnostics, send]);

  const onMessage = (event: WebViewMessageEvent) => {
    let message: FromEditor;
    try {
      message = JSON.parse(event.nativeEvent.data);
    } catch {
      return;
    }
    switch (message.type) {
      case "ready":
        ready.current = true;
        send({ type: "init", code: latest.current, language: current.current.language });
        if (current.current.diagnostics.length > 0) send({ type: "diagnostics", items: current.current.diagnostics });
        if (autoFocus) send({ type: "focus" });
        break;
      case "change":
        latest.current = message.code;
        onChange(message.code);
        break;
      case "height":
        setHeight(Math.max(EDITOR_MIN_HEIGHT, message.height));
        setShown(true);
        break;
      case "focus":
        onFocusChange?.(message.focused);
        break;
      case "caret":
        onCaret?.(message.top, message.bottom);
        break;
      case "run":
        onRun?.();
        break;
    }
  };

  // The OS can end the page's process when memory runs low; start it again with the current code.
  const restart = () => {
    ready.current = false;
    web.current?.reload();
  };

  const folder = uri ? uri.slice(0, uri.lastIndexOf("/") + 1) : undefined;
  return (
    <View style={[styles.frame, { height }]}>
      {uri ? (
        <WebView<NoExtraProps>
          ref={web}
          source={{ uri }}
          originWhitelist={["*"]}
          allowFileAccess
          allowFileAccessFromFileURLs
          allowingReadAccessToURL={folder}
          onMessage={onMessage}
          onContentProcessDidTerminate={restart}
          onRenderProcessGone={restart}
          scrollEnabled={false}
          bounces={false}
          overScrollMode="never"
          automaticallyAdjustContentInsets={false}
          contentInsetAdjustmentBehavior="never"
          hideKeyboardAccessoryView
          keyboardDisplayRequiresUserAction={false}
          setSupportMultipleWindows={false}
          showsVerticalScrollIndicator={false}
          showsHorizontalScrollIndicator={false}
          webviewDebuggingEnabled={__DEV__}
          style={[styles.web, !shown && styles.hidden]}
          containerStyle={styles.web}
        />
      ) : null}
    </View>
  );
}

const styles = StyleSheet.create({
  frame: {
    backgroundColor: colors.codeBlock,
  },
  web: {
    flex: 1,
    backgroundColor: colors.codeBlock,
  },
  hidden: {
    opacity: 0,
  },
});
