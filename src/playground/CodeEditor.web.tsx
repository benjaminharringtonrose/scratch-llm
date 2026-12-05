import { Asset } from "expo-asset";
import { createElement, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { StyleSheet, View } from "react-native";
import editorHtml from "../../assets/editor.html";
import type { CodeEditorProps } from "@/playground/CodeEditor";
import type { FromEditor, ToEditor } from "@/playground/editorProtocol";
import { colors } from "@/theme";

export type { CodeEditorHandle, CodeEditorProps } from "@/playground/CodeEditor";

export const EDITOR_MIN_HEIGHT = 220;

let editorUri: Promise<string> | null = null;
function loadEditor(): Promise<string> {
  editorUri ??= Asset.loadAsync(editorHtml).then(([asset]) => asset.localUri ?? asset.uri);
  return editorUri;
}

/** Web version of the code editor: the same CodeMirror page in an iframe, spoken to with postMessage. */
export function CodeEditor({ ref, initialCode, language, diagnostics, onChange, onFocusChange, onCaret, onRun, autoFocus }: CodeEditorProps) {
  const [uri, setUri] = useState<string | null>(null);
  const [frame, setFrame] = useState<HTMLIFrameElement | null>(null);
  const [height, setHeight] = useState(EDITOR_MIN_HEIGHT);
  const ready = useRef(false);
  const latest = useRef(initialCode);
  const current = useRef({ language, diagnostics, onChange, onFocusChange, onCaret, onRun });

  useEffect(() => {
    current.current = { language, diagnostics, onChange, onFocusChange, onCaret, onRun };
  });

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

  const send = useCallback(
    (message: ToEditor) => frame?.contentWindow?.postMessage(JSON.stringify({ editor: true, ...message }), "*"),
    [frame],
  );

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
    if (ready.current) send({ type: "language", language });
  }, [language, send]);

  useEffect(() => {
    if (ready.current) send({ type: "diagnostics", items: diagnostics });
  }, [diagnostics, send]);

  useEffect(() => {
    if (!frame) return;
    const onMessage = (event: MessageEvent) => {
      if (event.source !== frame.contentWindow || typeof event.data !== "string") return;
      let message: FromEditor;
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      const props = current.current;
      switch (message.type) {
        case "ready":
          ready.current = true;
          send({ type: "init", code: latest.current, language: props.language });
          if (props.diagnostics.length > 0) send({ type: "diagnostics", items: props.diagnostics });
          if (autoFocus) send({ type: "focus" });
          break;
        case "change":
          latest.current = message.code;
          props.onChange(message.code);
          break;
        case "height":
          setHeight(Math.max(EDITOR_MIN_HEIGHT, message.height));
          break;
        case "focus":
          props.onFocusChange?.(message.focused);
          break;
        case "caret":
          props.onCaret?.(message.top, message.bottom);
          break;
        case "run":
          props.onRun?.();
          break;
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [frame, send, autoFocus]);

  return (
    <View style={[styles.frame, { height }]}>
      {uri
        ? createElement("iframe", {
            ref: setFrame,
            src: uri,
            title: "Code editor",
            style: { width: "100%", height: "100%", border: 0, display: "block", background: colors.codeBlock },
          })
        : null}
    </View>
  );
}

const styles = StyleSheet.create({
  frame: {
    backgroundColor: colors.codeBlock,
  },
});
