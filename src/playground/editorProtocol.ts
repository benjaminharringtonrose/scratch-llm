/**
 * Messages between the app and the playground's code editor, a CodeMirror page (sandbox/editor.ts,
 * built into assets/editor.html) shown in a WebView on iOS and Android and in an iframe on the web.
 * Both directions send JSON strings.
 */

export type EditorLanguage = "typescript" | "javascript";

/** A problem to underline: `line` counts from 1. */
export type EditorDiagnostic = { line: number; message: string };

export type EditorCommand = "indent" | "dedent" | "undo" | "redo";

export type ToEditor =
  | { type: "init"; code: string; language: EditorLanguage }
  | { type: "language"; language: EditorLanguage }
  | { type: "diagnostics"; items: EditorDiagnostic[] }
  /** Typed from the key row above the keyboard: brackets and quotes close themselves, and a line break
   * indents the next line, as when typed. */
  | { type: "insert"; text: string }
  | { type: "command"; command: EditorCommand }
  /** Puts the cursor at the end and brings up the keyboard. */
  | { type: "focus" }
  | { type: "blur" };

export type FromEditor =
  | { type: "ready" }
  | { type: "change"; code: string }
  /** The height the whole document needs, in CSS pixels (the same as points). */
  | { type: "height"; height: number }
  | { type: "focus"; focused: boolean }
  /** Where the cursor is, from the top of the editor, so the app can scroll it into view. */
  | { type: "caret"; top: number; bottom: number }
  /** Cmd-Enter or Ctrl-Enter on a hardware keyboard. */
  | { type: "run" };
