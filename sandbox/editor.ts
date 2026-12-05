// The playground's code editor: CodeMirror 6 in a page of its own (built into assets/editor.html by
// scripts/build-editor.ts), shown in a WebView on iOS and Android and an iframe on the web. It speaks
// the messages in src/playground/editorProtocol.ts. Colors are the app's own, and match the chat's
// code blocks.

import { autocompletion, closeBrackets, closeBracketsKeymap, completionKeymap, insertBracket } from "@codemirror/autocomplete";
import { defaultKeymap, history, historyKeymap, indentLess, indentMore, insertNewlineAndIndent, redo, undo } from "@codemirror/commands";
import { javascript } from "@codemirror/lang-javascript";
import { bracketMatching, HighlightStyle, indentOnInput, indentUnit, syntaxHighlighting, syntaxTree } from "@codemirror/language";
import { type Diagnostic, setDiagnostics } from "@codemirror/lint";
import { highlightSelectionMatches } from "@codemirror/search";
import { Compartment, EditorState, type Extension, RangeSetBuilder } from "@codemirror/state";
import {
  Decoration,
  type DecorationSet,
  drawSelection,
  EditorView,
  highlightActiveLine,
  highlightActiveLineGutter,
  highlightSpecialChars,
  keymap,
  lineNumbers,
  placeholder,
  ViewPlugin,
  type ViewUpdate,
} from "@codemirror/view";
import { tags as t } from "@lezer/highlight";
import { JS_BUILTINS } from "../src/llm/highlight";
import type { EditorLanguage, FromEditor, ToEditor } from "../src/playground/editorProtocol";
import { colors } from "../src/theme/colors";

type Host = { ReactNativeWebView?: { postMessage(message: string): void }; __editorReceive?: (message: ToEditor) => void };
const host = window as unknown as Host;

function post(message: FromEditor) {
  const text = JSON.stringify(message);
  if (host.ReactNativeWebView) host.ReactNativeWebView.postMessage(text);
  else window.parent.postMessage(text, "*");
}

const MONO = /Android/.test(navigator.userAgent) ? "monospace" : "ui-monospace, Menlo, monospace";
const PADDING_TOP = 10;
const PADDING_BOTTOM = 12;

// --- Look -------------------------------------------------------------------------------------------

/** A wavy underline, drawn the way CodeMirror's lint package draws its own. */
function squiggle(color: string): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="6" height="3"><path d="m0 2.5 l2 -1.5 l1 0 l2 1.5 l1 0" stroke="${color}" fill="none" stroke-width="1.1"/></svg>`;
  return `url('data:image/svg+xml,${encodeURIComponent(svg)}')`;
}

const theme = EditorView.theme(
  {
    "&": { color: colors.ink, backgroundColor: colors.codeBlock, fontSize: "14px" },
    "&.cm-focused": { outline: "none" },
    ".cm-scroller": { fontFamily: MONO, lineHeight: "20px", minHeight: "100vh", alignItems: "flex-start" },
    ".cm-content": { padding: `${PADDING_TOP}px 0 ${PADDING_BOTTOM}px`, caretColor: colors.accent },
    ".cm-line": { padding: "0 12px 0 6px" },
    ".cm-cursor, .cm-dropCursor": { borderLeftColor: colors.accent, borderLeftWidth: "2px" },
    "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground, ::selection": {
      backgroundColor: "rgba(232, 161, 90, 0.28)",
    },
    ".cm-activeLine": { backgroundColor: "rgba(255, 255, 255, 0.035)" },
    ".cm-gutters": { backgroundColor: colors.codeBlock, color: "#5f584f", border: "none" },
    ".cm-lineNumbers .cm-gutterElement": { padding: "0 4px 0 10px", minWidth: "22px" },
    ".cm-activeLineGutter": { backgroundColor: "transparent", color: colors.muted },
    ".cm-matchingBracket, &.cm-focused .cm-matchingBracket": {
      backgroundColor: "rgba(232, 161, 90, 0.18)",
      outline: `1px solid rgba(232, 161, 90, 0.45)`,
      color: "inherit",
    },
    ".cm-nonmatchingBracket": { color: colors.danger },
    ".cm-selectionMatch": { backgroundColor: "rgba(143, 184, 216, 0.16)" },
    ".cm-placeholder": { color: colors.placeholder },
    ".cm-tooltip": {
      backgroundColor: colors.surface,
      color: colors.ink,
      border: `1px solid ${colors.outline}`,
      borderRadius: "8px",
      overflow: "hidden",
      fontFamily: MONO,
      fontSize: "13px",
    },
    ".cm-tooltip-autocomplete > ul > li": { padding: "4px 10px" },
    ".cm-tooltip-autocomplete > ul > li[aria-selected]": { backgroundColor: colors.chip, color: colors.accent },
    ".cm-completionIcon": { display: "none" },
    ".cm-completionDetail": { color: colors.muted, fontStyle: "normal", marginLeft: "8px" },
    ".cm-lintRange-error": { backgroundImage: squiggle(colors.danger), backgroundColor: "rgba(239, 138, 122, 0.1)" },
    ".cm-diagnostic-error": { borderLeft: `3px solid ${colors.danger}`, padding: "6px 10px", whiteSpace: "pre-wrap" },
    ".cm-tooltip-lint": { maxWidth: "min(90vw, 420px)" },
    ".cm-builtin": { color: colors.syntaxBuiltin },
  },
  { dark: true },
);

/** The same colors as the chat's code blocks (src/components/CodeBlock.tsx). */
const highlightStyle = HighlightStyle.define([
  {
    tag: [t.keyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword, t.operatorKeyword, t.modifier, t.self, t.bool, t.null, t.atom],
    color: colors.syntaxKeyword,
  },
  { tag: [t.string, t.special(t.string), t.regexp, t.escape], color: colors.syntaxString },
  { tag: [t.number, t.integer, t.float], color: colors.syntaxNumber },
  { tag: [t.comment, t.lineComment, t.blockComment, t.docComment], color: colors.syntaxComment, fontStyle: "italic" },
  {
    tag: [t.function(t.variableName), t.function(t.definition(t.variableName)), t.function(t.propertyName)],
    color: colors.syntaxFunction,
  },
  { tag: [t.typeName, t.className, t.namespace, t.definition(t.typeName)], color: colors.syntaxType },
  { tag: [t.standard(t.variableName)], color: colors.syntaxBuiltin },
  { tag: [t.punctuation, t.bracket, t.operator, t.separator], color: colors.body },
]);

/** `console`, `Math`, `JSON` and the rest of the globals the chat colors as built-ins. */
const builtins = new Set(JS_BUILTINS);
const builtinMark = Decoration.mark({ class: "cm-builtin" });

function builtinDecorations(view: EditorView): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>();
  for (const { from, to } of view.visibleRanges) {
    syntaxTree(view.state).iterate({
      from,
      to,
      enter: (node) => {
        if (node.name === "VariableName" && builtins.has(view.state.doc.sliceString(node.from, node.to))) {
          builder.add(node.from, node.to, builtinMark);
        }
      },
    });
  }
  return builder.finish();
}

const builtinHighlighter = ViewPlugin.fromClass(
  class {
    decorations: DecorationSet;
    constructor(view: EditorView) {
      this.decorations = builtinDecorations(view);
    }
    update(update: ViewUpdate) {
      if (update.docChanged || update.viewportChanged || syntaxTree(update.startState) !== syntaxTree(update.state)) {
        this.decorations = builtinDecorations(update.view);
      }
    }
  },
  { decorations: (plugin) => plugin.decorations },
);

// --- Behavior ---------------------------------------------------------------------------------------

/** Phone keyboards type curly quotes and long dashes; code needs the plain ones. */
const straightQuotes = EditorView.inputHandler.of((view, from, to, text) => {
  const fixed = text.replace(/[“”]/g, '"').replace(/[‘’]/g, "'").replace(/—/g, "--");
  if (fixed === text) return false;
  view.dispatch({ changes: { from, to, insert: fixed }, selection: { anchor: from + fixed.length }, userEvent: "input.type" });
  return true;
});

const languageSupport = new Compartment();
const languageFor = (language: EditorLanguage) => javascript({ typescript: language === "typescript" });

let lastHeight = 0;
let focused = false;

function reportHeight(view: EditorView) {
  const height = Math.ceil(view.contentHeight + PADDING_TOP + PADDING_BOTTOM);
  if (height !== lastHeight) {
    lastHeight = height;
    post({ type: "height", height });
  }
}

function reportCaret(view: EditorView) {
  view.requestMeasure({
    read: (v) => v.coordsAtPos(v.state.selection.main.head),
    write: (coords) => {
      if (coords) post({ type: "caret", top: Math.floor(coords.top), bottom: Math.ceil(coords.bottom) });
    },
  });
}

const reporter = EditorView.updateListener.of((update) => {
  if (update.docChanged) {
    post({ type: "change", code: update.state.doc.toString() });
    // Underlines are from the last run; once the code changes they may point at the wrong place.
    if (update.transactions.some((tr) => tr.isUserEvent("input") || tr.isUserEvent("delete") || tr.isUserEvent("undo") || tr.isUserEvent("redo"))) {
      update.view.dispatch(setDiagnostics(update.state, []));
    }
  }
  if (update.geometryChanged || update.docChanged) reportHeight(update.view);
  if (update.focusChanged) {
    focused = update.view.hasFocus;
    post({ type: "focus", focused });
  }
  if (focused && (update.selectionSet || update.focusChanged || update.geometryChanged)) reportCaret(update.view);
});

function runKey(): boolean {
  post({ type: "run" });
  return true;
}

function extensions(language: EditorLanguage): Extension[] {
  return [
    lineNumbers(),
    highlightActiveLineGutter(),
    highlightSpecialChars(),
    history(),
    drawSelection(),
    EditorState.allowMultipleSelections.of(true),
    indentOnInput(),
    indentUnit.of("  "),
    EditorState.tabSize.of(2),
    syntaxHighlighting(highlightStyle),
    builtinHighlighter,
    bracketMatching(),
    closeBrackets(),
    autocompletion({ icons: false }),
    highlightActiveLine(),
    highlightSelectionMatches(),
    EditorView.lineWrapping,
    straightQuotes,
    placeholder("// Write or paste code here"),
    EditorView.contentAttributes.of({ autocorrect: "off", autocapitalize: "off", spellcheck: "false", "aria-label": "Code" }),
    keymap.of([
      { key: "Mod-Enter", run: runKey },
      { key: "Tab", run: indentMore, shift: indentLess },
      ...closeBracketsKeymap,
      ...defaultKeymap,
      ...historyKeymap,
      ...completionKeymap,
    ]),
    languageSupport.of(languageFor(language)),
    theme,
    reporter,
  ];
}

const view = new EditorView({ parent: document.getElementById("editor")!, state: EditorState.create({ extensions: extensions("typescript") }) });

// --- Messages from the app --------------------------------------------------------------------------

function insert(text: string) {
  if (text === "\n") {
    insertNewlineAndIndent(view);
    return;
  }
  const bracket = text.length === 1 ? insertBracket(view.state, text) : null;
  view.dispatch(bracket ?? { ...view.state.replaceSelection(text), scrollIntoView: true, userEvent: "input.type" });
}

function receive(message: ToEditor) {
  switch (message.type) {
    case "init":
      // A fresh state, so undo can't go back past the code the snippet opened with.
      view.setState(EditorState.create({ doc: message.code, extensions: extensions(message.language) }));
      reportHeight(view);
      break;
    case "language":
      view.dispatch({ effects: languageSupport.reconfigure(languageFor(message.language)) });
      break;
    case "diagnostics": {
      const doc = view.state.doc;
      const diagnostics: Diagnostic[] = message.items
        .filter((item) => item.line >= 1 && item.line <= doc.lines)
        .map((item) => {
          const line = doc.line(item.line);
          // Underline the line's code, not its indentation.
          const start = line.from + (line.text.length - line.text.trimStart().length);
          return { from: start, to: Math.max(start, line.to), severity: "error", message: item.message };
        });
      view.dispatch(setDiagnostics(view.state, diagnostics));
      break;
    }
    case "insert":
      insert(message.text);
      view.focus();
      break;
    case "command": {
      const command = { indent: indentMore, dedent: indentLess, undo, redo }[message.command];
      command(view);
      view.focus();
      break;
    }
    case "focus":
      view.dispatch({ selection: { anchor: view.state.doc.length } });
      view.focus();
      break;
    case "blur":
      view.contentDOM.blur();
      break;
  }
}

host.__editorReceive = receive;
window.addEventListener("message", (event) => {
  if (event.source !== window.parent || typeof event.data !== "string") return;
  try {
    const message = JSON.parse(event.data);
    if (message && message.editor === true) receive(message);
  } catch {
    // Not one of ours.
  }
});

post({ type: "ready" });
