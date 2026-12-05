/**
 * A small syntax highlighter for code blocks in replies: splits code into
 * keywords, strings, comments, numbers, built-ins, function names, and types. It works on
 * partial code while a reply streams in (an unclosed string or comment simply
 * runs to the end).
 */

export type TokenKind = "plain" | "keyword" | "string" | "comment" | "number" | "builtin" | "function" | "type";
export type Token = { kind: TokenKind; text: string };

const JS_KEYWORDS = [
  "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger", "default", "delete",
  "do", "else", "export", "extends", "false", "finally", "for", "from", "function", "if", "import", "in",
  "instanceof", "let", "new", "null", "of", "return", "static", "super", "switch", "this", "throw", "true",
  "try", "typeof", "undefined", "var", "void", "while", "yield",
];
const TS_KEYWORDS = [
  ...JS_KEYWORDS, "abstract", "any", "as", "boolean", "declare", "enum", "implements", "interface", "keyof",
  "namespace", "never", "number", "private", "protected", "public", "readonly", "satisfies", "string",
  "type", "unknown",
];
const PYTHON_KEYWORDS = [
  "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
  "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is", "lambda",
  "nonlocal", "not", "or", "pass", "raise", "return", "self", "try", "while", "with", "yield",
];
/** Objects and globals the language provides, such as `console` and `Math`. */
export const JS_BUILTINS = [
  "Array", "BigInt", "Boolean", "Date", "Error", "Intl", "JSON", "Map", "Math", "Number", "Object", "Promise",
  "Proxy", "Reflect", "RegExp", "Set", "String", "Symbol", "WeakMap", "WeakSet", "console", "document",
  "exports", "fetch", "globalThis", "localStorage", "module", "navigator", "process", "require", "window",
];
const PYTHON_BUILTINS = [
  "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float", "input", "int", "isinstance", "len",
  "list", "map", "max", "min", "open", "print", "range", "reversed", "round", "set", "sorted", "str", "sum",
  "super", "tuple", "type", "zip",
];
const SHELL_KEYWORDS = ["case", "do", "done", "elif", "else", "esac", "export", "fi", "for", "function", "if", "in", "then", "while"];

type Language = { keywords: Set<string>; builtins: Set<string>; hashComments: boolean; slashComments: boolean };

const LANGUAGES: Record<string, Language> = {
  javascript: { keywords: new Set(JS_KEYWORDS), builtins: new Set(JS_BUILTINS), hashComments: false, slashComments: true },
  typescript: { keywords: new Set(TS_KEYWORDS), builtins: new Set(JS_BUILTINS), hashComments: false, slashComments: true },
  python: { keywords: new Set(PYTHON_KEYWORDS), builtins: new Set(PYTHON_BUILTINS), hashComments: true, slashComments: false },
  shell: { keywords: new Set(SHELL_KEYWORDS), builtins: new Set(), hashComments: true, slashComments: false },
};

const ALIASES: Record<string, string> = {
  js: "javascript", jsx: "javascript", javascript: "javascript", mjs: "javascript", node: "javascript",
  ts: "typescript", tsx: "typescript", typescript: "typescript",
  py: "python", python: "python", python3: "python",
  sh: "shell", bash: "shell", shell: "shell", zsh: "shell", console: "shell",
};

/** The fence's language, or a guess from the code when the fence names none or an unknown one. */
function languageFor(name: string, code: string): Language {
  const known = ALIASES[name.trim().toLowerCase()];
  if (known) return LANGUAGES[known];
  if (/^\s*(def |import \w+$|from \w+ import|print\()/m.test(code)) return LANGUAGES.python;
  return LANGUAGES.typescript;
}

/**
 * One regex with four numbered groups: 1 comment, 2 string, 3 number, 4 word.
 * Numbered, not named, because Hermes (the app's JS engine) does not fill in
 * `match.groups`.
 */
function pattern(language: Language): RegExp {
  const comments = [
    language.slashComments ? String.raw`\/\/[^\n]*|\/\*[\s\S]*?(?:\*\/|$)` : "",
    language.hashComments ? String.raw`#[^\n]*` : "",
  ].filter(Boolean);
  const strings = [
    String.raw`"""[\s\S]*?(?:"""|$)`,
    String.raw`'''[\s\S]*?(?:'''|$)`,
    String.raw`"(?:\\.|[^"\\\n])*(?:"|$)`,
    String.raw`'(?:\\.|[^'\\\n])*(?:'|$)`,
    String.raw`\x60(?:\\[\s\S]|[^\x60\\])*(?:\x60|$)`,
  ];
  return new RegExp(
    [
      `(${comments.join("|") || "(?!)"})`,
      `(${strings.join("|")})`,
      String.raw`(\b(?:0[xX][\da-fA-F_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?n?)\b)`,
      String.raw`([A-Za-z_$][\w$]*)`,
    ].join("|"),
    "gm",
  );
}

export function highlight(code: string, languageName: string): Token[] {
  const language = languageFor(languageName, code);
  const tokens: Token[] = [];
  const push = (kind: TokenKind, text: string) => {
    if (!text) return;
    const last = tokens[tokens.length - 1];
    if (last && last.kind === kind) last.text += text;
    else tokens.push({ kind, text });
  };
  const regex = pattern(language);
  let index = 0;
  for (const match of code.matchAll(regex)) {
    const start = match.index ?? 0;
    if (match[0].length === 0) continue;
    push("plain", code.slice(index, start));
    if (match[1] !== undefined) push("comment", match[0]);
    else if (match[2] !== undefined) push("string", match[0]);
    else if (match[3] !== undefined) push("number", match[0]);
    else {
      const word = match[0];
      const after = code.slice(start + word.length);
      const property = code[start - 1] === ".";
      if (language.keywords.has(word) && !property) push("keyword", word);
      else if (language.builtins.has(word) && !property) push("builtin", word);
      else if (/^\s*\(/.test(after)) push("function", word);
      else if (/^[A-Z][a-z]/.test(word)) push("type", word);
      else push("plain", word);
    }
    index = start + match[0].length;
  }
  push("plain", code.slice(index));
  return tokens;
}
