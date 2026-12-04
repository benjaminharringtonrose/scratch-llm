/** Scratch's dark palette. Screens use these names instead of hex values. */

export const colors = {
  canvas: '#12110f',
  ink: '#f4efe6',
  muted: '#a3988a',
  body: '#c8bbaa',
  accent: '#e8a15a',
  accentInk: '#1a140e',
  accentDisabled: '#3a342c',
  hairline: '#34302a',
  outline: '#4a433a',
  surface: '#1c1a16',
  drawer: '#1a1814',
  drawerActive: '#2a2622',
  chip: '#2a241c',
  userBubble: '#3a3124',
  botBubble: '#221f1b',
  codeBlock: '#141210',
  codeInline: '#2e2922',
  syntaxKeyword: '#e39b6b',
  syntaxString: '#a8c98a',
  syntaxNumber: '#d8b86a',
  syntaxComment: '#7d756b',
  syntaxBuiltin: '#7cc4b4',
  syntaxFunction: '#8fb8d8',
  syntaxType: '#c9a2d9',
  placeholder: '#7d756b',
  overlay: 'rgba(0, 0, 0, 0.45)',
} as const;

export type ColorName = keyof typeof colors;
