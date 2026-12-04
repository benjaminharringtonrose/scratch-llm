/** Fenced code blocks in a reply, so the chat can show them as code. */

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "code"; language: string; code: string };

const FENCE = "```";

/**
 * Splits a reply into prose and fenced code blocks. A block still being
 * generated (no closing fence yet) is shown as code up to the end.
 */
export function splitCode(text: string): Segment[] {
  const segments: Segment[] = [];
  let rest = text;
  while (rest.length > 0) {
    const open = rest.indexOf(FENCE);
    if (open === -1) {
      segments.push({ kind: "text", text: rest });
      break;
    }
    if (open > 0) segments.push({ kind: "text", text: rest.slice(0, open) });
    const afterOpen = rest.slice(open + FENCE.length);
    const lineEnd = afterOpen.indexOf("\n");
    const language = (lineEnd === -1 ? afterOpen : afterOpen.slice(0, lineEnd)).trim();
    const body = lineEnd === -1 ? "" : afterOpen.slice(lineEnd + 1);
    const close = body.indexOf(FENCE);
    const code = close === -1 ? body : body.slice(0, close);
    segments.push({ kind: "code", language, code: code.replace(/\n+$/, "") });
    rest = close === -1 ? "" : body.slice(close + FENCE.length).replace(/^[^\S\n]*\n/, "");
  }
  return segments
    .map((segment) =>
      segment.kind === "text" ? { ...segment, text: segment.text.replace(/^\n+|\n+$/g, "") } : segment,
    )
    .filter((segment) => segment.kind === "code" || segment.text.length > 0);
}

export function hasCode(text: string): boolean {
  return text.includes(FENCE);
}
