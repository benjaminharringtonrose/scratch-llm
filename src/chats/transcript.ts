import manifestJson from "@/llm/manifest.json";
import type { Message } from "./store";

type Trained = { checkpoint?: string; step?: number };
const trained = (manifestJson as { trained?: Trained }).trained;

/** "sft-ts3b" from "trainer/checkpoints/sft-ts3b/final-fp16.pt". */
export const MODEL_NAME = trained?.checkpoint?.split("/").at(-2) ?? "unknown";

/**
 * A chat as Markdown, to share for debugging the model: which model wrote it, then every turn in
 * order. Each message sits under its own heading, so code blocks inside a reply don't get mixed up
 * with the turn boundaries. App-written placeholders are marked, since the model never saw them.
 */
export function chatMarkdown(title: string, messages: Message[], now = new Date()): string {
  const lines = [
    `# ${title}`,
    "",
    `- Model: ${MODEL_NAME}${trained?.step ? ` (step ${trained.step})` : ""}`,
    `- Exported: ${now.toISOString()}`,
    `- Turns: ${messages.filter((message) => message.role === "user").length}`,
  ];
  messages.forEach((message) => {
    const who = message.role === "user" ? "User" : "Scratch";
    lines.push("", `## ${who}${message.synthetic ? " (app placeholder)" : ""}`, "", message.text.trim());
  });
  return `${lines.join("\n")}\n`;
}

/** A short, filesystem-safe name: "scratch-why-is-the-sky-blue-2026-12-06.md". */
export function transcriptFileName(title: string, now = new Date()): string {
  const slug = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 40)
    .replace(/-+$/, "");
  return `scratch-${slug || "chat"}-${now.toISOString().slice(0, 10)}.md`;
}
