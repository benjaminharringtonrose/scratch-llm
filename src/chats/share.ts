import type { Message } from "./store";
import { chatMarkdown, transcriptFileName } from "./transcript";

/** Web: downloads the chat as a Markdown file. */
export async function shareChat(title: string, messages: Message[]) {
  const blob = new Blob([chatMarkdown(title, messages)], { type: "text/markdown" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = transcriptFileName(title);
  link.click();
  URL.revokeObjectURL(url);
}
