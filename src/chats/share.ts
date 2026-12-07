import type { Message } from "./store";
import { chatMarkdown, transcriptFileName } from "./transcript";

/** Web: downloads the chat as a Markdown file. */
export async function shareChat(title: string, messages: Message[]) {
  await shareFile(transcriptFileName(title), chatMarkdown(title, messages));
}

/** Web: downloads text as a file named `name`. */
export async function shareFile(name: string, text: string) {
  const blob = new Blob([text], { type: name.endsWith(".md") ? "text/markdown" : "text/plain" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}
