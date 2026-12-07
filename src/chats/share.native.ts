import { File, Paths } from "expo-file-system";
import { Share } from "react-native";
import type { Message } from "./store";
import { chatMarkdown, transcriptFileName } from "./transcript";

/**
 * Writes the chat to a Markdown file and opens the share sheet. iOS shares the file itself (so
 * AirDrop delivers a .md to the Mac's Downloads); Android's share sheet takes text only.
 */
export async function shareChat(title: string, messages: Message[]) {
  await shareFile(transcriptFileName(title), chatMarkdown(title, messages), title);
}

/** Writes text to a file named `name` and opens the share sheet with it. */
export async function shareFile(name: string, text: string, title = name) {
  const file = new File(Paths.cache, name);
  file.create({ overwrite: true });
  await file.write(text);
  await Share.share({ url: file.uri, message: text, title });
}
