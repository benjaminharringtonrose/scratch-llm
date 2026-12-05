/** Checking the code in a chat reply, for the automatic retry and the training log. */

import { splitCode } from "@/llm/codeBlocks";
import { checkCode, passed, runnableLanguage, type RunLanguage, type RunResult } from "@/playground/sandbox";

/** Tries in all, the first reply included, when the automatic retry is on. */
export const MAX_ATTEMPTS = 3;

export type CodeCheck = { code: string; language: RunLanguage; result: RunResult };

/** The reply's runnable code blocks (TypeScript and JavaScript), in order. */
export function runnableBlocks(reply: string): { code: string; language: RunLanguage }[] {
  return splitCode(reply).flatMap((segment) => {
    if (segment.kind !== "code") return [];
    const language = runnableLanguage(segment.language);
    return language && segment.code.trim() ? [{ code: segment.code, language }] : [];
  });
}

/**
 * Checks every runnable block in a reply and returns the first that fails, or the last one when
 * they all run. Null when the reply has no code to run.
 */
export async function checkReply(reply: string): Promise<CodeCheck | null> {
  let last: CodeCheck | null = null;
  for (const block of runnableBlocks(reply)) {
    last = { ...block, result: await checkCode(block.code, block.language) };
    if (!passed(last.result)) return last;
  }
  return last;
}

/** How a failed check reads in the retry status line: "The code threw an error. Writing...". */
export function failureWords(result: RunResult): string {
  switch (result.status) {
    case "typeError":
      return "has a type error";
    case "timeout":
      return "didn't finish";
    default:
      return "threw an error";
  }
}
