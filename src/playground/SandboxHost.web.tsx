import { Asset } from "expo-asset";
import { createElement, useEffect, useState } from "react";
import sandboxHtml from "../../assets/sandbox.html";
import { attachSandbox, receiveFromSandbox } from "@/playground/sandbox";

/**
 * Web version of the hidden code sandbox: the same page in an invisible iframe, spoken to with
 * postMessage. Programs run in Web Workers the page starts, never in the app's own window.
 */
export function SandboxHost() {
  const [uri, setUri] = useState<string | null>(null);
  const [frame, setFrame] = useState<HTMLIFrameElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    Asset.loadAsync(sandboxHtml)
      .then(([asset]) => {
        if (!cancelled) setUri(asset.localUri ?? asset.uri);
      })
      .catch((error) => console.error("The code sandbox could not load:", error));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!frame) return;
    const onMessage = (event: MessageEvent) => {
      if (event.source !== frame.contentWindow || typeof event.data !== "string") return;
      let message: { ready?: boolean; id?: number; result?: never };
      try {
        message = JSON.parse(event.data);
      } catch {
        return;
      }
      if (message.ready) {
        attachSandbox((request) => {
          frame.contentWindow?.postMessage(JSON.stringify({ sandbox: true, ...request }), "*");
        });
      } else {
        receiveFromSandbox(message);
      }
    };
    window.addEventListener("message", onMessage);
    return () => {
      window.removeEventListener("message", onMessage);
      attachSandbox(null);
    };
  }, [frame]);

  if (!uri) return null;
  return createElement("iframe", {
    ref: setFrame,
    src: uri,
    title: "Code sandbox",
    "aria-hidden": true,
    tabIndex: -1,
    style: { position: "absolute", width: 0, height: 0, border: 0, visibility: "hidden" },
  });
}
