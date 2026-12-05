import { Asset } from "expo-asset";
import { useEffect, useRef, useState } from "react";
import { StyleSheet, View } from "react-native";
import { WebView, type WebViewMessageEvent } from "react-native-webview";
import sandboxHtml from "../../assets/sandbox.html";
import { attachSandbox, failPending, receiveFromSandbox } from "@/playground/sandbox";

/**
 * react-native-webview defaults its extra-props parameter to `undefined`, and `WebViewProps &
 * undefined` is `never` under strict TypeScript, so name an empty one.
 */
type NoExtraProps = Record<never, never>;

/**
 * The hidden WebView that runs code for the playground and the chat's code checks. Mount it once,
 * near the root of the app. Its page loads the TypeScript compiler when it starts, so the first
 * check doesn't wait for it.
 */
export function SandboxHost() {
  const ref = useRef<WebView<NoExtraProps>>(null);
  const [uri, setUri] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    Asset.loadAsync(sandboxHtml)
      .then(([asset]) => {
        if (!cancelled) setUri(asset.localUri ?? asset.uri);
      })
      .catch((error) => console.error("The code sandbox could not load:", error));
    return () => {
      cancelled = true;
      attachSandbox(null);
    };
  }, []);

  const onMessage = (event: WebViewMessageEvent) => {
    let message: { ready?: boolean; id?: number; result?: never };
    try {
      message = JSON.parse(event.nativeEvent.data);
    } catch {
      return;
    }
    if (message.ready) {
      attachSandbox((request) => {
        ref.current?.injectJavaScript(`window.__sandboxReceive(${JSON.stringify(request)}); true;`);
      });
    } else {
      receiveFromSandbox(message);
    }
  };

  // The page's process can be killed by the OS under memory pressure; start it again.
  const restart = () => {
    attachSandbox(null);
    failPending("The playground restarted. Run the code again.");
    ref.current?.reload();
  };

  if (!uri) return null;
  const folder = uri.slice(0, uri.lastIndexOf("/") + 1);
  return (
    <View style={styles.hidden} pointerEvents="none" accessibilityElementsHidden importantForAccessibility="no-hide-descendants">
      <WebView<NoExtraProps>
        ref={ref}
        source={{ uri }}
        originWhitelist={["*"]}
        allowFileAccess
        allowFileAccessFromFileURLs
        allowingReadAccessToURL={folder}
        cacheEnabled={false}
        onMessage={onMessage}
        onContentProcessDidTerminate={restart}
        onRenderProcessGone={restart}
        webviewDebuggingEnabled={__DEV__}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  hidden: {
    position: "absolute",
    width: 1,
    height: 1,
    opacity: 0,
    left: -10,
    top: -10,
  },
});
