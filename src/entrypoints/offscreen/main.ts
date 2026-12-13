import "@/assets/app.css";
import { handleOffscreenMessage } from "@/lib/inference";

// Thin listener: all inference lives in lib/inference.ts. On Chrome this
// runs in the offscreen document; on Firefox it runs in the hidden
// background iframe (ensureFirefoxInferencePage).
//
// This listener must NOT be async. An async listener returns a Promise for
// every runtime message it sees, and a Promise claims the response channel
// (MDN runtime.onMessage; Chrome ≥148 honours it too). Because every runtime
// message is broadcast to this page, an async handler would answer
// background-addressed messages like IS_MODEL_CACHED with "Unknown offscreen
// message", starving the real background handler. Only OFFSCREEN_* jobs may
// claim a response here; everything else is left untouched.
browser.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (typeof msg?.type !== "string" || !msg.type.startsWith("OFFSCREEN_")) {
    return;
  }
  handleOffscreenMessage(msg)
    .then(sendResponse)
    .catch((err) =>
      sendResponse({ error: (err as Error)?.message ?? String(err) }),
    );
  return true;
});
