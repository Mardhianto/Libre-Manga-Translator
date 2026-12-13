import Overlay from "@/lib/components/Overlay.svelte";
import Sidebar from "@/lib/components/Sidebar.svelte";
import FloatingTrigger from "@/lib/components/FloatingTrigger.svelte";
import AlertHost from "@/lib/components/overlay/AlertHost.svelte";
import {
  dismissAllAlerts,
  pushNotice,
} from "@/lib/components/overlay/alerts";
import { AutoTranslateOrchestrator } from "./auto-translate";
import * as Registry from "./translation-registry";
import { mount, unmount } from "svelte";
import { ShadowRootContentScriptUi, storage } from "#imports";
import { getSiteRule, resolveActiveSiteRule } from "@/lib/adapters";
import {
  DefaultConfig,
  llmModelDef,
  localVisionAvailable,
  normalizeDetectionModel,
  normalizeLlmModel,
  resolveLangGroup,
} from "@/lib/configs";
import { logDebugEntry, updateDebugEntry } from "./debug";
import {
  createImageObservers,
  imageToBase64,
  repaintWithTranslations,
  inpaintImage,
  drawTranslations,
  exportCanvasToJpeg,
  quickHash,
  resolveImagePageIndex,
  fetchAsImageBitmap,
  inpaintBbox,
  type MangaTargetElement,
} from "./utils";
import { getElementSrc } from "@/lib/canvas";
import { maskUntranslated } from "@/lib/server/validator";
import {
  isCleanResult,
  seriesContextFromStored,
} from "@/lib/series-context";
import {
  localHistoryKey,
  syncContextKey,
  updateSeriesContext,
} from "@/lib/series-context-store";
import {
  buildFingerprint,
  readCurrentFingerprint,
  isCacheValid,
} from "@/lib/cache/page-cache";
import { VISION_BATCH_API, VISION_BATCH_LOCAL } from "@/lib/vision/crops";
import "@/assets/app.css";

const srcKey = (src: string) =>
  src.startsWith("data:") ? quickHash(src) : src;

/**
 * Copy the run-level diagnostic facts onto a `DebugEntry` (LMT-032).
 *
 * The validator already clips `rawResponse`; passing `undefined` for every
 * absent field keeps the stored entry honest instead of writing zeros that
 * look like measurements.
 */
function runDiagnosticFields(d?: TranslationDiagnostics) {
  return {
    rawResponse: d?.rawResponse,
    llmCalls: d?.llmCalls,
    finishReason: d?.finishReason,
    promptChars: d?.promptChars,
    promptTokens: d?.promptTokens,
    promptEvalCount: d?.promptEvalCount,
    numCtx: d?.numCtx,
    thinkingDisabled: d?.thinkingDisabled,
    budgetLevel: d?.budgetLevel,
    budgetWarning: d?.budgetWarning,
    padded: d?.padded,
    truncated: d?.truncated,
  };
}

// Wait until the image has a real layout (loaded + non-zero rendered box).
// Measuring a hidden/not-yet-loaded image freezes the wrapper at 0×0 and
// misplaces the whole overlay on revisit.
async function waitForLaidOutImage(
  img: MangaTargetElement,
  timeoutMs = 3000,
): Promise<boolean> {
  const ready = () => {
    const naturalW = "naturalWidth" in img ? img.naturalWidth : img.width;
    const naturalH = "naturalHeight" in img ? img.naturalHeight : img.height;
    const rect = img.getBoundingClientRect();
    const inViewport =
      rect.right > 4 &&
      rect.bottom > 4 &&
      rect.left < window.innerWidth - 4 &&
      rect.top < window.innerHeight - 4;
    return (
      document.body.contains(img) &&
      ("complete" in img ? img.complete : true) &&
      naturalW > 0 &&
      naturalH > 0 &&
      rect.width > 0 &&
      rect.height > 0 &&
      (img instanceof HTMLCanvasElement ? inViewport : true)
    );
  };
  if (ready()) return true;
  const start = performance.now();
  while (performance.now() - start < timeoutMs) {
    if (!document.body.contains(img)) return false;
    await new Promise<void>((r) => requestAnimationFrame(() => r()));
    if (ready()) return true;
  }
  return ready();
}

async function captureTaintedCanvas(
  canvasEl: HTMLCanvasElement,
): Promise<string | null> {
  try {
    const rect = canvasEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    if (
      rect.right <= 0 ||
      rect.bottom <= 0 ||
      rect.left >= window.innerWidth ||
      rect.top >= window.innerHeight
    ) {
      return null;
    }

    // Hide our own chrome before the screenshot: the capture is a viewport
    // grab, so any overlay, error dialog or toast that happens to sit over the
    // page ends up baked into the translated image (LMT-034).
    const floatingHosts = document.querySelectorAll<HTMLElement>(
      "lmt-floating-trigger, lmt-sidebar, lmt-alert, lmt-overlay",
    );
    const prevVisibility: string[] = [];
    floatingHosts.forEach((h, i) => {
      prevVisibility[i] = h.style.visibility;
      h.style.visibility = "hidden";
    });

    await new Promise<void>((r) =>
      requestAnimationFrame(() => requestAnimationFrame(() => r())),
    );

    let res: { dataUrl?: string; error?: string } | undefined;
    try {
      res = await browser.runtime.sendMessage({
        type: "CAPTURE_VISIBLE_TAB",
      });
    } finally {
      floatingHosts.forEach((h, i) => {
        h.style.visibility = prevVisibility[i] || "";
      });
    }

    if (!res?.dataUrl) return null;

    const bitmap = await fetchAsImageBitmap(res.dataUrl);
    try {
      const dpr = window.devicePixelRatio || 1;
      const sx = Math.max(0, Math.round(rect.left * dpr));
      const sy = Math.max(0, Math.round(rect.top * dpr));
      const sw = Math.min(bitmap.width - sx, Math.round(rect.width * dpr));
      const sh = Math.min(bitmap.height - sy, Math.round(rect.height * dpr));
      if (sw <= 0 || sh <= 0) return null;

      const outW = canvasEl.width || Math.round(rect.width);
      const outH = canvasEl.height || Math.round(rect.height);
      const outCanvas = document.createElement("canvas");
      outCanvas.width = outW;
      outCanvas.height = outH;
      const ctx = outCanvas.getContext("2d");
      if (!ctx) return null;

      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, outW, outH);
      ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, outW, outH);
      return outCanvas.toDataURL("image/jpeg", 0.95);
    } finally {
      bitmap.close?.();
    }
  } catch (err) {
    console.warn("LMT: captureTaintedCanvas failed:", err);
    return null;
  }
}

export default defineContentScript({
  matches: ["<all_urls>"],
  cssInjectionMode: "ui",

  async main(ctx) {
    const translatedSrcMap = new Map<string, string>();
    const inpaintedSrcCache = new Map<
      string,
      { url: string; boxesKey: string; isManual?: boolean }
    >(); // inpainted base images, keyed to the exact set of painted boxes
    const debugEntryIdBySrc = new Map<string, string>(); // src → last debug entry id
    const overlays = new Map<
      string,
      { ui: ShadowRootContentScriptUi<any>; wrapper: HTMLElement }
    >();
    let lastDetectMs: number | undefined = undefined;

    const WATCHED_SETTINGS = [
      "sync:source-lang",
      "sync:target-lang",
      "sync:ocr-engine",
      "sync:ocr-min-confidence",
      "sync:llm-model",
      "sync:llm-temperature",
      "sync:detection-model",
      "local:server-model",
      "sync:gemini-model",
      "sync:current-mode",
      "sync:llm-vision",
      "local:server-vision",
      "sync:inpaint-method",
      "sync:inpaint-model",
    ] as const;

    const unwatchFns = WATCHED_SETTINGS.map((key) =>
      storage.watch(key, () => {
        for (const [src, overlay] of overlays) {
          Registry.markIdle(src);
          overlay.wrapper.dispatchEvent(new CustomEvent("lmt:settings-changed"));
        }
      }),
    );
    ctx.onInvalidated(() => {
      for (const unwatch of unwatchFns) {
        unwatch();
      }
    });

    // Mount independent sidebar shadow UI
    createShadowRootUi(ctx, {
      name: "lmt-sidebar",
      position: "inline",
      anchor: "body",
      append: "last",
      onMount: (uiContainer) =>
        mount(Sidebar, {
          target: uiContainer,
        }),
      onRemove: (app) => {
        if (app) unmount(app);
      },
    }).then((ui) => {
      ui.mount();
    });

    // Document-level error channel (LMT-034). Deliberately its own shadow root
    // on <body>, so no per-page overlay stacking context can cover it and one
    // missed click can never strand the reader.
    createShadowRootUi(ctx, {
      name: "lmt-alert",
      position: "inline",
      anchor: "body",
      append: "last",
      onMount: (uiContainer) =>
        mount(AlertHost, {
          target: uiContainer,
        }),
      onRemove: (app) => {
        if (app) unmount(app);
      },
    }).then((ui) => {
      ui.mount();
    });
    ctx.onInvalidated(() => dismissAllAlerts());

    async function startTranslationPipeline(imgElement: MangaTargetElement) {
      if (!imgElement || !document.body.contains(imgElement)) return;
      const rawSrc = getElementSrc(imgElement);
      if (!rawSrc) return;
      const clicked = srcKey(rawSrc);
      const originalSrc = (clicked && translatedSrcMap.get(clicked)) ?? rawSrc;
      if (!originalSrc) return;

      // ── Strict early registry guard (LMT-only, no page-world exposure) ──
      const syncK = Registry.srcKeyOf(originalSrc);
      if (Registry.isPending(syncK)) return;
      if (Registry.getStatus(syncK) === "done" && overlays.has(originalSrc)) {
        const existingDone = overlays.get(originalSrc)!;
        if (document.body.contains(existingDone.wrapper)) {
          existingDone.wrapper.dispatchEvent(
            new CustomEvent("lmt:back-to-refine"),
          );
          return;
        }
        // Overlay was done but wrapper detached — clear stale done so cache-restore can run
        Registry.markIdle(originalSrc);
      }

      // If overlay already exists (idle/refining state), bring it back to refine mode
      if (overlays.has(originalSrc)) {
        const existing = overlays.get(originalSrc)!;

        if (!document.body.contains(existing.wrapper)) {
          existing.ui.remove();
          overlays.delete(originalSrc);
        } else {
          // It is still alive on the page, just bring it back to refine mode
          existing.wrapper.dispatchEvent(
            new CustomEvent("lmt:back-to-refine"),
          );
          return;
        }
      }

      // Don't claim the pipeline while the image has no layout yet (hidden
      // page, not-yet-loaded). Geometry captured now would freeze the wrapper
      // at 0×0. Nothing is claimed yet, so a plain return is safe — the queue
      // releases the slot and rescan retries when the page is visible.
      if (!(await waitForLaidOutImage(imgElement))) return;

      // Claim the pipeline SYNCHRONOUSLY (before the first await below)
      // so queue slot accounting sees pending on the same tick the queue
      // dispatched this call. The full cacheKey attaches right after.
      Registry.markPending(originalSrc);

      // Compute full cacheKey early for strict block on pending cacheKey
      let pendingCacheKey: string | undefined;
      try {
        pendingCacheKey = await Registry.resolveCacheKey(imgElement, originalSrc);
        if (Registry.getStatusByCacheKey(pendingCacheKey) === "pending") {
          Registry.markIdle(originalSrc);
          return;
        }
      } catch {
        console.warn("LMT: cache-key resolve failed; continuing without dedupe guard");
      }

      // Attach the cacheKey to the pending claim (idempotent re-mark).
      // Mark pending BEFORE any heavy work / overlay creation so second call strict-blocks
      Registry.markPending(originalSrc, pendingCacheKey);

      // Yield the main thread immediately so the user's click handler returns
      // and the browser can process the next UI event (e.g. opening the popup
      // via the action icon) before we start blocking the page on heavy work.
      // Without this, a popup mount triggered right after click is queued
      // behind our synchronous canvas.encode + DOM mutations and never paints
      // until the pipeline advances to its first await point.
      await new Promise<void>((r) => setTimeout(r, 0));

      // Use base64 when offscreen fetch would fail:
      //   - blob: URLs are page-scoped - offscreen cannot fetch them
      //   - cross-origin images may lack CORS headers - offscreen fetch is blocked
      // imageToBase64 runs in the content script (page context) so both cases succeed.
      // Same-origin https images use the raw URL to avoid JPEG re-encode and the
      // MaxPool ceil() shape error it causes in PaddleOCR.
      // Falls back to background proxy fetch with Referer header rewriting when canvas is tainted.
      let src = originalSrc;
      if (!originalSrc.startsWith("data:")) {
        const dataUrl = imageToBase64(imgElement);
        if (dataUrl) {
          src = dataUrl;
        } else if (imgElement instanceof HTMLCanvasElement) {
          const captured = await captureTaintedCanvas(imgElement);
          if (captured) {
            src = captured;
          } else {
            Registry.markIdle(originalSrc);
            return;
          }
        } else {
          try {
            const res = await browser.runtime.sendMessage({
              type: "PROXY_IMAGE",
              data: { url: originalSrc, referer: window.location.href },
            });
            if (res?.dataUrl) {
              src = res.dataUrl;
            }
          } catch (err) {
            console.warn("LMT: Background image proxy failed:", err);
          }
        }
      }

        const translationKey = async () => {
          const { seriesName, chapterId, pageIndex } = await getSiteRule();
          const resolvedPage = resolveImagePageIndex(
            imgElement,
            originalSrc,
            pageIndex,
          );
          const targetLang =
            (await storage.getItem<string>("sync:target-lang")) ??
            DefaultConfig.targetLang;
          const imgHash = quickHash(originalSrc);
          return `page-cache-${targetLang}-${seriesName}-${chapterId}-p${resolvedPage}-${imgHash}`;
        };

        const rect = imgElement.getBoundingClientRect();
        const naturalW = "naturalWidth" in imgElement ? imgElement.naturalWidth : imgElement.width;
        const naturalH = "naturalHeight" in imgElement ? imgElement.naturalHeight : imgElement.height;
        const scaleX = rect.width / (naturalW || 1);
        const scaleY = rect.height / (naturalH || 1);

        const wrapper = document.createElement("div");
        wrapper.style.cssText = `position:relative;display:inline-block;width:${rect.width}px;height:${rect.height}px;`;
        imgElement.insertAdjacentElement("beforebegin", wrapper);
        wrapper.appendChild(imgElement);

        const { styleObserver, domObserver, sizeObserver } =
          createImageObservers(originalSrc, wrapper);

        // Yield once more before mounting the Overlay Svelte component. The
        // overlay runs several synchronous $effects on mount (cache lookup,
        // reading-direction read, etc.) and the page main thread is otherwise
        // starved from running the popup's mount handler.
        await new Promise<void>((r) => setTimeout(r, 0));

        createShadowRootUi(ctx, {
          name: "lmt-overlay",
          position: "inline",
          anchor: wrapper,
          append: "last",

          onMount: (uiContainer) =>
            mount(Overlay, {
              target: uiContainer,
              props: {
                wrapper,
                targetImageRect: rect,
                scaleX,
                scaleY,
                originalSrc,
                rawImageUrl: src,

                getTranslationCache: async () => {
                  const currentFp = await readCurrentFingerprint();
                  const cache = await storage.getItem<PageCache>(
                    `local:${await translationKey()}`,
                  );
                  if (!isCacheValid(cache, currentFp)) return;
                  let translatedSrc: string;
                  if (cache.cleanedSrc) {
                    translatedSrc = await drawTranslations(
                      cache.cleanedSrc,
                      cache.bboxes,
                      cache.translations,
                    );
                    inpaintedSrcCache.set(src, {
                      url: cache.cleanedSrc,
                      boxesKey: JSON.stringify(
                        cache.bboxes
                          .filter((_, i) => cache.translations[i])
                          .map((b) => [
                            Math.round(b.x1),
                            Math.round(b.y1),
                            Math.round(b.x2),
                            Math.round(b.y2),
                          ]),
                      ),
                      isManual: true,
                    });
                  } else {
                    translatedSrc = await repaintWithTranslations(
                      src,
                      cache.bboxes,
                      cache.translations,
                    );
                  }
                  translatedSrcMap.set(srcKey(translatedSrc), originalSrc);
                  return {
                    bboxes: cache.bboxes,
                    translatedSrc,
                    translations: cache.translations,
                    sourceTexts: cache.sourceTexts,
                    cleanedSrc: cache.cleanedSrc,
                  };
                },

                requestBubbleDetection: async () => {
                  const tStart = performance.now();
                  const detModel = normalizeDetectionModel(
                    (await storage.getItem<string>("sync:detection-model")) ?? DefaultConfig.detectionModels[0].id,
                  );
                  const res = await browser.runtime.sendMessage({
                    type: "DETECT_BBOX",
                    data: src,
                    config: {
                      detectionModel: detModel,
                      detectionMinConfidence: await storage.getItem<number>(
                        "sync:detection-min-confidence",
                      ),
                    },
                  });
                  lastDetectMs = performance.now() - tStart;
                  return res;
                },

                requestTextTranslation: async (
                  bboxes: Bbox[],
                  isManuallySorted: boolean,
                  opts?: {
                    gateForce?: boolean;
                    transient?: boolean;
                    rawText?: string;
                  },
                ) => {
                  const t0 = performance.now();
                  const { seriesName, chapterId, pageIndex } =
                    await getSiteRule();
                  const resolvedPage = resolveImagePageIndex(
                    imgElement,
                    originalSrc,
                    pageIndex,
                  );

                  // ── Batch all config storage reads into one round-trip ──
                  // Sequential `storage.getItem` calls each pay the SW hop cost
                  // and serialize behind popup reads. Reading them in bulk
                  // removes 13 sequential async hops from the hot path.
                  const cfgItems = await storage.getItems([
                    syncContextKey(seriesName),
                    localHistoryKey(seriesName),
                    "sync:current-mode",
                    "sync:source-lang",
                    "sync:target-lang",
                    "local:active-device",
                    "sync:ocr-min-confidence",
                    "sync:ocr-engine",
                    "sync:detection-min-confidence",
                    "sync:llm-temperature",
                    "local:server-schema",
                    "sync:gemini-model",
                    "sync:detection-model",
                    "sync:llm-model",
                    "local:server-model",
                    "sync:llm-vision",
                    "local:server-vision",
                    // Fingerprint fields. `readCurrentFingerprint()` reads these
                    // too; omitting them here saved every Quality page as
                    // Fast/LaMa and made the next reopen a cache miss.
                    "sync:inpaint-method",
                    "sync:inpaint-model",
                  ]);
                  const cfg = Object.fromEntries(
                    cfgItems.map((i) => [i.key, i.value]),
                  );

                  const seriesContext = seriesContextFromStored(
                    cfg[syncContextKey(seriesName)],
                    cfg[localHistoryKey(seriesName)],
                    seriesName,
                  );

                  // Continuity is computed here, outside the update path, so a
                  // dirty page (which must not append history) still advances
                  // the stored position instead of forcing a reset next time.
                  const isContinuous =
                    seriesContext.lastChapterId === chapterId &&
                    seriesContext.lastPageIndex !== null &&
                    resolvedPage === seriesContext.lastPageIndex + 1;

                  // Re-running the page we just translated is not a
                  // discontinuity (LMT-031): `isContinuous` is false for it,
                  // and passing that through as `resetHistory` wiped every
                  // other page's history on a Refine -> Translate.
                  const isSamePage =
                    seriesContext.lastChapterId === chapterId &&
                    seriesContext.lastPageIndex !== null &&
                    resolvedPage === seriesContext.lastPageIndex;

                  const curMode =
                    (cfg["sync:current-mode"] as string | undefined) ??
                    DefaultConfig.currentMode;
                  const srcLang =
                    (cfg["sync:source-lang"] as string | undefined) ??
                    DefaultConfig.sourceLang;
                  const tgtLang =
                    (cfg["sync:target-lang"] as string | undefined) ??
                    DefaultConfig.targetLang;
                  const debugCtx = {
                    version: (browser.runtime.getManifest() as any).version_name || browser.runtime.getManifest().version,
                    device: (cfg["local:active-device"] as string | undefined) ?? undefined,
                    langGroup: resolveLangGroup(srcLang).group,
                    ocrMinConfidence: (cfg["sync:ocr-min-confidence"] as number | undefined) ?? DefaultConfig.ocrMinConfidence,
                    detectionMinConfidence: (cfg["sync:detection-min-confidence"] as number | undefined) ?? DefaultConfig.detectionMinConfidence,
                    temperature: (cfg["sync:llm-temperature"] as number | undefined) ?? DefaultConfig.llmTemperature,
                    serverSchema: (cfg["local:server-schema"] as string | undefined) ?? DefaultConfig.serverSchema,
                    geminiModel: (cfg["sync:gemini-model"] as string | undefined) ?? DefaultConfig.geminiModels[4].id,
                    ocrModel: DefaultConfig.ocrModelPath(
                      resolveLangGroup(srcLang).group,
                    ),
                    detectionModel: normalizeDetectionModel(
                      (cfg["sync:detection-model"] as string | undefined) ?? DefaultConfig.detectionModels[0].id,
                    ),
                    llmModel: normalizeLlmModel(
                      cfg["sync:llm-model"] as string | undefined,
                    ),
                    serverModel: (cfg["local:server-model"] as string | undefined) ?? undefined,
                    // Which path this page actually used: a Local vision flag
                    // only counts with a vision-capable model (wllama VLM rows
                    // on Firefox), and Gemini is always image-based.
                    vision:
                      curMode === "gemini"
                        ? true
                        : curMode === "api"
                          ? Boolean(
                              cfg["local:server-vision"] ??
                                DefaultConfig.serverVision,
                            )
                          : Boolean(
                              cfg["sync:llm-vision"] ??
                                DefaultConfig.llmVision,
                            ) &&
                            localVisionAvailable(
                              cfg["sync:llm-model"] as string | undefined,
                            ),
                  };

                  // ── Batch the remaining runtime keys for the message payload ──
                  const runtimeItems = await storage.getItems([
                    "local:gemini-key",
                    "sync:gemini-model",
                    "sync:ocr-min-confidence",
                    "sync:ocr-engine",
                    "sync:llm-model",
                    "sync:llm-temperature",
                    "local:server-host",
                    "local:server-schema",
                    "local:server-model",
                    "local:use-server-api-key",
                    "local:server-api-key",
                    "local:server-num-ctx",
                    "local:server-disable-thinking",
                    "sync:script-gate",
                    "sync:llm-vision",
                    "local:server-vision",
                  ]);
                  const runtime = Object.fromEntries(
                    runtimeItems.map((i) => [i.key, i.value]),
                  );

                  const resp = await browser.runtime.sendMessage({
                    type: "TRANSLATE_IMAGE",
                    data: {
                      src: src,
                      bboxes,
                      seriesContext,
                      rawText: opts?.rawText,
                    },
                    config: {
                      currentMode: curMode,
                      targetLang: tgtLang,
                      sourceLang: srcLang,
                      geminiKey: runtime["local:gemini-key"] as string | undefined,
                      geminiModel: runtime["sync:gemini-model"] as string | undefined,
                      ocrMinConfidence: runtime["sync:ocr-min-confidence"] as number | undefined,
                      ocrEngine:
                        (runtime["sync:ocr-engine"] as string | undefined) ??
                        DefaultConfig.ocrEngine,
                      llmModel: normalizeLlmModel(
                        runtime["sync:llm-model"] as string | undefined,
                      ),
                      llmTemperature: runtime["sync:llm-temperature"] as number | undefined,
                      llmVision: Boolean(
                        runtime["sync:llm-vision"] as boolean | undefined,
                      ) &&
                        localVisionAvailable(
                          normalizeLlmModel(
                            runtime["sync:llm-model"] as string | undefined,
                          ),
                        ),
                      serverVision: runtime["local:server-vision"] as boolean | undefined,
                      serverHost: runtime["local:server-host"] as string | undefined,
                      serverSchema: runtime["local:server-schema"] as string | undefined,
                      serverModel: runtime["local:server-model"] as string | undefined,
                      useServerApiKey: runtime["local:use-server-api-key"] as boolean | undefined,
                      serverApiKey: runtime["local:server-api-key"] as string | undefined,
                      serverNumCtx:
                        (runtime["local:server-num-ctx"] as number | undefined) ??
                        DefaultConfig.serverNumCtx,
                      serverDisableThinking:
                        (runtime["local:server-disable-thinking"] as boolean | undefined) ??
                        DefaultConfig.serverDisableThinking,
                      scriptGate:
                        (runtime["sync:script-gate"] as boolean | undefined) ??
                        DefaultConfig.scriptGate,
                      gateForce: opts?.gateForce ?? false,
                    },
                  });

                  const duration = performance.now() - t0;

                  if (resp?.error) {
                    if (!opts?.transient) {

                      // Fire-and-forget debug log so a slow storage write never
                      // blocks the next pipeline stage or the popup from opening.
                      logDebugEntry({
                        id: crypto.randomUUID(),
                        timestamp: Date.now(),
                        success: false,
                        mode: curMode,
                        version: debugCtx.version,
                        device: debugCtx.device,
                        vision: debugCtx.vision,
                        sourceLang: srcLang,
                        targetLang: tgtLang,
                        langGroup: debugCtx.langGroup,
                        langGroupFallback: resolveLangGroup(srcLang).fellBack,
                        bboxCount: bboxes.length,
                        timing: { total: duration },

                        ocrMinConfidence: debugCtx.ocrMinConfidence,
                        detectionMinConfidence: debugCtx.detectionMinConfidence,
                        temperature: debugCtx.temperature,
                        serverSchema: curMode === "api" ? debugCtx.serverSchema : undefined,
                        geminiModel:

                          curMode === "gemini" ? debugCtx.geminiModel : undefined,
                        models: {

                          detection: debugCtx.detectionModel,
                          ocr: debugCtx.ocrModel,

                          llm: curMode === "webgpu" ? debugCtx.llmModel : undefined,
                          server: curMode === "api" ? debugCtx.serverModel : undefined,
                        },
                        // A failed page is where the raw answer matters most
                        // (truncated JSON, wrong shape) — the backend stamps
                        // these onto the error and the offscreen relay forwards
                        // them (LMT-032).
                        ...runDiagnosticFields(resp.diagnostics),
                        error: resp.error,
                      })

                        .then((entryId) => debugEntryIdBySrc.set(src, entryId))
                        .catch((err) => console.warn("LMT: debug-log write failed:", err));
                    }
                    return resp;
                  }

                  const { translations, context, sourceTexts, gateSkip, gate, llmPerf, gpuUnavailableReason, diagnostics } =
                    resp;
                  // Boxes the recognizer failed or half-read. Hoisted above the
                  // debug entry because the entry reports them, and above the
                  // cache write because they outrank the validator's verdict.
                  const ocrFailures: number[] = resp.ocrFailures ?? [];
                  // Echoed boxes keep the original pixels: masking them to ""
                  // means the renderer neither inpaints nor paints them.
                  const visibleTranslations = maskUntranslated(
                    translations,
                    diagnostics?.untranslated,
                  );
                  const timing = {
                    total: duration,
                    detect: lastDetectMs,
                    ocr: resp?.timing?.ocr,
                    translate: resp?.timing?.translate,
                  };
                  const backend = resp?.backend;

                  if (!opts?.transient) {
                    // Fire-and-forget: success debug log, page cache, and series
                    // context updates. None of these need to block the popup.
                    const successEntryPromise = logDebugEntry({
                      id: crypto.randomUUID(),
                      timestamp: Date.now(),
                      success: true,
                      mode: curMode,
                      version: debugCtx.version,
                      device: debugCtx.device,
                      backend: curMode === "webgpu" ? backend : undefined,
                      vision: debugCtx.vision,
                      // Gemini's whole-page image is not batched; Local/API
                      // send the crops in fixed-size groups.
                      visionBatches:
                        debugCtx.vision && curMode !== "gemini"
                          ? Math.ceil(
                              bboxes.length /
                                (curMode === "webgpu"
                                  ? VISION_BATCH_LOCAL
                                  : VISION_BATCH_API),
                            )
                          : undefined,
                      gate: gate
                        ? {
                            mode: gate.mode,
                            checked: gate.checked,
                            skipped: gate.skipped,
                            group: gate.group,
                            unavailable: gate.unavailable,
                            label: gate.label,
                            groupSource: gate.groupSource,
                          }
                        : undefined,
                      sourceLang: srcLang,
                      targetLang: tgtLang,
                      // Prefer the gate's resolved pack: `debugCtx.langGroup` is
                      // the pre-OCR `resolveLangGroup` guess, so under
                      // Auto-Detect it says "latin" even when the gate picked
                      // chinese (LMT-030).
                      langGroup: gate?.group ?? debugCtx.langGroup,
                      // Was `langGroup` a silent assumption rather than a
                      // resolved pack? The gate's own source is authoritative;
                      // otherwise fall back to what the config resolver says.
                      langGroupFallback: gate?.groupSource
                        ? gate.groupSource === "fallback"
                        : resolveLangGroup(srcLang).fellBack,
                      bboxCount: bboxes.length,
                      sourceTexts,
                      translations,
                      untranslated: diagnostics?.untranslated,
                      // Boxes the recognizer failed or half-read. Distinct
                      // from `untranslated`: the model never saw the text.
                      ocrFailures,
                      ...runDiagnosticFields(diagnostics),
                    timing,
                    ...(curMode === "webgpu" && llmPerf
                      ? {
                          llmPerf,
                          engine: llmModelDef(debugCtx.llmModel).engine,
                        }
                      : {}),
                    ...(curMode === "webgpu" && gpuUnavailableReason
                      ? { gpuUnavailableReason }
                      : {}),
                    ocrMinConfidence: debugCtx.ocrMinConfidence,
                    detectionMinConfidence: debugCtx.detectionMinConfidence,
                    temperature: debugCtx.temperature,
                    serverSchema: curMode === "api" ? debugCtx.serverSchema : undefined,
                    geminiModel:
                      curMode === "gemini" ? debugCtx.geminiModel : undefined,
                    models: {
                      detection: debugCtx.detectionModel,
                      // The pack actually loaded: `debugCtx.ocrModel` is the
                      // pre-OCR guess, which under Auto-Detect always says latin
                      // (LMT-030).
                      ocr: gate?.group
                        ? DefaultConfig.ocrModelPath(gate.group)
                        : debugCtx.ocrModel,
                      llm: curMode === "webgpu" ? debugCtx.llmModel : undefined,
                      server: curMode === "api" ? debugCtx.serverModel : undefined,
                    },
                  })
                    .then((entryId) => {
                      debugEntryIdBySrc.set(src, entryId);
                    })
                    .catch((err) => console.warn("LMT: debug-log write failed:", err));

                  // only a fully translated page may write cache or
                  // context. A padded/echoed page keeps its debug entry (that
                  // is the whole point of the log) but must not poison the
                  // next prompt or resurrect echoed lines from cache.
                  // OCR failures outrank the validator: a box the recognizer
                  // could not read reaches the model as "", which the
                  // validator has no way to call dirty.
                  if (isCleanResult(diagnostics, ocrFailures)) {
                    const cacheKey = await translationKey();
                    storage
                      .setItem<PageCache>(`local:${cacheKey}`, {
                        bboxes,
                        // Persist the paintable set so a cache hit cannot
                        // resurrect an echoed source line.
                        translations: visibleTranslations,
                        sourceTexts,
                        fingerprint: buildFingerprint({ ...cfg, ...runtime }),
                      })
                      .catch((err) => console.warn("LMT: page-cache persist failed:", err));

                    updateSeriesContext(
                      seriesName,
                      chapterId,
                      resolvedPage,
                      // Never feed an echoed source line into the next prompt.
                      visibleTranslations,
                      context,
                      { resetHistory: !isContinuous && !isSamePage, diagnostics },
                    ).catch((err) => console.warn("LMT: series-context update failed:", err));
                  } else {
                    console.warn(
                      `LMT: ${diagnostics?.untranslated?.length ?? 0} untranslated box(es)` +
                        `${ocrFailures.length ? `, ${ocrFailures.length} OCR failure(s)` : ""}` +
                        ` on ${seriesName ? `"${seriesName}" ` : ""}page ${resolvedPage}; cache/context not saved.`,
                    );
                  }
                  }

                  return { translations: visibleTranslations, sourceTexts, context, gateSkip, gate, diagnostics, ocrFailures };
                },

                // Re-render translations on top of the (cached) inpainted base.
                // Used by the edit panel: Apply → repaint with edited text + persist cache.
                renderTranslations: async (
                  translations: Translations,
                  bboxes: Bbox[],
                  cleanedBaseUrl?: string,
                ) => {
                  // Only regions we actually paint get inpainted: a gate-skipped
                  // or empty region keeps its original text untouched (erasing
                  // without painting was a latent defect for failed OCR too).
                  const paintable = bboxes.filter((_, i) => translations[i]);
                  const boxesKey = JSON.stringify(
                    paintable.map((b) => [
                      Math.round(b.x1),
                      Math.round(b.y1),
                      Math.round(b.x2),
                      Math.round(b.y2),
                    ]),
                  );
                  let cached = inpaintedSrcCache.get(src);
                  let inpaintMethod:
                    | "fast"
                    | "quality"
                    | "fallback"
                    | undefined;
                  let inpaintMs: number | undefined;

                  if (cleanedBaseUrl) {
                    cached = { url: cleanedBaseUrl, boxesKey, isManual: true };
                    inpaintedSrcCache.set(src, cached);
                  } else if (cached?.isManual) {
                    cached.boxesKey = boxesKey;
                  } else if (!cached || cached.boxesKey !== boxesKey) {
                    const tInpaint = performance.now();
                    const res = await inpaintImage(src, paintable);
                    inpaintMs = performance.now() - tInpaint;
                    cached = { url: res.url, boxesKey };
                    inpaintedSrcCache.set(src, cached);
                    inpaintMethod = res.method;

                    if (res.regions) {
                      // Bind by the record's own index, not by array position:
                      // `index` is the contract the ladder guarantees against
                      // the bbox array it was handed (`paintable`).
                      res.regions.forEach((r) => {
                        const target = paintable[r.index];
                        if (r.method === "declined" && target) {
                          target.inpaintDeclined = true;
                        }
                      });
                    }

                    const inpaintStats = res.regions
                      ? {
                          fill: res.regions.filter(
                            (r) => r.method === "fill",
                          ).length,
                          denoise: res.regions.filter(
                            (r) => r.method === "denoise",
                          ).length,
                          lama: res.regions.filter(
                            (r) => r.method === "lama",
                          ).length,
                          aot: res.regions.filter(
                            (r) => r.method === "aot",
                          ).length,
                          telea: res.regions.filter(
                            (r) => r.method === "telea",
                          ).length,
                          rectTelea: res.regions.filter(
                            (r) => r.method === "rect-telea",
                          ).length,
                          declined: res.regions.filter(
                            (r) => r.method === "declined",
                          ).length,
                          skipped: res.regions.filter(
                            (r) => r.method === "skipped",
                          ).length,
                        }
                      : undefined;

                    // Attach inpainting details to the translate debug entry (same src).
                    const debugId = debugEntryIdBySrc.get(src);
                    if (debugId) {
                      // A size skip carries an explanatory note; it is not a
                      // model failure, so it must not mask (or fake) one.
                      const inpaintModelError = res.regions
                        ?.filter((r) => r.modelStage !== "skipped-size")
                        .map((r) => r.modelError)
                        .find((e): e is string => !!e);
                      // Only the Quality path stamps modelStage, so a Fast run logs none.
                      const modelStages = res.regions?.some((r) => r.modelStage)
                        ? {
                            painted: res.regions.filter(
                              (r) => r.modelStage === "painted",
                            ).length,
                            skippedSize: res.regions.filter(
                              (r) => r.modelStage === "skipped-size",
                            ).length,
                            failed: res.regions.filter(
                              (r) => r.modelStage === "failed",
                            ).length,
                            notAttempted: res.regions.filter(
                              (r) => r.modelStage === "not-attempted",
                            ).length,
                          }
                        : undefined;
                      await updateDebugEntry(debugId, {
                        inpaintMethod,
                        inpaintModel: res.model,
                        inpaintStats,
                        inpaintError: res.error,
                        inpaintModelError,
                        modelStages,
                        timing: { inpaint: inpaintMs },
                      });
                    }
                  }

                  const translatedSrc = await drawTranslations(
                    cached.url,
                    bboxes,
                    translations,
                  );
                  translatedSrcMap.set(srcKey(translatedSrc), originalSrc);

                  // Persist edited translations and bboxes so cache re-open shows them
                  const cache = await storage.getItem<PageCache>(
                    `local:${await translationKey()}`,
                  );
                  if (cache) {
                    await storage.setItem<PageCache>(
                      `local:${await translationKey()}`,
                      {
                        ...cache,
                        translations,
                        bboxes,
                        cleanedSrc: cached?.url,
                        fingerprint:
                          cache.fingerprint ?? (await readCurrentFingerprint()),
                      },
                    );
                  }

                  return translatedSrc;
                },

                getCleanedSrc: async (currentBboxes?: Bbox[]) => {
                  let cached = inpaintedSrcCache.get(src);
                  if (cached?.url) return cached.url;
                  const boxes = currentBboxes ?? [];
                  const res = await inpaintImage(src, boxes);
                  const boxesKey = JSON.stringify(
                    boxes.map((b) => [
                      Math.round(b.x1),
                      Math.round(b.y1),
                      Math.round(b.x2),
                      Math.round(b.y2),
                    ]),
                  );
                  cached = { url: res.url, boxesKey };
                  inpaintedSrcCache.set(src, cached);
                  return res.url;
                },

                applyInpaintPatches: async (
                  baseCleanedSrc: string,
                  addedPatches: Bbox[],
                  removedPatches: Bbox[],
                ) => {
                  const bitmap = await fetchAsImageBitmap(baseCleanedSrc);
                  const canvas = document.createElement("canvas");
                  canvas.width = bitmap.width;
                  canvas.height = bitmap.height;
                  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
                  ctx.drawImage(bitmap, 0, 0);
                  bitmap.close();

                  // 1. Restore raw pixels for removed areas
                  if (removedPatches.length > 0) {
                    const rawBitmap = await fetchAsImageBitmap(src);
                    for (const p of removedPatches) {
                      const x = Math.max(0, Math.round(p.x1));
                      const y = Math.max(0, Math.round(p.y1));
                      const w = Math.min(canvas.width - x, Math.round(p.x2 - p.x1));
                      const h = Math.min(canvas.height - y, Math.round(p.y2 - p.y1));
                      if (w > 0 && h > 0) {
                        ctx.drawImage(rawBitmap, x, y, w, h, x, y, w, h);
                      }
                    }
                    rawBitmap.close();
                  }

                  let currentDataUrl = canvas.toDataURL("image/png");

                  // 2. Inpaint added areas
                  if (addedPatches.length > 0) {
                    try {
                      const res = await inpaintImage(currentDataUrl, addedPatches);
                      currentDataUrl = res.url;
                    } catch (err) {
                      console.warn("LMT: Patch inpaint via offscreen failed, using local fallback", err);
                      const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
                      for (const p of addedPatches) inpaintBbox(imgData, p);
                      ctx.putImageData(imgData, 0, 0);
                      currentDataUrl = canvas.toDataURL("image/png");
                    }
                  }

                  // Update cache
                  inpaintedSrcCache.set(src, { url: currentDataUrl, boxesKey: "", isManual: true });
                  return currentDataUrl;
                },

                exportCanvasToJpeg,

                onBackToRefine: () => {
                  inpaintedSrcCache.delete(src);
                },

                onClose: () => overlays.get(originalSrc)?.ui?.remove(),
              },
            }),

          onRemove: (app) => {
            if (app) unmount(app);

            overlays.delete(originalSrc);
            inpaintedSrcCache.delete(src); // Clear inpainted cache when overlay closes
            for (const [key, value] of translatedSrcMap) {
              if (value === originalSrc) translatedSrcMap.delete(key);
            }
            // LMT-only registry: idle so pill/queue can retrigger after close/error
            // Use pendingCacheKey if known, else just bySrc
            try {
              Registry.markIdle(originalSrc, pendingCacheKey);
            } catch {
              Registry.markIdle(originalSrc);
            }

            document.dispatchEvent(new CustomEvent("lmt:mode-change"));

            styleObserver.disconnect();
            domObserver.disconnect();
            sizeObserver.disconnect();

            const currentImg = wrapper.querySelector("img");
            if (currentImg) wrapper.replaceWith(currentImg);
            else wrapper.remove();
          },
        }).then((ui) => {
          overlays.set(originalSrc, { ui, wrapper });
          ui.mount();

          styleObserver.observe(imgElement, {
            attributes: true,
            attributeFilter: ["style"],
          });
          domObserver.observe(wrapper.parentElement ?? document.body, {
            childList: true,
            subtree: true,
          });
        });
    }

    // ── Auto-Translate Engine (owns the unified queue) ────────────────────
    // Created before the pill so manual clicks enqueue through the same
    // limiter: slider cap when auto is ON, absolute 3 when OFF.
    const autoTranslator = new AutoTranslateOrchestrator();
    // The overlay owns the message for a single failed page (dialog for a
    // manual run, toast while auto-translating). The queue only owns the
    // retry budget and the decision to stop when a provider is clearly down
    // (LMT-034) — that decision is announced here, once.
    autoTranslator.init(startTranslationPipeline, {
      onQueuePaused: (failedPages) =>
        pushNotice(
          `Auto-translate paused after repeated failures (${failedPages} page${failedPages === 1 ? "" : "s"}). Toggle auto-translate off and on to retry.`,
          "error",
          0,
        ),
    });
    ctx.onInvalidated(() => autoTranslator.destroy());

    // ── Floating Hover Trigger ──────────────────────────────────────────
    // Indirect hover mapping (descendant / beneath-cursor) is gated on the
    // active rule's reader container so episode cards and nav chrome on list
    // pages never summon the pill.
    const pillRule = await resolveActiveSiteRule();
    createShadowRootUi(ctx, {
      name: "lmt-floating-trigger",
      position: "inline",
      anchor: "body",
      append: "last",
      onMount: (uiContainer) =>
        mount(FloatingTrigger, {
          target: uiContainer,
          props: {
            onTranslate: (img: MangaTargetElement) => {
              autoTranslator.enqueueManual(img);
            },
            getOverlayMode: (img: MangaTargetElement) => {
              const raw = getElementSrc(img);
              const originalSrc = translatedSrcMap.get(srcKey(raw)) ?? raw;
              const overlay = overlays.get(originalSrc);
              if (!overlay) return "idle";
              const mode = overlay.wrapper.getAttribute("data-lmt-mode");
              if (mode === "results") return "translated";
              if (mode === "loading") return "translating";
              return "idle";
            },
            getOverlayProgress: (img: MangaTargetElement) => {
              const raw = getElementSrc(img);
              const originalSrc = translatedSrcMap.get(srcKey(raw)) ?? raw;
              const overlay = overlays.get(originalSrc);
              return (
                overlay?.wrapper.getAttribute("data-lmt-progress") ??
                "Translating…"
              );
            },
            isSameSource: (img: MangaTargetElement, src: string) => {
              const raw = getElementSrc(img);
              const originalSrc = translatedSrcMap.get(srcKey(raw)) ?? raw;
              return originalSrc === src || raw === src;
            },
            readerContainerSelector: pillRule.containerSelector ?? null,
            pillPosition: pillRule.pillPosition,
          },
        }),
      onRemove: (app) => {
        if (app) unmount(app);
      },
    }).then((ui) => {
      ui.mount();
    });

    // Not async: an async runtime.onMessage listener returns a Promise for
    // every message and claims the response channel, preventing the
    // background from answering unrelated requests (MDN runtime.onMessage).
    browser.runtime.onMessage.addListener((msg, _, sendResponse) => {
      // Test Regex from popup settings to show live result
      if (msg.type === "TEST_REGEX_RULE") {
        getSiteRule([msg.data.rule])
          .then((result) =>
            sendResponse({
              context: result,
              raw: { title: document.title, path: window.location.pathname },
            }),
          )
          .catch((err) =>
            sendResponse({ error: (err as Error)?.message ?? String(err) }),
          );

        return true;
      }
    });
  },
});
