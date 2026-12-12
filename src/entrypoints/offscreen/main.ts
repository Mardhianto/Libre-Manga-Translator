import { UNKNOWN_DETECTION_MODEL_MESSAGE, detectTextBubble, releaseDetection } from "@/lib/detections/main";
import { makeSiteRuleWithGemini, translateWithGemini, translateTextWithGemini } from "@/lib/gemini/main";
import "@/assets/app.css";
import { releaseOcrEngines, textRecognise } from "@/lib/ocr/main";
import {
  makeSiteRuleWithServer,
  translateWithServer,
  translateWithServerVision,
} from "@/lib/server/main";
import { diagnosticsFromError } from "@/lib/server/validator";
import { isTransientError } from "@/lib/request-retry";
import { deleteModelAllInfoInCache, hasModelInCache } from "@mlc-ai/web-llm";
import {
  makeSiteRuleLocal,
  translateLocal,
  translateLocalVision,
} from "@/lib/webllm";
import { releaseLocalLlmIdle, applyMode } from "@/lib/webllm";
import { cropBoxesToDataUrls } from "@/lib/vision/crops";
import { ensureGpuState, gpuEnabledFor, refreshGpuState } from "@/lib/gpu-runtime";
import { inpaintImageAuto, inpaintImageQuality } from "@/lib/inpaint/ladder";
import { inpaintModelSpec } from "@/lib/inpaint/models";
import { normalizeInpaintModel } from "@/lib/inpaint/types";
import { getCachedSegmentation } from "@/lib/detections/segmentation";
import { checkWebGPUHighPerf, ensureWasmPaths } from "@/lib/hardware";
import { releaseGate } from "@/lib/gate/osd";
import { releaseLama } from "@/lib/inpaint/lama";
import { releaseAot } from "@/lib/inpaint/aot";
import { downloadArtifactHF, isArtifactCached, yieldToMain } from "@/lib/utils";
import { DefaultConfig, LOCAL_VISION_ENABLED, SUPPORTED_LANG_GROUPS, modelSupportsVision, normalizeDetectionModel, resolveLangGroup } from "@/lib/configs";
import { env } from "@/lib/env";

async function detectBackend(): Promise<"webgpu" | "wasm"> {
  try {
    if ("gpu" in navigator) {
      const adapter = await (navigator.gpu as any).requestAdapter({ powerPreference: "high-performance" });
      if (adapter) return "webgpu";
    }
  } catch {
    // fall through to wasm
  }
  return "wasm";
}

/**
 * WebLLM reply for a mode that needs the local engine while the Translation
 * GPU toggle is off. Fail loud with the switch to flip instead of silently
 * loading 3-6 GB of weights the user explicitly disabled (LMT-028).
 */
const LLM_GPU_DISABLED_MESSAGE =
  "GPU acceleration for Translation is off. Enable Settings → GPU acceleration → Translation, or switch to Gemini / API mode.";

function serverConfig(config: Record<string, any>) {
  return {
    serverHost: config.serverHost,
    serverSchema: config.serverSchema,
    serverModel: config.serverModel,
    useServerApiKey: config.useServerApiKey,
    serverApiKey: config.serverApiKey,
    temperature: config.llmTemperature,
    // Prompt budget knobs (LMT-024). Absent values fall back to
    // `DefaultConfig` inside `callServer`.
    numCtx: config.serverNumCtx,
    disableThinking: config.serverDisableThinking,
  };
}

/**
 * Failure replies keep the run facts the backend stamped on the error
 * (LMT-032). Without this, a truncated or unparseable answer reached the Debug
 * panel as a bare message, which is the one case where the raw response is the
 * whole diagnosis.
 *
 * Only the run fields are sent: a failed page has no expected/received count,
 * and inventing zeros would read like a validation measurement.
 *
 * `transient` tells the overlay whether offering "Retry" is honest (LMT-034):
 * a 429/5xx/network failure can succeed in a moment, a 400 from a bad API key
 * cannot, and a button that cannot work is worse than no button.
 */
function errorResponse(err: unknown) {
  const run = diagnosticsFromError(err);
  return {
    error: (err as Error).message,
    ...(run ? { diagnostics: run } : {}),
    ...(isTransientError(err) ? { transient: true } : {}),
  };
}

/**
 * Boxes whose recognition failed or lost half their lines. Gate-skipped boxes
 * are excluded on purpose: they were held back deliberately, not failed.
 *
 * The content script needs this because `""` in `sourceTexts` is otherwise
 * indistinguishable from a legitimately empty bubble, and that ambiguity is
 * exactly why a broken page could be cached as a finished one.
 */
function ocrFailureIndexes(
  results: { failed?: boolean; partial?: boolean; gateSkip?: unknown }[],
): number[] {
  return results
    .map((r, i) => (!r.gateSkip && (r.failed || r.partial) ? i : -1))
    .filter((i) => i >= 0);
}

/**
 * Per-job execution deadline, owned by the context that actually runs the
 * request (LMT-010).
 *
 * The background service worker cannot cancel a `fetch` living in this
 * document, so it only forwards the budget and keeps a later last-resort guard
 * for the case where this document died. Aborting here is what closes the
 * socket / ends the decode loop while the slot is still held.
 */
function jobDeadline(
  timeoutMs: unknown,
  stage: string,
): { signal?: AbortSignal; dispose: () => void } {
  if (typeof timeoutMs !== "number" || !(timeoutMs > 0)) {
    return { dispose: () => {} };
  }
  const controller = new AbortController();
  const timer = setTimeout(() => {
    controller.abort(
      new DOMException(
        `Timed out after ${Math.round(timeoutMs / 1000)}s: ${stage}`,
        "AbortError",
      ),
    );
  }, timeoutMs);
  return {
    signal: controller.signal,
    dispose: () => clearTimeout(timer),
  };
}

function stageName(type: unknown): string {
  return String(type ?? "JOB").replace(/^OFFSCREEN_/, "");
}

/**
 * `fetch` and WebLLM reject with their own generic abort text ("The user
 * aborted a request"), which drops the stage name. When the deadline is what
 * fired, rewrite the error so the user sees the same "Timed out after Ns:
 * STAGE" line the background guard produces.
 *
 * The raw answer and call count a backend already attached (LMT-032) must
 * survive the rewrite, or a timed-out page loses the very facts that explain
 * it.
 */
function timedOutError(
  err: unknown,
  signal: AbortSignal | undefined,
  timeoutMs: unknown,
  stage: string,
): unknown {
  const isAbort = (err as Error | undefined)?.name === "AbortError";
  if (!signal?.aborted || !isAbort) return err;
  if (typeof timeoutMs !== "number") return err;
  const timeout = new DOMException(
    `Timed out after ${Math.round(timeoutMs / 1000)}s: ${stage}`,
    "AbortError",
  );
  const run = (err as { lmtDiagnostics?: unknown }).lmtDiagnostics;
  if (run !== undefined) {
    Object.defineProperty(timeout, "lmtDiagnostics", {
      value: run,
      enumerable: false,
      configurable: true,
      writable: true,
    });
  }
  return timeout;
}

browser.runtime.onMessage.addListener((msg, _, sendResponse) => {
  if (msg.type === "OFFSCREEN_DETECT_BBOX") {
    const { detectionModel, detectionMinConfidence } = msg.config;

    (async () => {
      // The toggles are read here, not only on GPU_STATE_CHANGED: a page
      // translated before the user ever opens Settings must already honour
      // them (LMT-028).
      await ensureGpuState();
      await yieldToMain();
      return detectTextBubble(msg.data, detectionMinConfidence, detectionModel);
    })()
      .then(sendResponse)
      .catch((err) => sendResponse({ error: err.message }));

    return true;
  }

  if (msg.type === "OFFSCREEN_TRANSLATE_IMAGE") {
    const {
      currentMode,
      targetLang,
      sourceLang,
      geminiKey,
      geminiModel,
      ocrMinConfidence,
      ocrEngine,
      llmModel,
      llmTemperature,
      llmVision,
      serverHost,
      serverSchema,
      serverModel,
      useServerApiKey,
      serverApiKey,
      serverVision,
      scriptGate,
      gateForce,
    } = msg.config;
    const { src, bboxes, seriesContext, rawText } = msg.data;
    const gateOptions = {
      enabled: scriptGate ?? true,
      force: gateForce ?? false,
    };

    /**
     * Resolve vision at the point of use: Local vision is disabled for now,
     * a stale Local flag must not survive a model switch, and Gemini is
     * image-based on its own branch.
     */
    const visionEnabled =
      currentMode === "webgpu"
        ? LOCAL_VISION_ENABLED &&
          Boolean(llmVision) &&
          modelSupportsVision(llmModel)
        : currentMode === "api"
          ? Boolean(serverVision)
          : false;

    /**
     * The persisted GPU toggles are read once per job: a page translated right
     * after a settings change — or before Settings was ever opened — must
     * agree with what the panel shows (LMT-028).
     */
    const gpuStateReady = ensureGpuState();

    /** WebLLM is only allowed when the Translation GPU toggle is on. */
    const localLlmBlocked = async (): Promise<{ error: string } | null> => {
      await gpuStateReady;
      return gpuEnabledFor("llm") ? null : { error: LLM_GPU_DISABLED_MESSAGE };
    };

    /**
     * Runs one translate branch under the forwarded deadline and replies with
     * exactly one response. The signal reaches the backend that owns the
     * request, so the deadline actually closes the socket / interrupts
     * generation instead of only abandoning the promise (LMT-010).
     */
    const runTranslation = (
      stage: string,
      task: (signal?: AbortSignal) => Promise<unknown>,
    ) => {
      const deadline = jobDeadline(msg.timeoutMs, stage);
      task(deadline.signal)
        .then(sendResponse)
        .catch((err) =>
          sendResponse(
            errorResponse(
              timedOutError(err, deadline.signal, msg.timeoutMs, stage),
            ),
          ),
        )
        .finally(deadline.dispose);
    };

    if (typeof rawText === "string") {
      if (currentMode === "webgpu") {
        runTranslation(stageName(msg.type), async (signal) => {
          await yieldToMain();
          const blocked = await localLlmBlocked();
          if (blocked) return blocked;
          const tTrans = performance.now();
          const backend = await detectBackend();
          if (backend === "wasm") {
            return {
              error:
                "Local AI requires WebGPU — not available in this context. Check chrome://gpu or switch to Gemini / API mode.",
            };
          }
          const res = await translateLocal(
            [rawText],
            targetLang,
            sourceLang,
            seriesContext,
            llmModel,
            llmTemperature,
            undefined,
            signal,
          );
          return {
            ...res,
            sourceTexts: [rawText],
            gateSkip: [null],
            timing: { translate: performance.now() - tTrans },
            backend,
          };
        });
      } else if (currentMode === "api") {
        runTranslation(stageName(msg.type), async (signal) => {
          await yieldToMain();
          const tTrans = performance.now();
          const res = await translateWithServer(
            [rawText],
            targetLang,
            sourceLang,
            seriesContext,
            serverConfig(msg.config),
            undefined,
            signal,
          );
          return {
            ...res,
            sourceTexts: [rawText],
            gateSkip: [null],
            timing: { translate: performance.now() - tTrans },
          };
        });
      } else {
        runTranslation(stageName(msg.type), async (signal) => {
          await yieldToMain();
          const tTrans = performance.now();
          const res = await translateTextWithGemini(
            rawText,
            geminiKey,
            targetLang,
            sourceLang,
            seriesContext,
            geminiModel,
            llmTemperature,
            undefined,
            signal,
          );
          return {
            ...res,
            sourceTexts: [rawText],
            gateSkip: [null],
            gate: { mode: "off", checked: 0, skipped: 0, unavailable: false },
            timing: { translate: performance.now() - tTrans },
          };
        });
      }
      return true;
    }

    if (visionEnabled && bboxes.length > 0) {
      if (currentMode === "webgpu") {
        runTranslation(stageName(msg.type), async (signal) => {
          await yieldToMain();
          const blocked = await localLlmBlocked();
          if (blocked) return blocked;
          const backend = await detectBackend();
          if (backend === "wasm") {
            return {
              error:
                "Local AI requires WebGPU — not available in this context. Check chrome://gpu or switch to Gemini / API mode.",
            };
          }
          const tTrans = performance.now();
          const crops = await cropBoxesToDataUrls(src, bboxes, {
            maxEdge: 512,
            paddingPct: 0.06,
            quality: 0.85,
          });
          const res = await translateLocalVision(
            crops,
            targetLang,
            sourceLang,
            seriesContext,
            llmModel,
            llmTemperature,
            undefined, // no OCR gate label; the model reads the source itself
            signal,
          );
          return {
            ...res,
            sourceTexts:
              res.sourceTexts ?? new Array(bboxes.length).fill(""),
            gateSkip: new Array(bboxes.length).fill(null),
            gate: { mode: "off", checked: 0, skipped: 0, unavailable: false },
            timing: { translate: performance.now() - tTrans },
            backend,
          };
        });
      } else {
        runTranslation(stageName(msg.type), async (signal) => {
          await yieldToMain();
          const tTrans = performance.now();
          const crops = await cropBoxesToDataUrls(src, bboxes, {
            maxEdge: 768,
            paddingPct: 0.06,
            quality: 0.85,
          });
          const res = await translateWithServerVision(
            crops,
            targetLang,
            sourceLang,
            seriesContext,
            serverConfig(msg.config),
            undefined,
            signal,
          );
          return {
            ...res,
            sourceTexts:
              res.sourceTexts ?? new Array(bboxes.length).fill(""),
            gateSkip: new Array(bboxes.length).fill(null),
            gate: { mode: "off", checked: 0, skipped: 0, unavailable: false },
            timing: { translate: performance.now() - tTrans },
          };
        });
      }
      return true;
    }

    // Safety net for a stale setting: the UI no longer exposes Local vision,
    // and the flag above disables it, but the guard stays for a future
    // re-enable so a stored true fails visibly instead of silently running
    // the OCR path the user asked to skip.
    if (
      LOCAL_VISION_ENABLED &&
      currentMode === "webgpu" &&
      llmVision &&
      bboxes.length > 0 &&
      !modelSupportsVision(llmModel)
    ) {
      runTranslation(stageName(msg.type), async () => ({
        error:
          "Selected Local model cannot read images. Choose Other capable Model or turn off “Enable Vision Mode”.",
      }));
      return true;
    }

    if (currentMode === "webgpu") {
      runTranslation(stageName(msg.type), async (signal) => {
        await yieldToMain();
        const blocked = await localLlmBlocked();
        if (blocked) return blocked;
        const tOcr = performance.now();
        const ocrOut = await textRecognise(
          src,
          bboxes,
          sourceLang,
          ocrMinConfidence,
          undefined,
          undefined,
          gateOptions,
          ocrEngine,
        );
        const ocrResults = ocrOut.results;
        const ocr = performance.now() - tOcr;
        await yieldToMain();
        const tTrans = performance.now();
        const backend = await detectBackend();
        if (backend === "wasm") {
          return {
            error:
              "Local AI requires WebGPU — not available in this context. Check chrome://gpu or switch to Gemini / API mode.",
          };
        }
        const res = await translateLocal(
          ocrResults.map((r) => (r.gateSkip ? "" : r.text)),
          targetLang,
          sourceLang,
          seriesContext,
          llmModel,
          llmTemperature,
          // Auto-Detect: tell the LLM which script the OCR gate settled on
          // instead of letting it guess the input language (LMT-030).
          ocrOut.gate?.label || undefined,
          signal,
        );
        return {
          ...res,
          sourceTexts: ocrResults.map((r) => r.text),
          gateSkip: ocrResults.map((r) => r.gateSkip ?? null),
          ocrFailures: ocrFailureIndexes(ocrResults),
          gate: ocrOut.gate,
          timing: { ocr, translate: performance.now() - tTrans },
          backend,
        };
      });
    } else if (currentMode === "api") {
      runTranslation(stageName(msg.type), async (signal) => {
        await yieldToMain();
        const tOcr = performance.now();
        const ocrOut = await textRecognise(
          src,
          bboxes,
          sourceLang,
          ocrMinConfidence,
          undefined,
          undefined,
          gateOptions,
          ocrEngine,
        );
        const ocr = performance.now() - tOcr;
        await yieldToMain();
        const tTrans = performance.now();
        const ocrResults = ocrOut.results;
        const res = await translateWithServer(
          ocrResults.map((r) => (r.gateSkip ? "" : r.text)),
          targetLang,
          sourceLang,
          seriesContext,
          serverConfig(msg.config),
          // Auto-Detect: the prompt names the script the gate settled on
          // instead of omitting the source language entirely (LMT-030).
          ocrOut.gate?.label || undefined,
          signal,
        );
        return {
          ...res,
          sourceTexts: ocrResults.map((r) => r.text),
          gateSkip: ocrResults.map((r) => r.gateSkip ?? null),
          ocrFailures: ocrFailureIndexes(ocrResults),
          gate: ocrOut.gate,
          timing: { ocr, translate: performance.now() - tTrans },
        };
      });
    } else {
      runTranslation(stageName(msg.type), async (signal) => {
        await yieldToMain();
        const tTrans = performance.now();
        const res = await translateWithGemini(
          src,
          bboxes,
          geminiKey,
          targetLang,
          sourceLang,
          seriesContext,
          geminiModel,
          llmTemperature,
          undefined,
          signal,
        );
        // Match the webgpu/api response contract so content debug + cache
        // never see undefined sourceTexts/gate/timing on the Gemini path
        // (Gemini skips OCR: sourceTexts come from the validator, gate empty).
        return {
          ...res,
          sourceTexts: res.sourceTexts ?? new Array(bboxes.length).fill(""),
          gateSkip: new Array(bboxes.length).fill(null),
          gate: { mode: "off", checked: 0, skipped: 0, unavailable: false },
          timing: { translate: performance.now() - tTrans },
          backend: await detectBackend(),
        };
      });
    }

    return true;
  }

  if (msg.type === "OFFSCREEN_MAKE_SITE_RULE_AI") {
    const {
      currentMode,
      geminiKey,
      geminiModel,
      llmModel,
      llmTemperature,
      serverHost,
      serverSchema,
      serverModel,
      useServerApiKey,
      serverApiKey,
    } = msg.config;
    const { title, path } = msg.data;

    const deadline = jobDeadline(msg.timeoutMs, stageName(msg.type));
    const run = async (): Promise<unknown> => {
      if (currentMode === "webgpu") {
        await ensureGpuState();
        if (!gpuEnabledFor("llm")) return { error: LLM_GPU_DISABLED_MESSAGE };
        const backend = await detectBackend();
        if (backend === "wasm") {
          return {
            error:
              "Local AI requires WebGPU — not available in this context. Check chrome://gpu or switch to Gemini / API mode.",
          };
        }
        return makeSiteRuleLocal(
          title,
          path,
          llmModel,
          llmTemperature,
          deadline.signal,
        );
      }
      if (currentMode === "api") {
        return makeSiteRuleWithServer(
          title,
          path,
          serverConfig(msg.config),
          deadline.signal,
        );
      }
      return makeSiteRuleWithGemini(
        title,
        path,
        geminiKey,
        geminiModel,
        llmTemperature,
        deadline.signal,
      );
    };

    run()
      .then(sendResponse)
      .catch((err) =>
        sendResponse(
          errorResponse(
            timedOutError(
              err,
              deadline.signal,
              msg.timeoutMs,
              stageName(msg.type),
            ),
          ),
        ),
      )
      .finally(deadline.dispose);

    return true;
  }

  if (msg.type === "OFFSCREEN_INPAINT_IMAGE") {
    const { src, bboxes, method, alwaysInpaint } = msg.data;
    const model = normalizeInpaintModel(msg.data.model);
    const segmentation = getCachedSegmentation(src);

    // "quality": standalone neural pass with Fast fallback per region.
    // Anything else normalizes to the Fast ladder (no model rung).
    (async () => {
      // The GPU toggle is read inside the model wrapper, but the persisted
      // state must be loaded before that call can resolve it (LMT-028).
      await Promise.all([yieldToMain(), ensureGpuState()]);
      if (method === "quality") {
        // Pre-validate weights BEFORE touching the model: a missing/incomplete
        // download must not trigger a silent re-fetch at translate time, and
        // must never surface as an error — run the Fast ladder (Telea rung
        // included) and switch the stored method back to fast. The user's
        // model choice is preserved so re-enabling Quality keeps it.
        const spec = inpaintModelSpec(model);
        let modelCached = false;
        try {
          modelCached = await isArtifactCached(spec.repo, spec.path);
        } catch {
          modelCached = false;
        }
        if (!modelCached) {
          console.warn(
            `[inpaint] ${spec.label} weights not cached — quality requested without a complete download; running Fast ladder and switching option back to fast.`,
          );
          try {
            await storage.setItem("sync:inpaint-method", "fast");
          } catch {}
          return inpaintImageAuto(src, bboxes, { segmentation, alwaysInpaint });
        }
      }
      return method === "quality"
        ? inpaintImageQuality(src, bboxes, {
            segmentation,
            alwaysInpaint,
            model,
          })
        : inpaintImageAuto(src, bboxes, { segmentation, alwaysInpaint });
    })()
      .then(sendResponse)
      .catch((err) => sendResponse({ error: err.message }));

    return true;
  }

  if (msg.type === "OFFSCREEN_DELETE_LLM_CACHE") {
    deleteModelAllInfoInCache(msg.data.modelId)
      .then(() => sendResponse({ success: true }))
      .catch((err) => sendResponse({ error: err.message }));

    return true;
  }

  if (msg.type === "OFFSCREEN_CHECK_WEBGPU_SUPPORT") {
    ensureWasmPaths();
    checkWebGPUHighPerf()
      .then((supported) => sendResponse({ supported }))
      .catch((err) => sendResponse({ supported: false, error: (err as Error).message }));
    return true;
  }

  if (msg.type === "OFFSCREEN_GPU_STATE_CHANGED") {
    // Provider flip (wasm↔webgpu): adopt the new toggles first, then drop every
    // hardware-bound session so the next inference recreates it with the new
    // provider list instead of reusing a stale one (LMT-028). The local LLM is
    // not ORT: it is only released when its own toggle actually went off, and
    // deferred if a page is mid-translation (LMT-029).
    const task = (async () => {
      await ensureGpuState();
      const before = gpuEnabledFor("llm");
      await refreshGpuState(msg.data);
      await Promise.allSettled([
        releaseDetection(),
        releaseOcrEngines(),
        releaseGate(),
        releaseLama(),
        releaseAot(),
      ]);
      const llmStillOn = gpuEnabledFor("llm");
      if (before && !llmStillOn) await releaseLocalLlmIdle();
      return { success: true };
    })();
    task.then(sendResponse).catch((err) => sendResponse({ success: false, error: (err as Error).message }));
    return true;
  }

  if (msg.type === "OFFSCREEN_MODE_CHANGED") {
    // The mode lives in `sync:current-mode`; switching away from Local has to
    // free 1–3 GB of WebLLM VRAM instead of waiting for the document to die
    // (LMT-029). `applyMode` is a no-op for Gemini ↔ API.
    const mode = (msg.data as { mode?: string } | undefined)?.mode;
    ensureGpuState()
      .then(() => applyMode(mode))
      .then(() => sendResponse({ success: true }))
      .catch((err) => sendResponse({ success: false, error: (err as Error).message }));
    return true;
  }

  if (msg.type === "OFFSCREEN_PREFETCH_MODEL") {
    const { type, data } = msg.data ?? {};
    const task = (async () => {
      ensureWasmPaths();
      if (type === "inpaint") {
        const spec = inpaintModelSpec(data);
        await downloadArtifactHF(spec.repo, spec.path, true);
      } else if (type === "ocr") {
        if (data === "manga-ocr") {
          await Promise.all([
            downloadArtifactHF(DefaultConfig.mangaOcrRepo, "encoder_model.onnx", true),
            downloadArtifactHF(DefaultConfig.mangaOcrRepo, "decoder_model.onnx", true),
            downloadArtifactHF(DefaultConfig.mangaOcrRepo, "vocab.txt", true),
          ]);
        } else if (data === "ppocrv6-manga") {
          await downloadArtifactHF(env.ppocrv6MangaRepo, "ppocr-rec-v6-small-manga.onnx", true);
        } else if (data === "pororo") {
          await Promise.all([
            downloadArtifactHF(env.pororoModelRepo, "brainocr.onnx", true),
            downloadArtifactHF(env.pororoModelRepo, "ocr-opt.txt", true),
          ]);
        } else {
          const raw = data && data !== "paddle" ? String(data) : "";
          const lang = !raw ? "chinese" : (SUPPORTED_LANG_GROUPS as readonly string[]).includes(raw) ? raw : resolveLangGroup(raw).group;
          await downloadArtifactHF(DefaultConfig.ocrRepo, DefaultConfig.ocrModelPath(lang), true);
          await downloadArtifactHF(DefaultConfig.ocrRepo, DefaultConfig.ocrDictPath(lang), true);
        }
      } else if (type === "detection") {
        const detId = normalizeDetectionModel(data);
        if (detId === "comic-bubble") await downloadArtifactHF(DefaultConfig.rtdetrModelRepo, "detector-v4-s_int8.onnx", true);
        else if (detId === "comic-text-detector") await downloadArtifactHF("direct-model-cache", DefaultConfig.comicTextDetectorUrl, true);
        else throw new Error(UNKNOWN_DETECTION_MODEL_MESSAGE(detId));
      }
      return { success: true };
    })();
    task.then(sendResponse).catch((err) => sendResponse({ error: (err as Error).message }));
    return true;
  }

  if (msg.type === "OFFSCREEN_LLM_CACHE_STATUS") {
    const ids: string[] = Array.isArray(msg.data?.modelIds) ? msg.data.modelIds : [];
    const task = (async () => {
      const statuses: Record<string, boolean> = {};
      await Promise.all(
        ids.map(async (id) => {
          try {
            statuses[id] = await hasModelInCache(id);
          } catch {
            statuses[id] = false;
          }
        }),
      );
      return { statuses };
    })();
    task.then(sendResponse).catch((err) => sendResponse({ error: (err as Error).message }));
    return true;
  }

  if (msg.type === "OFFSCREEN_GET_MODEL_STATUSES") {
    // Best-effort: report empty but success so background can fallback to local probes.
    sendResponse({ statuses: {}, downloads: {} });
    return true;
  }

  if (msg.type === "OFFSCREEN_GET_ACTIVE_DOWNLOADS") {
    sendResponse({ downloads: {} });
    return true;
  }
});
