import type { ChatCompletionMessage, Wllama } from "@wllama/wllama";
import {
  DefaultConfig,
  llmModelDef,
  localVisionAvailable,
  type LlmModelDef,
} from "./configs";
import {
  buildSiteRulePrompts,
  buildTranslationPrompts,
  buildVisionTranslationPrompts,
} from "./prompts";
import { batchCrops, VISION_BATCH_LOCAL } from "./vision/crops";
import { mergeVisionResults, type VisionBatchResult } from "./vision/merge";
import {
  attachDiagnostics,
  clipRawResponse,
  isTranslationValidationError,
  mergeRunInfo,
  parseLlmJson,
  promptChars,
  validateTranslationResult,
  type LlmRunInfo,
  type ValidatedTranslation,
} from "./server/validator";
import {
  keepBetterTranslation,
  untranslatedCorrectionPrompt,
} from "./server/correction";
import {
  fetchAndCacheWithProgress,
  streamArtifactToCache,
} from "./utils";
// Bundled at build time (~10 MB .wasm asset, not .js — outside the AMO
// 2MB-per-.js rule). Never the CDN variant (remote code is rejected).
//
// Dynamic so unit tests can import this module's release/bookkeeping seams
// without Vite's `?url` asset plugin (Bun cannot resolve it). The bundler still
// emits the wasm asset and resolves the URL when the engine actually starts.
const loadWllama = async () => {
  const [{ Wllama: WllamaClass, LoggerWithoutDebug }, wasm] =
    await Promise.all([
      import("@wllama/wllama"),
      import("@wllama/wllama/esm/wasm/wllama.wasm?url"),
    ]);
  return { WllamaClass, LoggerWithoutDebug, wasmUrl: wasm.default };
};

let wllama: Wllama | null = null;
let loadedModelId: string | null = null;
/** Whether the resident engine was loaded with its multimodal projector. */
let loadedWithVision = false;

function hfResolveUrl(repo: string, file: string): string {
  return `https://huggingface.co/${repo}/resolve/main/${file}`;
}

export function ggufUrl(def: LlmModelDef): string {
  return hfResolveUrl(def.repo as string, def.file as string);
}

/**
 * Projector URL, or null for a text-only row. The projector normally lives in
 * the same repo, but `mmprojRepo` keeps the door open for split repos; both
 * files still land in the model's `def.repo` CacheStorage bucket.
 */
export function mmprojUrl(def: LlmModelDef): string | null {
  if (!def.mmprojFile) return null;
  return hfResolveUrl(def.mmprojRepo ?? (def.repo as string), def.mmprojFile);
}

async function cachedBlob(repo: string, url: string): Promise<Blob | null> {
  try {
    const cache = await caches.open(repo);
    const res = await cache.match(url);
    if (!res || !res.ok) return null;
    const blob = await res.blob();
    return blob.size > 1024 ? blob : null;
  } catch {
    return null;
  }
}

async function cachedGgufBlob(def: LlmModelDef): Promise<Blob | null> {
  return cachedBlob(def.repo as string, ggufUrl(def));
}

async function cachedMmprojBlob(def: LlmModelDef): Promise<Blob | null> {
  const url = mmprojUrl(def);
  return url ? cachedBlob(def.repo as string, url) : null;
}

/**
 * Lightweight cache probe for cache-status checks. Uses the stored
 * content-length header instead of reading the body: a multi-GB blob() can
 * stall the check. With `requireMmproj`, the vision projector must be present
 * too, so the setup row only reads "cached" when a vision run can start.
 */
export async function isWllamaModelCached(
  def: LlmModelDef,
  requireMmproj = false,
): Promise<boolean> {
  const has = async (url: string | null): Promise<boolean> => {
    if (!url) return false;
    try {
      const cache = await caches.open(def.repo as string);
      const res = await cache.match(url);
      if (!res || !res.ok) return false;
      const size = parseInt(res.headers.get("content-length") ?? "0", 10);
      if (size > 1024) return true;
      // No content-length stored (older entries) — fall back to blob size.
      if (!res.headers.get("content-length")) {
        const blob = await res.blob();
        return blob.size > 1024;
      }
      return false;
    } catch {
      return false;
    }
  };
  if (!def.repo || !def.file) return false;
  if (!(await has(ggufUrl(def)))) return false;
  if (requireMmproj && !(await has(mmprojUrl(def)))) return false;
  return true;
}

/** Load can stall silently (blocked worker, slow ingest) — fail loudly instead. */
const LOAD_TIMEOUT_MS = 10 * 60 * 1000;

async function ensureWllama(
  def: LlmModelDef,
  onProgress?: (loaded: number, total: number) => void,
  onStage?: (text: string) => void,
  signal?: AbortSignal,
  vision = false,
): Promise<Wllama> {
  if (
    wllama &&
    loadedModelId === def.id &&
    loadedWithVision === vision &&
    wllama.isModelLoaded()
  ) {
    return wllama;
  }
  if (vision && (!def.vision || !def.mmprojFile)) {
    throw new Error(
      "Selected Local model cannot read images. Choose a vision-capable model or turn off “Enable Vision Mode”.",
    );
  }
  if (wllama) {
    try {
      await wllama.exit();
    } catch {
      // ignore teardown errors when switching models
    }
    wllama = null;
    loadedModelId = null;
    loadedWithVision = false;
  }
  onStage?.("Starting runtime…");
  const createInstance = async () => {
    const { WllamaClass, LoggerWithoutDebug, wasmUrl } = await loadWllama();
    return new WllamaClass({ default: wasmUrl }, {
      logger: LoggerWithoutDebug,
      suppressNativeLog: true,
    });
  };
  let instance = await createInstance();

  // Aggregate progress across the weights and the optional projector so the
  // setup button reports one download, not two disconnected bars.
  const expectedModelBytes =
    def.bytes ?? Math.round((def.weightMb ?? 0) * 1024 * 1024);
  const expectedMmprojBytes =
    vision && def.mmprojFile ? (def.mmprojBytes ?? 0) : 0;
  const grandTotal = expectedModelBytes + expectedMmprojBytes;
  const report =
    (base: number, fallbackTotal: number) =>
    (loaded: number, total: number) => {
      if (!onProgress) return;
      const totalForFile = total > 0 ? total : fallbackTotal;
      onProgress(
        base + loaded,
        grandTotal > 0 ? grandTotal : base + totalForFile,
      );
    };

  onStage?.("Reading cached model…");
  let modelBlob = await cachedGgufBlob(def);
  if (!modelBlob) {
    await fetchAndCacheWithProgress(
      def.repo as string,
      def.file as string,
      report(0, expectedModelBytes),
      { signal },
    );
    modelBlob = await cachedGgufBlob(def);
    if (!modelBlob) throw new Error("GGUF download produced no cached file");
  }

  let mmprojBlob: Blob | null = null;
  if (vision) {
    onStage?.("Reading cached vision projector…");
    mmprojBlob = await cachedMmprojBlob(def);
    if (!mmprojBlob) {
      const url = mmprojUrl(def);
      if (!url) throw new Error("Vision projector URL is missing");
      onStage?.("Downloading vision projector…");
      await streamArtifactToCache(url, def.repo as string, {
        signal,
        onProgress: report(modelBlob.size, expectedMmprojBytes),
      });
      mmprojBlob = await cachedMmprojBlob(def);
      if (!mmprojBlob) {
        throw new Error("Vision projector download produced no cached file");
      }
    }
  }

  onStage?.(
    vision
      ? "Loading weights and vision projector into memory — first run takes minutes…"
      : "Loading weights into memory — first run takes minutes…",
  );
  // ponytail: n_ctx 4096 keeps 4B GGUF KV cache within 32-bit wasm memory limits; raise if translation prompts exceed 1500 tokens
  const params = { n_ctx: 4096 };
  const blobs = mmprojBlob ? [modelBlob, mmprojBlob] : [modelBlob];
  const load = (async () => {
    try {
      await instance.loadModel(blobs, { ...params, n_gpu_layers: 999999 });
    } catch (err) {
      // WebGPU-by-default builds can fail where WebGPU is unavailable or
      // blocked: retry pure CPU on a fresh instance before giving up.
      const msg = (err as Error)?.message ?? "";
      if (/webgpu|gpu|dawn|abort|crash|pipeline|shader/i.test(msg)) {
        try {
          await instance.exit();
        } catch {}
        instance = await createInstance();
        await instance.loadModel(blobs, { ...params, n_gpu_layers: 0 });
      } else {
        throw err;
      }
    }
  })();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(
      () =>
        reject(
          new Error(
            "GGUF load timed out after 10 minutes — check the setup-tab console for worker/CSP errors",
          ),
        ),
      LOAD_TIMEOUT_MS,
    );
  });
  try {
    await Promise.race([load, timeout]);
    if (vision) {
      // A text-only load would silently ignore the second blob; fail here
      // instead of sending crops to a model that cannot see them.
      let hasImages = false;
      try {
        hasImages = instance.supportInputModality("image");
      } catch {
        hasImages = false;
      }
      if (!hasImages) {
        throw new Error(
          "The downloaded GGUF or vision projector does not expose image input. Re-download the model and its projector.",
        );
      }
    }
  } catch (err) {
    try {
      await instance.exit();
    } catch {}
    throw err;
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
  wllama = instance;
  loadedModelId = def.id;
  loadedWithVision = vision;
  return instance;
}

/** Explicit download step for setup UI (progress) — reuses the shared model cache. */
export async function downloadWllamaModel(
  def: LlmModelDef,
  onProgress?: (loaded: number, total: number) => void,
  onStage?: (text: string) => void,
  signal?: AbortSignal,
  vision = false,
): Promise<void> {
  await ensureWllama(def, onProgress, onStage, signal, vision);
}

export async function resetWllama(): Promise<void> {
  if (wllama) {
    try {
      await wllama.exit();
    } catch {
      // ignore teardown errors
    }
    wllama = null;
    loadedModelId = null;
    loadedWithVision = false;
  }
}

/** In-flight local jobs; a release requested mid-page is deferred (LMT-029). */
let activeJobs = 0;
let releasePending = false;

/**
 * Free the resident GGUF engine. Mirrors `webllm.ts` `releaseLocalLlm()`:
 * `applyMode()` calls it when the user leaves Local, and keeping a 2 GB model
 * loaded in the Firefox background iframe for the rest of the session is the
 * same regression LMT-029 fixed on Chrome.
 */
export async function releaseLocalLlm(): Promise<void> {
  await resetWllama();
}

/** Mode-change seam. Gemini ↔ API touches no local engine, so it is a no-op. */
export async function applyMode(mode: string | null | undefined): Promise<void> {
  if (mode === "webgpu") return;
  await releaseLocalLlm();
}

/** Release unless a page is mid-translation; the last job runs it instead. */
export async function releaseLocalLlmIdle(): Promise<boolean> {
  if (activeJobs > 0) {
    releasePending = true;
    return false;
  }
  await releaseLocalLlm();
  return true;
}

/** Job counter for deferred releases — see `withLocalLlmJob` in webllm.ts. */
export async function withLocalLlmJob<T>(task: () => Promise<T>): Promise<T> {
  activeJobs++;
  try {
    return await task();
  } finally {
    activeJobs--;
    if (activeJobs === 0 && releasePending) {
      releasePending = false;
      void releaseLocalLlm();
    }
  }
}

export async function deleteWllamaCache(def: LlmModelDef): Promise<void> {
  if (wllama && loadedModelId === def.id) {
    await resetWllama();
  }
  try {
    const cache = await caches.open(def.repo as string);
    await cache.delete(ggufUrl(def));
    const projector = mmprojUrl(def);
    if (projector) await cache.delete(projector);
  } catch {
    // cache already gone - nothing to do
  }
}

export function isWllamaModelLoaded(id: string): boolean {
  return !!wllama && loadedModelId === id && wllama.isModelLoaded();
}

export interface WllamaGpuCapability {
  ok: boolean;
  reason: "webgpu-ready" | "no-navigator-gpu" | "no-jspi" | "no-adapter";
  /** human-readable cause, persisted to the debug log when WebGPU is unusable */
  detail: string;
}

/**
 * Pre-check whether this browser can run wllama on WebGPU. The three
 * probes mirror @wllama/wllama src/utils.ts (isSupportWebGPU /
 * isSupportJSPI) plus an adapter request; they are inlined so the check
 * runs without instantiating Wllama. An adapter alone is NOT enough on
 * Firefox: without JSPI wllama disables WebGPU and falls back to CPU.
 */
export async function canUseWllamaWebGPU(): Promise<WllamaGpuCapability> {
  if (!(navigator as any)?.gpu) {
    return {
      ok: false,
      reason: "no-navigator-gpu",
      detail: "navigator.gpu missing — enable dom.webgpu.enabled in about:config",
    };
  }
  if (!(WebAssembly as any)?.Suspending) {
    return {
      ok: false,
      reason: "no-jspi",
      detail:
        "WebAssembly.Suspending (JSPI) missing — enable javascript.options.wasm_js_promise_integration in about:config",
    };
  }
  try {
    const adapter = await (navigator as any).gpu.requestAdapter();
    if (!adapter) {
      return {
        ok: false,
        reason: "no-adapter",
        detail: "navigator.gpu present but requestAdapter() returned null",
      };
    }
  } catch (e) {
    return {
      ok: false,
      reason: "no-adapter",
      detail: `requestAdapter() threw: ${(e as Error)?.message ?? String(e)}`,
    };
  }
  return { ok: true, reason: "webgpu-ready", detail: "WebGPU adapter + JSPI available" };
}

async function runWllamaModel(
  systemPrompt: string,
  userPrompt: string,
  schema: string,
  def: LlmModelDef,
  temperature = DefaultConfig.llmTemperature,
  signal?: AbortSignal,
  images?: ArrayBuffer[],
) {
  if (signal?.aborted) throw abortError(signal);
  const vision = !!images && images.length > 0;
  const instance = await ensureWllama(
    def,
    undefined,
    undefined,
    signal,
    vision,
  );
  const messages: ChatCompletionMessage[] = [
    { role: "system", content: systemPrompt },
    vision
      ? {
          role: "user",
          content: [
            { type: "text", text: userPrompt },
            ...images.map((data) => ({ type: "image" as const, data })),
          ],
        }
      : { role: "user", content: userPrompt },
  ];

  // Disable Qwen thinking mode when the template supports it; harmless otherwise.
  let chat_template_kwargs: Record<string, unknown> | undefined;
  try {
    const tpl = instance.getChatTemplate() ?? "";
    if (tpl.includes("thinking")) chat_template_kwargs = { enable_thinking: false };
  } catch {
    // template unreadable — proceed without kwargs
  }

  const parsedSchema = JSON.parse(schema);
  const attempts: ({ type: "json_schema" } | { type: "json_object" } | null)[] =
    [
      { type: "json_schema" },
      { type: "json_object" },
      null, // unconstrained fallback; parseLlmJson below still applies
    ];
  let resultText = "";
  let llmPerf: LlmPerf | undefined;
  let llmFinishReason: string | undefined;
  let lastErr: unknown = null;
  for (const mode of attempts) {
    try {
      const t0 = performance.now();
      const reply = await instance.createChatCompletion({
        messages,
        temperature,
        max_tokens: 1024,
        timings_per_token: true,
        ...(signal ? { abortSignal: signal } : {}),
        ...(chat_template_kwargs ? { chat_template_kwargs } : {}),
        ...(mode === null
          ? {}
          : mode.type === "json_schema"
            ? {
                response_format: {
                  type: "json_schema",
                  json_schema: {
                    name: "translation",
                    schema: parsedSchema,
                  },
                },
              }
            : { response_format: { type: "json_object" } }),
      });
      llmPerf = extractWllamaPerf(reply, performance.now() - t0);
      resultText = reply.choices[0].message.content as string;
      llmFinishReason = reply.choices[0].finish_reason ?? undefined;
      break;
    } catch (err) {
      lastErr = err;
      // A deadline abort is not a dead worker: keep the engine loaded so the
      // next page does not pay a multi-minute GGUF reload (LMT-010).
      if (signal?.aborted) throw abortError(signal);
      const msg = (err as Error)?.message ?? String(err);
      if (/crash|abort/i.test(msg)) {
        // Worker aborted or crashed — instance dead. Reset singleton to prevent poisoning future attempts.
        await resetWllama();
        throw err instanceof Error ? err : new Error(String(err));
      }
    }
  }
  if (!resultText) {
    const msg = (lastErr as Error)?.message ?? String(lastErr);
    if (/crash|abort/i.test(msg)) {
      await resetWllama();
    }
    throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
  }

  const info: LlmRunInfo = {
    rawResponse: clipRawResponse(resultText),
    finishReason: llmFinishReason,
    promptChars: promptChars(systemPrompt, userPrompt),
  };
  try {
    return { data: parseLlmJson(resultText), info, llmPerf };
  } catch (error) {
    console.error("Failed to parse LLM output:", resultText);
    throw attachDiagnostics(
      new Error(`Local LLM generated invalid JSON: ${(error as Error).message}`),
      info,
    );
  }
}

/** Reuse the caller's abort reason so the user sees "Timed out after Ns: …". */
function abortError(signal?: AbortSignal): Error {
  const reason: unknown = signal?.reason;
  if (reason instanceof Error) return reason;
  return new DOMException("Translation job cancelled", "AbortError");
}

/**
 * Token stats for one wllama request. The non-streaming response type
 * carries usage but no timings, so prefer the llama-server timings block
 * when the runtime includes it and fall back to wall-clock decode rate.
 */
function extractWllamaPerf(reply: unknown, totalMs: number): LlmPerf | undefined {
  const raw = reply as unknown as {
    usage?: { prompt_tokens?: number; completion_tokens?: number };
    timings?: {
      prompt_n?: number;
      predicted_n?: number;
      prompt_ms?: number;
      predicted_ms?: number;
      prompt_per_second?: number;
      predicted_per_second?: number;
    };
  };
  const usage = raw?.usage;
  const t = raw?.timings;
  if (!usage && !t) return undefined;
  const promptTokens = usage?.prompt_tokens ?? t?.prompt_n;
  const completionTokens = usage?.completion_tokens ?? t?.predicted_n;
  const promptTps = t?.prompt_per_second;
  const genTps = t?.predicted_per_second ??
    (totalMs > 0 && completionTokens
      ? completionTokens / (totalMs / 1000)
      : undefined);
  return {
    ...(promptTokens !== undefined ? { promptTokens } : {}),
    ...(completionTokens !== undefined ? { completionTokens } : {}),
    ...(t?.prompt_ms !== undefined ? { promptMs: t.prompt_ms } : {}),
    ...(t?.predicted_ms !== undefined ? { genMs: t.predicted_ms } : {}),
    ...(promptTps !== undefined ? { promptTps } : {}),
    ...(genTps !== undefined ? { genTps } : {}),
    totalMs,
  };
}

export async function translateWithWllama(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model?: string,
  temperature = DefaultConfig.llmTemperature,
  /** Auto-Detect only: the script the OCR gate identified (LMT-030). */
  detectedLabel?: string | null,
  /** Cancels generation at the job deadline (LMT-010). */
  signal?: AbortSignal,
): Promise<TranslateResult> {
  // One unit per page: the answer and its correction retry must not be split
  // by a release requested between them (LMT-029).
  return withLocalLlmJob(() =>
    translateWithWllamaUncounted(
      ocrResults,
      targetLang,
      sourceLang,
      seriesContext,
      model,
      temperature,
      detectedLabel,
      signal,
    ),
  );
}

async function translateWithWllamaUncounted(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model?: string,
  temperature = DefaultConfig.llmTemperature,
  /** Auto-Detect only: the script the OCR gate identified (LMT-030). */
  detectedLabel?: string | null,
  /** Cancels generation at the job deadline (LMT-010). */
  signal?: AbortSignal,
): Promise<TranslateResult> {
  if (signal?.aborted) throw abortError(signal);
  if (!ocrResults || ocrResults.length === 0) {
    return { translations: [] };
  }
  const def = llmModelDef(model);

  const { systemPrompt, userPrompt, schema } = buildTranslationPrompts(
    ocrResults,
    targetLang,
    sourceLang,
    seriesContext,
    detectedLabel,
  );

  const calls: LlmRunInfo[] = [];
  let first: Awaited<ReturnType<typeof runWllamaModel>>;
  try {
    first = await runWllamaModel(
      systemPrompt,
      userPrompt,
      JSON.stringify(schema),
      def,
      temperature,
      signal,
    );
  } catch (error) {
    throw attachDiagnostics(error, mergeRunInfo(calls));
  }
  calls.push(first.info);
  // Token stats are additive debug data; absent when the runtime omits timings.
  const withPerf = (result: ValidatedTranslation): TranslateResult =>
    first.llmPerf ? { ...result, llmPerf: first.llmPerf } : result;

  try {
    const validated = validateTranslationResult(first.data, ocrResults.length, {
      sourceTexts: ocrResults,
      sourceLang,
      targetLang,
      run: mergeRunInfo(calls),
    });
    return withPerf(
      await correctUntranslatedWllama(
        validated,
        systemPrompt,
        userPrompt,
        JSON.stringify(schema),
        def,
        temperature,
        ocrResults,
        sourceLang,
        targetLang,
        calls,
        signal,
      ),
    );
  } catch (error) {
    if (!isTranslationValidationError(error)) throw error;

    console.warn(
      `[wllama] validation failed (${error.code}): ${error.message} — requesting correction`,
    );
    try {
      const corrected = await runWllamaModel(
        systemPrompt,
        `${userPrompt}\n\nCORRECTION: ${error.message}\nReturn the full corrected JSON now.`,
        JSON.stringify(schema),
        def,
        temperature,
        signal,
      );
      calls.push(corrected.info);
      return withPerf(
        validateTranslationResult(corrected.data, ocrResults.length, {
          sourceTexts: ocrResults,
          sourceLang,
          targetLang,
          run: mergeRunInfo(calls),
        }),
      );
    } catch (retryError) {
      throw attachDiagnostics(retryError, mergeRunInfo(calls));
    }
  }
}

/**
 * One correction round for boxes the validator refused (C3). The page parsed
 * and every box has an entry, so this is not the format-failure path above:
 * the model simply left some boxes empty, echoed, or in the wrong language.
 */
async function correctUntranslatedWllama(
  first: ValidatedTranslation,
  systemPrompt: string,
  userPrompt: string,
  schemaStr: string,
  def: LlmModelDef,
  temperature: number,
  ocrResults: string[],
  sourceLang: string,
  targetLang: string,
  calls: LlmRunInfo[],
  signal?: AbortSignal,
): Promise<ValidatedTranslation> {
  const flagged = first.diagnostics.untranslated;
  if (flagged.length === 0) return first;

  try {
    const correctionPrompt = untranslatedCorrectionPrompt(flagged);
    const corrected = await runWllamaModel(
      systemPrompt,
      `${userPrompt}\n\nCORRECTION: ${correctionPrompt}\nReturn the full corrected JSON now.`,
      schemaStr,
      def,
      temperature,
      signal,
    );
    calls.push(corrected.info);
    const second = validateTranslationResult(corrected.data, ocrResults.length, {
      sourceTexts: ocrResults,
      sourceLang,
      targetLang,
      run: mergeRunInfo(calls),
    });
    return keepBetterTranslation(first, second);
  } catch (error) {
    console.warn(
      `[wllama] untranslated correction failed — keeping the first answer:`,
      error,
    );
    return first;
  }
}

/**
 * Translate a page from per-box crops with a wllama VLM. Mirrors the WebLLM
 * vision path's one correction retry per batch but skips the text echo check:
 * the model's own transcript is the source, and a partial page must fail
 * rather than shift text into the wrong bubble.
 */
export async function translateWithWllamaVision(
  crops: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model = DefaultConfig.llmModels[0].id,
  temperature = DefaultConfig.llmTemperature,
  detectedLabel?: string | null,
  signal?: AbortSignal,
): Promise<TranslateResult & { sourceTexts: string[] }> {
  // Registered around the whole page so a release requested mid-page waits for
  // every batch instead of unloading the engine between them (LMT-029).
  return withLocalLlmJob(() =>
    translateWithWllamaVisionUncounted(
      crops,
      targetLang,
      sourceLang,
      seriesContext,
      model,
      temperature,
      detectedLabel,
      signal,
    ),
  );
}

async function translateWithWllamaVisionUncounted(
  crops: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model = DefaultConfig.llmModels[0].id,
  temperature = DefaultConfig.llmTemperature,
  detectedLabel?: string | null,
  signal?: AbortSignal,
): Promise<TranslateResult & { sourceTexts: string[] }> {
  signal?.throwIfAborted();
  if (!crops.length) return { translations: [], sourceTexts: [] };

  const def = llmModelDef(model);
  if (!localVisionAvailable(def.id)) {
    throw new Error(
      "Selected Local model cannot read images. Choose a vision-capable model or turn off “Enable Vision Mode”.",
    );
  }

  const batches = batchCrops(crops, VISION_BATCH_LOCAL);
  const batchResults: VisionBatchResult[] = [];

  for (let i = 0; i < batches.length; i++) {
    signal?.throwIfAborted();
    const batch = batches[i];
    const { systemPrompt, userPrompt, schema } =
      buildVisionTranslationPrompts({
        batchSize: batch.count,
        boxIndexes: range(batch.start, batch.start + batch.count),
        targetLang,
        sourceLang,
        seriesContext,
        detectedLabel,
        includeContext: i === 0,
      });
    const images = batch.images.map(dataUrlToArrayBuffer);

    const calls: LlmRunInfo[] = [];
    let raw: unknown;
    try {
      const first = await runWllamaModel(
        systemPrompt,
        userPrompt,
        JSON.stringify(schema),
        def,
        temperature,
        signal,
        images,
      );
      calls.push(first.info);
      raw = first.data;
    } catch (error) {
      throw attachDiagnostics(error, mergeRunInfo(calls));
    }

    let validated: ValidatedTranslation;
    try {
      validated = validateTranslationResult(raw, batch.count, {
        // Deliberately omit `sourceTexts`: use the model's own transcript.
        sourceLang,
        targetLang,
        run: mergeRunInfo(calls),
      });
    } catch (error) {
      if (!isTranslationValidationError(error)) throw error;

      console.warn(
        `[wllama] vision batch ${i + 1}/${batches.length} failed (${error.code}): ${error.message} — requesting correction`,
      );
      try {
        const corrected = await runWllamaModel(
          systemPrompt,
          `${userPrompt}\n\nCORRECTION: ${error.message}\nReturn the full corrected JSON now.`,
          JSON.stringify(schema),
          def,
          temperature,
          signal,
          images,
        );
        calls.push(corrected.info);
        validated = validateTranslationResult(corrected.data, batch.count, {
          sourceLang,
          targetLang,
          run: mergeRunInfo(calls),
        });
      } catch (retryError) {
        throw attachDiagnostics(retryError, mergeRunInfo(calls));
      }
    }

    batchResults.push({
      ...validated,
      start: batch.start,
      count: batch.count,
    });
  }

  return mergeVisionResults(batchResults, crops.length);
}

function range(start: number, end: number): number[] {
  const values: number[] = [];
  for (let i = start; i < end; i++) values.push(i);
  return values;
}

/**
 * Canvas crops are base64 JPEG data URLs. wllama wants raw bytes, so decode
 * locally rather than round-tripping through `fetch("data:…")`.
 */
function dataUrlToArrayBuffer(dataUrl: string): ArrayBuffer {
  const comma = dataUrl.indexOf(",");
  if (comma < 0) throw new Error("Invalid crop data URL");
  const header = dataUrl.slice(0, comma);
  const payload = dataUrl.slice(comma + 1);
  if (!header.includes(";base64")) {
    return new TextEncoder().encode(decodeURIComponent(payload))
      .buffer as ArrayBuffer;
  }
  const binary = atob(payload);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer as ArrayBuffer;
}

export async function makeSiteRuleWithWllama(
  title: string,
  path: string,
  model?: string,
  temperature = DefaultConfig.llmTemperature,
  signal?: AbortSignal,
): Promise<AIGeneratedRule> {
  return withLocalLlmJob(() =>
    makeSiteRuleWithWllamaUncounted(title, path, model, temperature, signal),
  );
}

async function makeSiteRuleWithWllamaUncounted(
  title: string,
  path: string,
  model?: string,
  temperature = DefaultConfig.llmTemperature,
  signal?: AbortSignal,
): Promise<AIGeneratedRule> {
  if (signal?.aborted) throw abortError(signal);
  const def = llmModelDef(model);
  const { systemPrompt, userPrompt, schema } = buildSiteRulePrompts(
    title,
    path,
  );

  const { data } = await runWllamaModel(
    systemPrompt,
    userPrompt,
    JSON.stringify(schema),
    def,
    temperature,
    signal,
  );
  return data as AIGeneratedRule;
}
