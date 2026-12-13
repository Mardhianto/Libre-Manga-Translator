import type { MLCEngine } from "@mlc-ai/web-llm";
import {
  DefaultConfig,
  LOCAL_VISION_ENABLED,
  defaultLlmModelId,
  normalizeLlmModel,
} from "./configs";
import { createLlmEngine } from "./llm-engine";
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

let globalEngine: MLCEngine | null = null;
let currentlyLoadedModel: string | null = null;
/** In-flight translate jobs; a release requested mid-page is deferred to the last one (LMT-029). */
let activeJobs = 0;
let releasePending = false;

/**
 * Free the local LLM. Called when the user leaves Local mode or turns the
 * Translation GPU toggle off: the offscreen document otherwise lives for the
 * whole browser session and keeps 1–3 GB of VRAM plus the weights loaded
 * (LMT-029).
 *
 * The globals are cleared *before* awaiting `unload()` so a translate that
 * starts during teardown creates a fresh engine instead of grabbing the one
 * being disposed. `unload()` failures are not fatal — the pointers are already
 * gone, and the next translate reloads from cache.
 */
export async function releaseLocalLlm(): Promise<void> {
  const engine = globalEngine;
  globalEngine = null;
  currentlyLoadedModel = null;
  if (!engine) return;
  try {
    await engine.unload();
    console.info("[webllm] local LLM unloaded (VRAM freed)");
  } catch (err) {
    console.warn("[webllm] unload during release failed:", err);
  }
}

/**
 * Mode-change seam. Only leaving Local needs the VRAM back; switching
 * Gemini ↔ API touches no local engine, so it must not force a 3–6 GB reload
 * for a user who comes back.
 */
export async function applyMode(mode: string | null | undefined): Promise<void> {
  if (mode === "webgpu") return;
  await releaseLocalLlm();
}

/**
 * Release unless a page is mid-translation — aborting `chatCompletion` here
 * would turn a mode flip into a failed page. The last job's `finally` runs the
 * deferred release instead.
 */
export async function releaseLocalLlmIdle(): Promise<boolean> {
  if (activeJobs > 0) {
    releasePending = true;
    return false;
  }
  await releaseLocalLlm();
  return true;
}

/**
 * WebLLM has no `AbortSignal` support: `chatCompletion` runs until it decides
 * to stop. `interruptGenerate()` is the only way to end the decode loop early,
 * so a cancelled job is honoured by interrupting the engine the request is
 * already running on (LMT-010).
 *
 * The rejection reuses `signal.reason` when the caller supplied one, so a
 * deadline abort keeps the "Timed out after Ns: TRANSLATE_IMAGE" text the
 * background uses everywhere else.
 */
function abortError(signal?: AbortSignal): Error {
  const reason: unknown = signal?.reason;
  if (reason instanceof Error) return reason;
  return new DOMException("Translation job cancelled", "AbortError");
}

export async function translateLocal(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model = defaultLlmModelId(),
  temperature = DefaultConfig.llmTemperature,
  /** Auto-Detect only: the script the OCR gate identified. */
  detectedLabel?: string | null,
  /** Cancels generation at the job deadline (LMT-010). */
  signal?: AbortSignal,
): Promise<TranslateResult> {
  // Registered here (not in runLLMModel) so the answer and its correction
  // round-trip are one unit: a release requested between them waits instead of
  // tearing the engine out mid-page (LMT-029).
  return withLocalLlmJob(() =>
    translateLocalUncounted(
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

async function translateLocalUncounted(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model = defaultLlmModelId(),
  temperature = DefaultConfig.llmTemperature,
  /** Auto-Detect only: the script the OCR gate identified. */
  detectedLabel?: string | null,
  /** Cancels generation at the job deadline (LMT-010). */
  signal?: AbortSignal,
): Promise<TranslateResult> {
  signal?.throwIfAborted();
  const resolvedModel = normalizeLlmModel(model);
  if (!ocrResults || ocrResults.length === 0) {
    return { translations: [] };
  }
  const { systemPrompt, userPrompt, schema } = buildTranslationPrompts(
    ocrResults,
    targetLang,
    sourceLang,
    seriesContext,
    detectedLabel,
  );

  const calls: LlmRunInfo[] = [];
  let raw: any;
  let perf: LlmPerf | undefined;
  try {
    const first = await runLLMModel(
      systemPrompt,
      userPrompt,
      schema,
      resolvedModel,
      temperature,
      signal,
    );
    calls.push(first.info);
    raw = first.data;
    perf = first.perf;
  } catch (error) {
    throw attachDiagnostics(error, mergeRunInfo(calls));
  }

  const withPerf = (result: TranslateResult): TranslateResult =>
    // Token stats are additive debug data; a backend that cannot report them
    // (wllama on Firefox) simply leaves the field absent.
    perf ? { ...result, llmPerf: perf } : result;

  try {
    const validated = validateTranslationResult(raw, ocrResults.length, {
      sourceTexts: ocrResults,
      sourceLang,
      targetLang,
      run: mergeRunInfo(calls),
    });
    return withPerf(
      await correctUntranslatedLocal(
        validated,
        systemPrompt,
        userPrompt,
        schema,
        resolvedModel,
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
      `[webllm] validation failed (${error.code}): ${error.message} — requesting correction`,
    );
    try {
      const corrected = await runLLMModel(
        systemPrompt,
        `${userPrompt}\n\nCORRECTION: ${error.message}\nReturn the full corrected JSON now.`,
        schema,
        resolvedModel,
        temperature,
        signal,
      );
      calls.push(corrected.info);
      if (corrected.perf) perf = corrected.perf;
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
 *
 * Never loops. A correction that flags more boxes is a regression and is
 * discarded, and a failed correction round keeps the first answer: the page
 * is already valid, so polish must not turn it into an error.
 */
async function correctUntranslatedLocal(
  first: ValidatedTranslation,
  systemPrompt: string,
  userPrompt: string,
  schema: object,
  resolvedModel: string,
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
    const corrected = await runLLMModel(
      systemPrompt,
      `${userPrompt}\n\nCORRECTION: ${correctionPrompt}\nReturn the full corrected JSON now.`,
      schema,
      resolvedModel,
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
      `[webllm] untranslated correction failed — keeping the first answer:`,
      error,
    );
    return first;
  }
}

function range(start: number, end: number): number[] {
  const values: number[] = [];
  for (let i = start; i < end; i++) values.push(i);
  return values;
}

/**
 * Translate a page from per-box crops with the local VLM. Mirrors the text
 * path's one correction retry per request, but skips `correctUntranslated`:
 * the model's own transcript is the echo-check source, and a partial page must
 * fail rather than shift text into the wrong bubble.
 */
export async function translateLocalVision(
  crops: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  model = DefaultConfig.llmModels[0].id,
  temperature = DefaultConfig.llmTemperature,
  detectedLabel?: string | null,
  signal?: AbortSignal,
): Promise<TranslateResult & { sourceTexts: string[] }> {
  // Hard gate: Local vision is hidden for now. The offscreen branch already
  // forces `llmVision` false, but a direct call must not be able to start a
  // crop run from a stale setting or message.
  if (!LOCAL_VISION_ENABLED) {
    throw new Error("Local vision is disabled in this build.");
  }
  // Registered around the whole page so a release requested mid-page waits for
  // every batch instead of unloading the engine between them (LMT-029).
  return withLocalLlmJob(() =>
    translateLocalVisionUncounted(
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

async function translateLocalVisionUncounted(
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

  const resolvedModel = normalizeLlmModel(model);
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

    const calls: LlmRunInfo[] = [];
    let raw: any;
    try {
      const first = await runLLMModel(
        systemPrompt,
        userPrompt,
        schema,
        resolvedModel,
        temperature,
        signal,
        batch.images,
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
        `[webllm] vision batch ${i + 1}/${batches.length} failed (${error.code}): ${error.message} — requesting correction`,
      );
      try {
        const corrected = await runLLMModel(
          systemPrompt,
          `${userPrompt}\n\nCORRECTION: ${error.message}\nReturn the full corrected JSON now.`,
          schema,
          resolvedModel,
          temperature,
          signal,
          batch.images,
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

export async function makeSiteRuleLocal(
  title: string,
  path: string,
  model = defaultLlmModelId(),
  temperature = DefaultConfig.llmTemperature,
  signal?: AbortSignal,
): Promise<AIGeneratedRule> {
  const resolvedModel = normalizeLlmModel(model);
  const { systemPrompt, userPrompt, schema } = buildSiteRulePrompts(
    title,
    path,
  );

  const { data } = await withLocalLlmJob(() =>
    runLLMModel(
      systemPrompt,
      userPrompt,
      schema,
      resolvedModel,
      temperature,
      signal,
    ),
  );
  return data;
}

async function runLLMModel(
  systemPrompt: string,
  userPrompt: string,
  schema: object,
  model: string,
  temperature: number,
  signal?: AbortSignal,
  images?: string[],
): Promise<{ data: any; info: LlmRunInfo; perf?: LlmPerf }> {
  if (signal?.aborted) throw abortError(signal);

  if (!globalEngine) {
    globalEngine = await createLlmEngine();
  }

  if (currentlyLoadedModel !== model) {
    await globalEngine.reload(model);
    currentlyLoadedModel = model;
  }

  // `interruptGenerate()` stops the decode loop, but `chatCompletion` then
  // resolves with whatever was decoded so far (possibly nothing usable), so
  // the job must also reject: the promise below races the interrupt signal.
  const engine = globalEngine;
  let onAbort: (() => void) | undefined;
  const interrupted = new Promise<never>((_, reject) => {
    if (!signal) return;
    onAbort = () => {
      engine.interruptGenerate().catch(() => {});
      reject(abortError(signal));
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });

  try {
    if (signal?.aborted) throw abortError(signal);

    const t0 = performance.now();
    // WebLLM accepts OpenAI-style content parts. `image_url.detail` is not
    // supported, so the part carries only the URL.
    const userContent =
      images && images.length > 0
        ? [
            { type: "text" as const, text: userPrompt },
            ...images.map((url) => ({
              type: "image_url" as const,
              image_url: { url },
            })),
          ]
        : userPrompt;
    const reply = await Promise.race([
      engine.chatCompletion({
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userContent },
        ],
        temperature,
        response_format: {
          type: "json_object",
          schema: JSON.stringify(schema),
        },
      }),
      interrupted,
    ]);
    const totalMs = performance.now() - t0;

    const content = reply.choices[0]?.message?.content;
    if (!content) {
      throw new Error("Local LLM returned empty response");
    }

    // WebLLM reports OpenAI-style `finish_reason`; "length" means the answer hit
    // `max_tokens` and was cut, which the Debug export must show (LMT-032).
    const info: LlmRunInfo = {
      rawResponse: clipRawResponse(content),
      finishReason: reply.choices[0]?.finish_reason,
      promptChars: promptChars(systemPrompt, userPrompt),
    };

    try {
      return {
        data: parseLlmJson(content),
        info,
        perf: extractWebLlmPerf(reply, totalMs),
      };
    } catch (error) {
      console.error("Failed to parse LLM output:", content);
      // Keep the raw answer reachable: a parse failure is the one case where the
      // Debug export is the only way to see what the model actually wrote.
      throw attachDiagnostics(
        new Error(
          `Local LLM generated invalid JSON: ${(error as Error).message}`,
        ),
        info,
      );
    }
  } finally {
    if (onAbort) signal?.removeEventListener("abort", onAbort);
  }
}

/**
 * Job counter for deferred releases (LMT-029). `runLLMModel` is the only place
 * that keeps the engine busy, so enter/exit is textually adjacent to it here.
 */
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

/** Token stats from WebLLM usage (prefill/decode rates live in extra). */
function extractWebLlmPerf(
  reply: {
    usage?: {
      prompt_tokens?: number;
      completion_tokens?: number;
      extra?: {
        prefill_tokens_per_s?: number;
        decode_tokens_per_s?: number;
      };
    };
  },
  totalMs: number,
): LlmPerf | undefined {
  const usage = reply?.usage;
  if (!usage) return undefined;
  const promptTps = usage.extra?.prefill_tokens_per_s;
  const genTps = usage.extra?.decode_tokens_per_s;
  return {
    ...(usage.prompt_tokens !== undefined
      ? { promptTokens: usage.prompt_tokens }
      : {}),
    ...(usage.completion_tokens !== undefined
      ? { completionTokens: usage.completion_tokens }
      : {}),
    ...(promptTps !== undefined ? { promptTps } : {}),
    ...(genTps !== undefined ? { genTps } : {}),
    totalMs,
  };
}
