import { DefaultConfig } from "../configs";
import {
  buildSiteRulePrompts,
  buildTranslationPrompts,
  buildVisionTranslationPrompts,
} from "../prompts";
import { batchCrops, VISION_BATCH_API } from "../vision/crops";
import { mergeVisionResults, type VisionBatchResult } from "../vision/merge";
import {
  buildOllamaChatRequest,
  buildOpenAITextRequest,
  resolveChatEndpoint,
  type ResponseFormatMode,
  type ServerConfig,
} from "./schemas";
import {
  budgetVerdict,
  estimateTokens,
  resolveNumCtx,
  resolveOutputCap,
  VISION_TOKENS_PER_IMAGE,
  type BudgetVerdict,
} from "./prompt-budget";
import {
  keepBetterTranslation,
  untranslatedCorrectionPrompt,
} from "./correction";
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
} from "./validator";
import {
  backoffDelayMs,
  delayUnlessAborted,
  isAbortError,
  isNonRetryable,
  isRetryableRequestError,
  markNonRetryable,
  markTransient,
  parseRetryAfterMs,
} from "../request-retry";

export type { ServerConfig } from "./schemas";

export { parseLlmJson };

interface CallServerOptions {
  schema?: object;
  schemaName?: string;
  /** Reuse the format that already worked instead of retrying a rejected one. */
  startMode?: ResponseFormatMode;
  /** Appended to the user prompt for the single correction round-trip. */
  correction?: string;
  /** Accumulates one entry per HTTP round-trip (LMT-032). */
  calls?: LlmRunInfo[];
  /** Cancels the in-flight request when the job deadline passes (LMT-010). */
  signal?: AbortSignal;
  /** Answer budget from `resolveOutputCap(boxes)` (LMT-024). */
  maxTokens?: number;
  /** Context window to request; only the native Ollama schema can set one. */
  numCtx?: number;
  /** Data URLs for this request, in image order. */
  images?: string[];
}

interface ServerResponse {
  data: any;
  format: ResponseFormatMode;
  /** Raw answer + stop reason for the call that produced `data`. */
  info: LlmRunInfo;
}

const FORMAT_CHAINS: Record<ServerConfig["serverSchema"], ResponseFormatMode[]> = {
  openai: ["json_schema", "json_object"],
  // LM Studio serves the OpenAI API, where both formats are supported, so it
  // gets the same chain as `openai` (LMT-018/033).
  lmstudio: ["json_schema", "json_object"],
  // Native `format` takes the schema object directly; the fallbacks cover
  // servers whose grammar compiler rejects it (LMT-024).
  ollama: ["json_schema", "json_object", "none"],
};

/** Request-side knobs that survive format/capability fallbacks. */
interface RequestScope {
  /** Answer budget; becomes `num_predict` / `max_tokens`. */
  maxTokens: number;
  /** Context window; only the native Ollama schema can request one. */
  numCtx: number;
  /** Whether to ask the provider to skip reasoning tokens. */
  disableThinking: boolean;
  /** Prompt-size verdict, stamped onto every answered round-trip (LMT-024). */
  verdict?: BudgetVerdict;
  /** One-shot fallback state: a field the server rejected with a 400. */
  dropThink?: boolean;
  dropReasoningEffort?: boolean;
}

/** Does an error body look like "this server does not know that field"? */
function mentionsField(error: unknown, field: RegExp): boolean {
  const message = (error as { message?: unknown } | undefined)?.message;
  return typeof message === "string" && field.test(message);
}
async function requestOnce(
  systemPrompt: string,
  userPrompt: string,
  config: ServerConfig,
  schema: object | undefined,
  schemaName: string,
  mode: ResponseFormatMode,
  scope: RequestScope,
  retryCount = 0,
  signal?: AbortSignal,
  images?: string[],
): Promise<{ data: any; info: LlmRunInfo }> {
  // An aborted job must not open a socket at all: `throwIfAborted` rethrows the
  // caller's reason (a DOMException carrying the stage name), which is the text
  // the user should see rather than a generic network error.
  signal?.throwIfAborted();

  const url = resolveChatEndpoint(config.serverHost, config.serverSchema);

  const budget = { maxTokens: scope.maxTokens };
  const body =
    config.serverSchema === "ollama"
      ? buildOllamaChatRequest(
          config.serverModel,
          systemPrompt,
          userPrompt,
          {
            numCtx: scope.numCtx,
            numPredict: scope.maxTokens,
            temperature: config.temperature,
            // A model without a thinking template rejects `think`, so the
            // rejected-400 fallback clears it per request.
            disableThinking: !scope.dropThink,
          },
          schema,
          mode,
          images,
        )
      : buildOpenAITextRequest(
          config.serverModel,
          systemPrompt,
          userPrompt,
          config.temperature,
          schema,
          mode,
          schemaName,
          budget,
          scope.disableThinking && !scope.dropReasoningEffort,
          images,
        );

  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (config.useServerApiKey && config.serverApiKey) {
    headers["Authorization"] = `Bearer ${config.serverApiKey}`;
  }

  try {
    const response = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok) {
      const err = new Error(
        `API ${response.status}: ${(await response.text()).substring(0, 500)}`,
      ) as Error & { status?: number; retryAfterMs?: number };
      err.status = response.status;
      // A server that names its own cool-down knows better than our backoff.
      const retryAfterMs = parseRetryAfterMs(response.headers.get("retry-after"));
      if (retryAfterMs !== undefined) err.retryAfterMs = retryAfterMs;
      // Lets the overlay decide whether "Retry" is an honest offer.
      if (response.status === 429 || response.status >= 500) {
        markTransient(err);
      }
      throw err;
    }

    const data = await response.json();

    // Two shapes. Native Ollama reports the answer under `message` and its own
    // token counts (LMT-024); the OpenAI path - which LM Studio now uses -
    // nests it per choice. LM Studio's native `output[]` array is no longer
    // read: a thinking model puts a reasoning item first, and with a small
    // budget the message item is absent entirely (LMT-033).
    const native = config.serverSchema === "ollama";
    const message = native
      ? data?.message
      : data?.choices?.[0]?.message;
    const content = message?.content;

    if (!content) {
      // A thinking model on the OpenAI path returns its reasoning and an empty
      // `content`. LM Studio spells it `reasoning_content`, Ollama `/v1` and
      // most others `reasoning`; naming that explicitly beats "Empty response".
      const reasoning =
        message?.reasoning_content ?? message?.reasoning ?? data?.message?.reasoning;
      if (typeof reasoning === "string" && reasoning.length > 0) {
        const error = new Error(
          "Server returned reasoning text but no answer — the model is thinking, and its reasoning used the whole token budget. Turn on “Disable thinking”, or raise the context window.",
        ) as Error & { lmtReasoningOnly?: boolean };
        // Lets the catch below retry ONCE with thinking suppressed instead of
        // surfacing a failure the request itself can fix (LMT-033 follow-up).
        error.lmtReasoningOnly = true;
        throw markNonRetryable(error);
      }
      throw new Error("Empty response from server");
    }

    // Both schemas report a stop reason; Ollama's native reply puts it at the
    // top level, the OpenAI path nests it per choice. "length" is the
    // truncation signal (LMT-032).
    const finishReason: string | undefined = native
      ? data?.done_reason
      : data?.choices?.[0]?.finish_reason;

    const info: LlmRunInfo = {
      rawResponse: clipRawResponse(content),
      finishReason:
        typeof finishReason === "string" ? finishReason : undefined,
      promptChars: promptChars(systemPrompt, userPrompt),
      promptTokens:
        estimateTokens(systemPrompt, userPrompt) +
        (images?.length ?? 0) * VISION_TOKENS_PER_IMAGE,
      // Ground truth from the server: the number the estimate is measured
      // against. Native Ollama reports it; LM Studio exposes usage counts.
      promptEvalCount:
        typeof data?.prompt_eval_count === "number"
          ? data.prompt_eval_count
          : typeof data?.usage?.prompt_tokens === "number"
            ? data.usage.prompt_tokens
            : undefined,
      numCtx: native ? scope.numCtx : undefined,
      thinkingDisabled: native
        ? !scope.dropThink
        : scope.disableThinking && !scope.dropReasoningEffort,
      ...(scope.verdict ? { budgetLevel: scope.verdict.level, budgetWarning: scope.verdict.message } : {}),
    };

    try {
      return { data: parseLlmJson(content), info };
    } catch (parseError) {
      // Keep the raw cut-off/malformed answer on the error: if this attempt is
      // the one that finally fails, that text is the entire diagnosis. Marking
      // it non-retryable stops the identical request being sent twice.
      throw markNonRetryable(attachDiagnostics(parseError, info));
    }
  } catch (err) {
    // The model thought until the answer budget ran out. Resending the exact
    // request cannot help, but the same request with reasoning suppressed can:
    // retry once (the native Ollama schema already sends `think: false`).
    if (
      (err as { lmtReasoningOnly?: boolean }).lmtReasoningOnly === true &&
      config.serverSchema !== "ollama" &&
      !scope.disableThinking
    ) {
      console.warn(
        "[server] model answered with reasoning only — retrying once with thinking disabled",
      );
      return requestOnce(
        systemPrompt,
        userPrompt,
        config,
        schema,
        schemaName,
        mode,
        { ...scope, disableThinking: true },
        retryCount,
        signal,
        images,
      );
    }

    // A field the server does not understand is not a bad request on our side:
    // drop it once and try again before falling back to another format.
    if (
      (err as { status?: number }).status === 400 &&
      !isNonRetryable(err) &&
      !isAbortError(err)
    ) {
      if (
        !scope.dropThink &&
        config.serverSchema === "ollama" &&
        mentionsField(err, /think/i)
      ) {
        console.warn("[server] server rejected `think` — resending without it");
        return requestOnce(
          systemPrompt,
          userPrompt,
          config,
          schema,
          schemaName,
          mode,
          { ...scope, dropThink: true },
          retryCount,
          signal,
          images,
        );
      }
      if (
        !scope.dropReasoningEffort &&
        scope.disableThinking &&
        config.serverSchema !== "ollama" &&
        mentionsField(err, /reasoning_effort|reasoning\.effort/i)
      ) {
        console.warn(
          "[server] server rejected `reasoning_effort` — resending without it",
        );
        return requestOnce(
          systemPrompt,
          userPrompt,
          config,
          schema,
          schemaName,
          mode,
          { ...scope, dropReasoningEffort: true },
          retryCount,
          signal,
          images,
        );
      }
    }

    if (
      !isRetryableRequestError(err) ||
      retryCount >= DefaultConfig.serverMaxRetries
    ) {
      throw err;
    }

    // The server's own cool-down wins over our backoff; without one we widen
    // the wait per attempt and jitter it so sibling pages of the same chapter
    // do not resend into the same quota wall simultaneously.
    const retryAfterMs = (err as { retryAfterMs?: number }).retryAfterMs;
    const waitMs =
      retryAfterMs !== undefined && retryAfterMs > 0
        ? retryAfterMs
        : backoffDelayMs(retryCount, DefaultConfig.serverRetryDelayMs);
    const waited = await delayUnlessAborted(waitMs, signal);
    if (!waited) throw err;

    return requestOnce(
      systemPrompt,
      userPrompt,
      config,
      schema,
      schemaName,
      mode,
      scope,
      retryCount + 1,
      signal,
      images,
    );
  }
}

/**
 * A 400 on a request that carried images is most often "this model is text
 * only". Surface that as a hint instead of a bare server body; never fall back
 * to OCR automatically.
 */
function withVisionHint(error: unknown, hasImages: boolean): unknown {
  if (!hasImages || !error || typeof error !== "object") return error;
  const status = (error as { status?: number }).status;
  if (status !== 400 && status !== 422) return error;
  const message = (error as Error).message;
  if (
    typeof message !== "string" ||
    message.includes("vision-capable")
  ) {
    return error;
  }
  (error as Error).message = `${message} — is the selected model vision-capable?`;
  return error;
}

/**
 * POST one prompt and degrade the response format only when the server rejects
 * the format itself (400/422). Transport errors keep their own retry, and
 * auth/not-found/rate-limit errors never trigger a silent downgrade.
 */
async function callServer(
  systemPrompt: string,
  userPrompt: string,
  config: ServerConfig,
  options: CallServerOptions = {},
): Promise<ServerResponse> {
  const chain = options.schema
    ? FORMAT_CHAINS[config.serverSchema]
    : config.serverSchema === "ollama"
      ? (["none"] as ResponseFormatMode[])
      : (["json_object"] as ResponseFormatMode[]);

  const startIndex = options.startMode
    ? Math.max(0, chain.indexOf(options.startMode))
    : 0;
  const modes = chain.slice(startIndex);
  const prompt = options.correction
    ? `${userPrompt}\n\nCORRECTION: ${options.correction}\nReturn the full corrected JSON now.`
    : userPrompt;
  const schemaName = options.schemaName ?? "manga_translation";

  // Size the request before it is sent (LMT-024). The correction prompt is
  // longer than the page prompt, so it is measured separately rather than
  // inheriting the first call's numbers.
  const promptTokens =
    estimateTokens(systemPrompt, prompt) +
    (options.images?.length ?? 0) * VISION_TOKENS_PER_IMAGE;
  const outputCap =
    options.maxTokens ?? DefaultConfig.serverMaxOutputTokens;
  const numCtx = resolveNumCtx({
    promptTokens,
    outputCap,
    // `resolveNumCtx` grows past the request when the page needs it, so the
    // configured default is a floor, never a ceiling that truncates.
    requested: options.numCtx ?? config.numCtx ?? DefaultConfig.serverNumCtx,
  });
  // Only the native Ollama schema can actually request a window, so only there
  // does "this will not fit" describe what the server will do. LM Studio picks
  // its own window and rejects an over-long prompt loudly, and an
  // OpenAI-compatible server's window is unknown - voicing the Ollama
  // truncation warning on either would be a claim we cannot back (LMT-018).
  const verdict =
    config.serverSchema === "ollama"
      ? budgetVerdict({ promptTokens, outputCap, numCtx })
      : undefined;
  if (verdict && verdict.level !== "ok") {
    console.warn(`[server] prompt budget: ${verdict.message}`);
  }

  const scope: RequestScope = {
    maxTokens: outputCap,
    numCtx,
    disableThinking: config.disableThinking === true,
    verdict,
  };

  let lastError: unknown;

  for (let i = 0; i < modes.length; i++) {
    const mode = modes[i];
    try {
      const { data, info } = await requestOnce(
        systemPrompt,
        prompt,
        config,
        options.schema,
        schemaName,
        mode,
        scope,
        0,
        options.signal,
        options.images,
      );
      // Count only answered round-trips: a 400 format rejection spent no
      // inference, so counting it as a call would overstate page cost.
      options.calls?.push(info);
      if (i > 0) {
        console.warn(`[server] response_format fallback in use: ${mode}`);
      }
      return { data, format: mode, info };
    } catch (err) {
      const status = (err as Error & { status?: number }).status;
      const canFallback =
        (status === 400 || status === 422) && i < modes.length - 1;

      if (canFallback) {
        console.warn(
          `[server] response_format ${mode} rejected (HTTP ${status}) — retrying with ${modes[i + 1]}`,
        );
        lastError = err;
        continue;
      }

      // Surface the diagnostics a caller already accumulated (LMT-032): a
      // failure must still explain what the model was sent and returned.
      const error = options.calls?.length
        ? attachDiagnostics(err, mergeRunInfo(options.calls))
        : err;
      throw withVisionHint(error, Boolean(options.images?.length));
    }
  }

  throw lastError;
}

export async function translateWithServer(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext: SeriesContext | undefined,
  config: ServerConfig,
  /** Auto-Detect only: the script the OCR gate identified (LMT-030). */
  detectedLabel?: string | null,
  /** Cancels the in-flight request at the job deadline (LMT-010). */
  signal?: AbortSignal,
): Promise<TranslateResult> {
  if (!ocrResults || ocrResults.length === 0) {
    return { translations: [] };
  }

  signal?.throwIfAborted();

  const { systemPrompt, userPrompt, schema } = buildTranslationPrompts(
    ocrResults,
    targetLang,
    sourceLang,
    seriesContext,
    detectedLabel,
  );

  // One list for the whole page: a format fallback and the correction round
  // both cost a round-trip and must show up in `llmCalls` (LMT-032).
  const calls: LlmRunInfo[] = [];

  // Answer budget scales with the page (LMT-024): a constant 4096 was spent
  // before the JSON reached box 40.
  const maxTokens = resolveOutputCap(ocrResults.length);

  let response = await callServer(systemPrompt, userPrompt, config, {
    schema,
    schemaName: "manga_translation",
    calls,
    signal,
    maxTokens,
  });

  try {
    const validated = validateTranslationResult(response.data, ocrResults.length, {
      sourceTexts: ocrResults,
      sourceLang,
      targetLang,
      run: mergeRunInfo(calls),
    });
    return await correctUntranslated(
      validated,
      systemPrompt,
      userPrompt,
      schema,
      config,
      ocrResults,
      sourceLang,
      targetLang,
      calls,
      response.format,
      maxTokens,
      signal,
    );
  } catch (error) {
    if (!isTranslationValidationError(error)) throw error;

    console.warn(
      `[server] validation failed (${error.code}): ${error.message} — requesting correction`,
    );

    response = await callServer(systemPrompt, userPrompt, config, {
      schema,
      schemaName: "manga_translation",
      startMode: response.format,
      correction: error.message,
      calls,
      signal,
      maxTokens,
    });

    return validateTranslationResult(response.data, ocrResults.length, {
      sourceTexts: ocrResults,
      sourceLang,
      targetLang,
      run: mergeRunInfo(calls),
    });
  }
}

function range(start: number, end: number): number[] {
  const values: number[] = [];
  for (let i = start; i < end; i++) values.push(i);
  return values;
}

/**
 * Translate a page from per-box crops instead of OCR text. The model reads the
 * images and returns its own transcript, so no gate or OCR result is involved.
 *
 * Any batch that still fails after its one correction retry fails the whole
 * page: merging a partial answer would shift every following bubble.
 */
export async function translateWithServerVision(
  crops: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext: SeriesContext | undefined,
  config: ServerConfig,
  detectedLabel?: string | null,
  signal?: AbortSignal,
): Promise<TranslateResult & { sourceTexts: string[] }> {
  if (!crops.length) return { translations: [], sourceTexts: [] };
  signal?.throwIfAborted();

  // Vision batches have a deliberately small answer cap (`resolveOutputCap`),
  // and a thinking model spends it on reasoning before writing the JSON — the
  // page then sits for a minute and fails with "reasoning text but no answer".
  // LM Studio returned six crops in ~8 s only with thinking suppressed, so
  // image requests always skip reasoning; text mode keeps the user's setting.
  const visionConfig: ServerConfig = { ...config, disableThinking: true };

  const batches = batchCrops(crops, VISION_BATCH_API);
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
        // Only batch 0 refreshes the series memory; later batches must not
        // spend output tokens on a second summary.
        includeContext: i === 0,
      });

    const calls: LlmRunInfo[] = [];
    const maxTokens = resolveOutputCap(batch.count);

    let response = await callServer(systemPrompt, userPrompt, visionConfig, {
      schema,
      schemaName: "manga_translation",
      calls,
      signal,
      maxTokens,
      images: batch.images,
    });

    try {
      const validated = validateTranslationResult(response.data, batch.count, {
        // Deliberately omit `sourceTexts`: use the model's own transcript.
        sourceLang,
        targetLang,
        run: mergeRunInfo(calls),
      });
      batchResults.push({ ...validated, start: batch.start, count: batch.count });
    } catch (error) {
      if (!isTranslationValidationError(error)) throw error;

      console.warn(
        `[server] vision batch ${i + 1}/${batches.length} failed (${error.code}): ${error.message} — requesting correction`,
      );

      // One correction retry with the same images; crops are never regenerated.
      response = await callServer(systemPrompt, userPrompt, visionConfig, {
        schema,
        schemaName: "manga_translation",
        startMode: response.format,
        correction: error.message,
        calls,
        signal,
        maxTokens,
        images: batch.images,
      });
      const validated = validateTranslationResult(response.data, batch.count, {
        sourceLang,
        targetLang,
        run: mergeRunInfo(calls),
      });
      batchResults.push({ ...validated, start: batch.start, count: batch.count });
    }
  }

  return mergeVisionResults(batchResults, crops.length);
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
async function correctUntranslated(
  first: ValidatedTranslation,
  systemPrompt: string,
  userPrompt: string,
  schema: object,
  config: ServerConfig,
  ocrResults: string[],
  sourceLang: string,
  targetLang: string,
  calls: LlmRunInfo[],
  startMode: ResponseFormatMode,
  maxTokens: number,
  signal?: AbortSignal,
): Promise<ValidatedTranslation> {
  const flagged = first.diagnostics.untranslated;
  if (flagged.length === 0) return first;

  try {
    const response = await callServer(systemPrompt, userPrompt, config, {
      schema,
      schemaName: "manga_translation",
      startMode,
      correction: untranslatedCorrectionPrompt(flagged),
      calls,
      signal,
      maxTokens,
    });
    const corrected = validateTranslationResult(
      response.data,
      ocrResults.length,
      {
        sourceTexts: ocrResults,
        sourceLang,
        targetLang,
        run: mergeRunInfo(calls),
      },
    );
    return keepBetterTranslation(first, corrected);
  } catch (error) {
    console.warn(
      `[server] untranslated correction failed — keeping the first answer:`,
      error,
    );
    return first;
  }
}

export async function makeSiteRuleWithServer(
  title: string,
  path: string,
  config: ServerConfig,
  signal?: AbortSignal,
): Promise<AIGeneratedRule> {
  const { systemPrompt, userPrompt, schema } = buildSiteRulePrompts(title, path);
  const response = await callServer(systemPrompt, userPrompt, config, {
    schema,
    schemaName: "site_rule",
    signal,
  });
  return response.data;
}

export interface ServerProbeResult {
  success: boolean;
  models?: string[];
  error?: string;
  /**
   * Which server actually answered. `ollama` means a native `/api/version`
   * responded, so the caller can offer the schema upgrade that fixes prompt
   * truncation (LMT-024). `lmstudio` means `/api/v0/models` answered, which is
   * the only way to read the window LM Studio actually allocated.
   */
  provider?: "ollama" | "lmstudio" | "openai-compatible";
  /** True when the config still uses the truncating OpenAI path on Ollama. */
  suggestNativeOllama?: boolean;
  /**
   * The context window LM Studio reports for the loaded model, in tokens.
   * LM Studio ignores a per-request `context_length` on a resident model and
   * sets the window in its own UI, so this is the real number to show
   * (LMT-018). Absent when the model is not loaded or is not LM Studio.
   */
  loadedContextLength?: number;
}

/** Origin of a stored host, dropping `/v1`, `/api/v1` or `/api` suffixes. */
function originOf(host: string): string {
  return (host ?? "")
    .trim()
    .replace(/\/+$/, "")
    .replace(/\/(?:api\/v\d+|api|v\d+)$/i, "");
}

async function fetchOllamaTags(origin: string): Promise<string[] | null> {
  try {
    const response = await fetch(`${origin}/api/tags`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });
    if (!response.ok) return null;
    const data = await response.json();
    const models = Array.isArray(data?.models)
      ? data.models
          .map((m: { name?: string; model?: string }) => m?.name ?? m?.model)
          .filter((id: unknown): id is string => typeof id === "string")
      : [];
    return models;
  } catch {
    return null;
  }
}

interface LmStudioModels {
  models: string[];
  /** Window the loaded instance is really running with, if one is resident. */
  loadedContextLength?: number;
}

/**
 * Read LM Studio's own model list.
 *
 * `/api/v0/models` is the only endpoint that reports `loaded_context_length`,
 * and LM Studio ignores a per-request context override on a resident model -
 * so this is how the real window is discovered (LMT-018). Returns null when
 * the host is not LM Studio.
 */
async function fetchLmStudioModels(origin: string): Promise<LmStudioModels | null> {
  try {
    const response = await fetch(`${origin}/api/v0/models`, {
      method: "GET",
      headers: { "Content-Type": "application/json" },
    });
    if (!response.ok) return null;
    const data = await response.json();
    const entries: {
      id?: string;
      state?: string;
      loaded_context_length?: number;
    }[] = Array.isArray(data?.data) ? data.data : [];
    const models = entries
      .map((m) => m?.id)
      .filter((id: unknown): id is string => typeof id === "string");
    const loaded = entries.find((m) => m?.state === "loaded");
    return {
      models,
      loadedContextLength:
        typeof loaded?.loaded_context_length === "number"
          ? loaded.loaded_context_length
          : undefined,
    };
  } catch {
    return null;
  }
}

export async function testServerConnection(
  config: ServerConfig,
): Promise<ServerProbeResult> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (config.useServerApiKey && config.serverApiKey) {
    headers["Authorization"] = `Bearer ${config.serverApiKey}`;
  }

  // Native schema: probe the same API family the translate call will use, so a
  // green test means the real endpoint answered (LMT-024).
  if (config.serverSchema === "ollama") {
    const models = await fetchOllamaTags(originOf(config.serverHost));
    if (models === null) {
      return {
        success: false,
        error:
          "No Ollama server answered at /api/tags. Check that `ollama serve` is running and OLLAMA_ORIGINS allows this extension.",
        provider: "ollama",
      };
    }
    if (
      config.serverModel &&
      models.length > 0 &&
      !models.some(
        (name) =>
          name === config.serverModel ||
          name.split(":")[0] === config.serverModel.split(":")[0],
      )
    ) {
      // Not fatal: Ollama pulls on first use in some setups, and a remote
      // server may expose a name this list does not show.
      return {
        success: true,
        models,
        provider: "ollama",
        error: `Connected, but "${config.serverModel}" was not in /api/tags.`,
      };
    }
    return { success: true, models, provider: "ollama" };
  }

  // Probe the same API family the translate call will use: LM Studio resolves
  // to `<origin>/v1/...`, everything else to the stored host (LMT-018).
  const modelsBase =
    config.serverSchema === "lmstudio"
      ? `${originOf(config.serverHost)}/v1`
      : config.serverHost.endsWith("/")
        ? config.serverHost.slice(0, -1)
        : config.serverHost;
  const url = `${modelsBase}/models`;

  try {
    const response = await fetch(url, { method: "GET", headers });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const data = await response.json();
    const models: string[] =
      data?.data?.map((m: { id?: string }) => m?.id).filter(Boolean) ??
      (Array.isArray(data?.models) ? data.models : []);

    // The `lmstudio` schema talks to LM Studio's OpenAI API, so a green probe
    // above says nothing about the window it allocated. `/api/v0/models` does,
    // and it is the only place that number exists (LMT-018).
    if (config.serverSchema === "lmstudio") {
      const lm = await fetchLmStudioModels(originOf(config.serverHost));
      if (lm !== null) {
        return {
          success: true,
          models: models.length > 0 ? models : lm.models,
          provider: "lmstudio",
          loadedContextLength: lm.loadedContextLength,
          error:
            lm.loadedContextLength === undefined
              ? "Connected, but no model is loaded in LM Studio — load one before translating."
              : undefined,
        };
      }
    }

    // Detection runs on the same host: `/api/tags` is Ollama-only and costs one
    // local request. Seeing it while the config still uses `openai` is exactly
    // the silent-truncation case, so report it instead of staying quiet.
    const nativeModels = await fetchOllamaTags(originOf(config.serverHost));
    if (nativeModels !== null && nativeModels.length > 0) {
      return {
        success: true,
        models: models.length > 0 ? models : nativeModels,
        provider: "ollama",
        suggestNativeOllama: true,
      };
    }

    return { success: true, models, provider: "openai-compatible" };
  } catch (error) {
    return {
      success: false,
      error: (error as Error).message,
    };
  }
}
