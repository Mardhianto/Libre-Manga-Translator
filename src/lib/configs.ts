import type { ChatOptions } from "@mlc-ai/web-llm";
import { env } from "./env";
import type { InpaintModel } from "./inpaint/types";

const ocrLangGroupMap: Record<string, string> = {
  // English
  English: "english",

  // Chinese/Japanese
  Japanese: "chinese",
  "Chinese (Simplified)": "chinese",
  "Chinese (Traditional)": "chinese",

  // Korean & Thai
  Korean: "korean",
  Thai: "thai",
  Greek: "greek",

  // East Slavic
  Russian: "eslav",
  Bulgarian: "eslav",
  Ukrainian: "eslav",
  Belarusian: "eslav",

  // v3 Models (South Asian & Middle Eastern)
  Arabic: "arabic",
  Urdu: "arabic",
  "Persian/Farsi": "arabic",
  Hindi: "hindi",
  Marathi: "hindi",
  Nepali: "hindi",
  Sanskrit: "hindi",
  Tamil: "tamil",
  Telugu: "telugu",

  // All other Latin-based languages will default to "latin" if not explicitly mapped
};

/** WebGPU feature a local LLM may require before `reload()` will succeed. */
export type LlmRequiredFeature = "shader-f16";

/** Which runtime serves a local model: WebLLM/MLC chunks, or wllama GGUF. */
export type LlmEngine = "webllm" | "wllama";

/**
 * One selectable local LLM.
 *
 * `vram` is the *runtime* label shown next to the name; `weightMb` is the
 * measured download footprint, so the two numbers stop being the same string
 * (LMT-013). `engine`/`browsers` describe the build that offers the row:
 * WebLLM models are Chrome-only, wllama GGUF models are Firefox-only, because
 * `@mlc-ai/web-llm` cannot fit the 2 MB-per-.js AMO limit and Firefox has no
 * WebGPU compute path for it.
 */
export interface LlmModelDef {
  id: string;
  label: string;
  desc: string;
  vram: string;
  /** Sum of the model repo's weight shards, in MiB. */
  weightMb: number;
  /** Adapter feature WebLLM checks before loading (see `ShaderF16SupportError`). */
  requiresFeature?: LlmRequiredFeature;
  /** Defaults to "webllm" so merged/pre-existing rows stay WebLLM. */
  engine?: LlmEngine;
  /** Build targets this model is offered on ("chrome" covers non-Firefox). */
  browsers?: string[];
  /** True when the model accepts image input (`ModelType.VLM` upstream). */
  vision?: boolean;
  /** wllama-only: HF repo + file served through the shared model cache. */
  repo?: string;
  file?: string;
  /** wllama-only: exact GGUF size, used by the storage manager. */
  bytes?: number;
  /**
   * wllama-only VLM: the multimodal projector GGUF loaded alongside the
   * model. `mmprojRepo` defaults to `repo` when omitted.
   */
  mmprojRepo?: string;
  mmprojFile?: string;
  /** wllama-only VLM: exact mmproj size, used by the storage manager. */
  mmprojBytes?: number;
}

/** @deprecated kept for imports written against the Chrome branch; use `LlmModelDef`. */
export type LlmModelOption = LlmModelDef;

export const DefaultConfig = {
  currentMode: "webgpu",
  sourceLang: "Auto-Detect",
  targetLang: "English",

  // Translation backends: "webgpu" (in-browser WebLLM) | "gemini" (cloud) | "api" (external server)
  // The `webgpu` id is a persisted storage value (`sync:current-mode`) and
  // stays for compatibility. It is NOT the label: in the default local config
  // the detector, Japanese/Chinese OCR and LaMa inpaint run on WASM CPU
  // (see `hardware.ts` `WEBGPU_INCOMPATIBLE_MARKERS`), so the mode is named
  // for what it guarantees — nothing leaves the device — not for one provider.
  modes: [
    {
      id: "webgpu",
      label: "Local",
      color: "amber",
      classes: "text-amber-700 dark:text-amber-400",
      activeClasses: "bg-amber-100 dark:bg-amber-900/30",
    },
    {
      id: "gemini",
      label: "Gemini",
      color: "emerald",
      classes: "text-emerald-700 dark:text-emerald-400",
      activeClasses: "bg-emerald-100 dark:bg-emerald-900/30",
    },
    {
      id: "api",
      label: "API Mode",
      color: "sky",
      classes: "text-sky-700 dark:text-sky-400",
      activeClasses: "bg-sky-100 dark:bg-sky-900/30",
    },
  ],

  // External LLM server (API Mode) - Ollama / LM Studio / OpenAI-compatible
  serverHost: "http://127.0.0.1:11434/v1",
  /**
   * Native `/api/chat`. The OpenAI-compatible path cannot carry `num_ctx` or
   * `think`: Ollama drops the first and silently cuts the start of any prompt
   * that overflows, and thinking tokens spend the answer budget (LMT-024).
   * The default host is Ollama, so the default schema is the one that works
   * with it. Saved profiles keep their own value.
   */
  serverSchema: "ollama",
  serverModel: "qwen3.5:4b",
  useServerApiKey: false,
  serverApiKey: "",
  serverEndpoints: {
    openai: "chat/completions",
    // The OpenAI API LM Studio serves at /v1 (LMT-018/033).
    lmstudio: "v1/chat/completions",
    ollama: "api/chat",
  },
  /**
   * Context window requested per translate. Ollama's own default is 4096, and
   * `resolveNumCtx` still grows past this when a page plus its answer needs
   * more - a window smaller than the prompt is what silently truncates it.
   * 8192 is the shipped floor so a normal page plus its series context does not
   * start at the minimum window; users with small GPUs can lower it.
   */
  serverNumCtx: 8192,
  /** Ask the model to skip reasoning tokens; they are billed to the answer cap. */
  serverDisableThinking: false,
  /** Fallback answer budget when a caller does not size it per page. */
  serverMaxOutputTokens: 4096,
  serverMaxRetries: 1,
  serverRetryDelayMs: 2000,
  /** API server model accepts image input (user-declared; no metadata). */
  serverVision: false,

  /**
   * Gemini is a shared cloud endpoint that answers 503 "high demand" and 429
   * under load. Two extra attempts (~2 s, ~4 s + jitter) rides out a spike
   * without turning a page into a hard failure (LMT-034).
   */
  geminiMaxRetries: 2,
  geminiRetryDelayMs: 2000,

  // Per-job execution budgets (ms) for work forwarded to the offscreen
  // document (LMT-010 / LMT-027). The offscreen document owns the clock and
  // aborts the request at the deadline, so a slow page is actually cancelled
  // instead of merely abandoned; the background service worker only mounts a
  // last-resort guard `timeoutGuardGraceMs` later. Resolution lives in
  // `timeouts.ts` so the numbers stay unit-testable.
  timeoutShortJobMs: 90_000,
  timeoutLocalTranslateMs: 480_000,
  timeoutApiTranslateMs: 180_000,
  /**
   * Budget added per text region for API translation. A dense page spends one
   * inference round-trip on the answer plus one on the correction, so a flat
   * page budget cut off pages that were still generating.
   */
  timeoutApiTranslatePerBoxMs: 15_000,
  timeoutGeminiTranslateMs: 180_000,
  timeoutInpaintMs: 180_000,
  /** LaMa runs on wasm CPU (~30s+ per 512px tile) - budget per region. */
  timeoutQualityInpaintMs: 300_000,
  timeoutQualityInpaintPerBoxMs: 60_000,
  /** Extra time the background waits past the offscreen deadline. */
  timeoutGuardGraceMs: 5_000,

  detectionMinConfidence: 0.5,
  skipBboxRefining: false,
  autoTranslate: false,
  autoTranslateConcurrency: 1,
  rtdetrModelRepo: env.rtdetrModelRepo,
  comicTextDetectorUrl: env.comicTextDetectorUrl,

  // Inpainting method: "fast" (model-free ladder: fitted mask -> planar fill
  // -> denoise -> Telea, each rung decline-gated) | "quality" (standalone
  // neural pass per region, falling back into Fast where the model declines).
  // Quality runs one of two models: LaMa (default) or AOT-GAN.
  inpaintMethod: "fast",
  inpaintModel: "lama" as InpaintModel,
  alwaysInpaint: false,
  lamaRepo: env.lamaInpaintModelRepo,
  lamaModelPath: "lama-manga-dynamic.onnx" as `${string}.onnx`,
  aotModelRepo: env.aotInpaintModelRepo,
  aotModelFile: "aot.onnx" as `${string}.onnx`,

  ocrEngine: "paddle", // "paddle" | "ppocrv6-manga" (JA-only) | "manga-ocr" (JA-only) | "pororo" (KO-only)
  ocrMinConfidence: 0.7,
  ocrLangGroupMap, // Map source language to language group for model & dictionary selection
  ocrBatchSize: 4,
  ocrRecImgHeight: 48,
  ocrRepo: env.paddleOCRModelRepo,
  mangaOcrRepo: env.mangaOCRModelRepo,
  pororoRepo: env.pororoModelRepo,
  ocrModelPath: (langGroup: string): `${string}.onnx` =>
    `languages/${langGroup}/rec.onnx`,
  ocrDictPath: (langGroup: string) => `languages/${langGroup}/dict.txt`,
  // Script-ID gate: verifies detected regions really hold the selected
  // source script before translating (strict when a CJK source is explicit,
  // additive page-majority under Auto-Detect).
  scriptGate: true,
  gateRepo: env.gateModelRepo,
  gateModelPath: "osd_lstm.onnx" as `${string}.onnx`,
  gateLabelsPath: "osd_labels.json",

  llmTemperature: 0.3,
  /**
   * Local WebLLM vision is hidden and disabled for now (2026-12-01). The key
   * is preserved for a future re-enable; `LOCAL_VISION_ENABLED` overrides it
   * everywhere, so a stored `true` cannot start a crop run.
   */
  llmVision: false,
  minTranslations: 5, // number of translations per series before resetting context

  geminiModels: [
    { id: "gemini-3.8-flash", label: "Gemini 3.8 Flash" },
    { id: "gemini-3.7-flash", label: "Gemini 3.7 Flash" },
    { id: "gemini-3.6-flash", label: "Gemini 3.6 Flash" },
    { id: "gemini-3.5-flash", label: "Gemini 3.5 Flash" },
    { id: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash Lite" },
    { id: "gemini-3.1-flash-lite", label: "Gemini 3.1 Flash Lite" },
  ],
  detectionModels: [
    {
      id: "comic-bubble",
      label: "Comic Bubble Detector (RT-DETR)",
      size: "11.1 MB",
      desc: "Bubble & free text detection (default)",
    },
    {
      id: "comic-text-detector",
      label: "Comic Text Detector & Segmentation",
      size: "94.7 MB",
      desc: "Text boxes + pixel segmentation mask",
    },
  ],
  llmModels: [
    {
      id: "Llama-3.2-1B-Instruct-q4f16_1-MLC",
      label: "Llama-3.2-1B",
      desc: "Small — fastest, lightweight dialogue translation.",
      vram: "~880 MB",
      weightMb: 672,
      engine: "webllm",
      browsers: ["chrome"],
    },
    // Retained for future re-enablement if upstream WebLLM fixes Gemma 3 sliding-window attention correctness:
    // {
    //   id: "gemma3-1b-it-q4f16_1-MLC",
    //   label: "Gemma3-1B",
    //   desc: "Small — fastest, good enough for simple dialogue.",
    //   vram: "~800 MB",
    // },
    {
      id: "Qwen3.5-0.8B-q4f16_1-MLC",
      label: "Qwen3.5-0.8B",
      desc: "Ultra-compact — low memory, quick responses.",
      vram: "~1.6 GB",
      weightMb: 426,
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "gemma-2-2b-jpn-it-q4f16_1-MLC",
      label: "Gemma2-2B-JPN",
      desc: "Japanese-tuned — best small model for JP source pages.",
      vram: "~1.9 GB",
      weightMb: 1424,
      requiresFeature: "shader-f16",
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "Qwen3.5-2B-q4f16_1-MLC",
      label: "Qwen3.5-2B",
      desc: "Balanced — speed and quality for most manga.",
      vram: "~2.3 GB",
      weightMb: 1032,
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "Hermes-3-Llama-3.2-3B-q4f16_1-MLC",
      label: "Hermes-3-3B",
      desc: "Balanced — steadiest structured output at 3B.",
      vram: "~2.3 GB",
      weightMb: 1733,
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "Qwen3.5-4B-q4f16_1-MLC",
      label: "Qwen3.5-4B",
      desc: "Good — better reasoning for more complex manga.",
      vram: "~3.9 GB",
      weightMb: 2280,
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "Phi-4-mini-instruct-q4f16_1-MLC",
      label: "Phi-4-mini",
      desc: "Balanced — strong instruction following, larger download.",
      vram: "~3.4 GB",
      weightMb: 2079,
      engine: "webllm",
      browsers: ["chrome"],
    },
    {
      id: "Phi-3.5-vision-instruct-q4f16_1-MLC",
      label: "Phi-3.5-vision",
      desc: "Compact 3.8B model for text translation; image input is unavailable in Local mode.",
      vram: "~4.5 GB",
      weightMb: 2641,
      vision: true,
    },
    {
      id: "Qwen3.5-9B-q4f16_1-MLC",
      label: "Qwen3.5-9B",
      desc: "Best quality — needs a GPU with 8 GB+ VRAM.",
      vram: "~6.4 GB",
      weightMb: 4827,
      engine: "webllm",
      browsers: ["chrome"],
    },
    // ── Firefox-only (wllama / GGUF) ──────────────────────────────────────
    // Kept in the same list so storage ids, cache names and the storage
    // manager stay engine-agnostic; `visibleLlmModels()` hides them on Chrome.
    {
      id: "Qwen3.5-4B-Q3_K_M-GGUF",
      label: "Qwen3.5-4B",
      // Text-only row again while local vision is disabled: the GGUF works as
      // an LLM without its projector, and this is the Firefox build's default.
      desc: "Balanced — speed and quality for most manga.",
      vram: "~2.1 GB",
      weightMb: 2187,
      engine: "wllama",
      browsers: ["firefox"],
      repo: env.ggufModelRepo,
      file: "Qwen3.5-4B-Q3_K_M.gguf",
      bytes: 2293388448,
    },
    {
      id: "Qwen3-VL-2B-Instruct-Q4_K_M-GGUF",
      label: "Qwen3-VL-2B",
      desc: "Vision-first — compact VLM for reading page crops directly.",
      vram: "~2.2 GB",
      weightMb: 1056,
      engine: "wllama",
      browsers: ["firefox"],
      vision: true,
      repo: "unsloth/Qwen3-VL-2B-Instruct-GGUF",
      file: "Qwen3-VL-2B-Instruct-Q4_K_M.gguf",
      bytes: 1107410624,
      mmprojRepo: "unsloth/Qwen3-VL-2B-Instruct-GGUF",
      mmprojFile: "mmproj-F16.gguf",
      mmprojBytes: 819395232,
    },
    {
      id: "tiny-aya-global-q4_k_m-GGUF",
      label: "Tiny Aya Global",
      desc: "Tiny multilingual model — focused on translating text.",
      vram: "~2.0 GB",
      weightMb: 2045,
      engine: "wllama",
      browsers: ["firefox"],
      repo: "CohereLabs/tiny-aya-global-GGUF",
      file: "tiny-aya-global-q4_k_m.gguf",
      bytes: 2143977056,
    },
    {
      id: "tiny-aya-fire-q4_k_m-GGUF",
      label: "Tiny Aya Fire",
      desc: "Tiny Fire model — focused on translating CJK / Asian language.",
      vram: "~2.0 GB",
      weightMb: 2045,
      engine: "wllama",
      browsers: ["firefox"],
      repo: "CohereLabs/tiny-aya-fire-GGUF",
      file: "tiny-aya-fire-q4_k_m.gguf",
      bytes: 2143977056,
    },
  ] satisfies LlmModelDef[],
  // Per-model ChatConfig overrides merged onto each model's downloaded
  // mlc-chat-config.json (via ModelRecord.overrides).
  //
  // The prebuilt WebLLM records ship `context_window_size: 4096`. That is the
  // window Phi-3.5-vision overflowed with two crops, and a 4k floor makes every
  // model truncate a long page earlier than it needs to. Every model below has
  // a native window of at least 8k (Qwen3.5 262k, Llama/Phi 131k), so this is
  // a VRAM trade-off, not a capability one: the KV cache grows with the window.
  // Retained for Gemma 3 if re-enabled in the future:
  // gemma3-1b ships BOTH `context_window_size: 8192` and
  // `sliding_window_size: 512` as positive, and WebLLM rejects that
  // (WindowSizeConfigurationError).
  llmModelOverrides: {
    "Qwen3.5-0.8B-q4f16_1-MLC": { context_window_size: 8192 },
    "gemma-2-2b-jpn-it-q4f16_1-MLC": { context_window_size: 8192 },
    "Qwen3.5-2B-q4f16_1-MLC": { context_window_size: 8192 },
    "Hermes-3-Llama-3.2-3B-q4f16_1-MLC": { context_window_size: 8192 },
    "Qwen3.5-4B-q4f16_1-MLC": { context_window_size: 8192 },
    "Phi-4-mini-instruct-q4f16_1-MLC": { context_window_size: 8192 },
    "Phi-3.5-vision-instruct-q4f16_1-MLC": { context_window_size: 8192 },
    "Qwen3.5-9B-q4f16_1-MLC": { context_window_size: 8192 },
  } as Record<string, ChatOptions>,
  availableLanguages: [
    "Auto-Detect",
    "Indonesian",
    "Spanish",
    "Portuguese",
    "French",
    "Vietnamese",
    "Tagalog",
    "Malay",
    "Thai",
    "German",
    "Italian",
    "Dutch",
    "Polish",
    "Czech",
    "Slovak",
    "Croatian",
    "Bosnian",
    "Serbian",
    "Slovenian",
    "Danish",
    "Norwegian",
    "Swedish",
    "Icelandic",
    "Estonian",
    "Lithuanian",
    "Hungarian",
    "Albanian",
    "Welsh",
    "Irish",
    "Turkish",
    "Afrikaans",
    "Swahili",
    "Uzbek",
    "Latin",
    "Greek",
    ...Object.keys(ocrLangGroupMap),
  ],
  bundleFonts: [
    { id: "system", label: "System", stack: "'Segoe UI', sans-serif" },
    { id: "noto", label: "Noto Sans", stack: "'Noto Sans', sans-serif" },
    { id: "bangers", label: "Bangers", stack: "'Bangers', cursive" },
    { id: "comic", label: "Comic Neue", stack: "'Comic Neue', cursive" },
  ],
};

// ── OCR language-group resolution ─────────────────────────────────────────
// Groups with a dedicated `languages/<group>/rec.onnx` + `dict.txt` on the
// paddleocr-onnx repo (mirrors `monkt/paddleocr-onnx/languages/`).
export const SUPPORTED_LANG_GROUPS = [
  "arabic",
  "chinese",
  "english",
  "eslav",
  "greek",
  "hindi",
  "korean",
  "latin",
  "tamil",
  "telugu",
  "thai",
] as const;

export interface ResolvedLangGroup {
  /** Repo folder under `languages/`, e.g. "thai" or fallback "latin". */
  group: string;
  /** True when `sourceLang` had no direct mapping and fell back to latin. */
  fellBack: boolean;
}

/**
 * Single source of truth for source-language → rec-model group resolution.
 * - "Latin" (capitalised UI label) resolves to "latin" and is not a fallback.
 * - "Auto-Detect" resolves to "latin" **as a placeholder**: the gate has not
 *   spoken yet, so latin is an assumption, not an answer. `fellBack: true`
 *   lets callers log/notice it instead of claiming the page was identified
 * - Direct `ocrLangGroupMap` hits resolve silently.
 * - Anything else falls back to "latin" with `fellBack: true` so callers can
 *   surface which `rec.onnx` was actually used.
 */
export function resolveLangGroup(sourceLang: string): ResolvedLangGroup {
  if (sourceLang === "Latin") {
    return { group: "latin", fellBack: false };
  }
  if (sourceLang === "Auto-Detect") {
    return { group: "latin", fellBack: true };
  }
  const mapped = ocrLangGroupMap[sourceLang];
  if (mapped && (SUPPORTED_LANG_GROUPS as readonly string[]).includes(mapped)) {
    return { group: mapped, fellBack: false };
  }
  if (mapped) {
    console.warn(
      `[ocr] language "${sourceLang}" maps to unknown group "${mapped}", falling back to "latin"`,
    );
    return { group: "latin", fellBack: true };
  }
  return { group: "latin", fellBack: true };
}

/**
 * Normalize stored detection-model ids.
 * - Known ids pass through untouched.
 * - Falsy values fall back to the default detection model.
 */
export function normalizeDetectionModel(id: string | null | undefined): string {
  return id || DefaultConfig.detectionModels[0].id;
}

/** "firefox" for Firefox builds, "chrome" for everything else. */
export function currentBrowser(): "firefox" | "chrome" {
  try {
    const envBrowser = (import.meta.env as Record<string, string | undefined>)
      .BROWSER;
    if (envBrowser === "firefox") return "firefox";
  } catch {
    // import.meta.env unavailable (e.g. self-check scripts) — fall through
  }
  if (
    typeof navigator !== "undefined" &&
    /firefox/i.test(navigator.userAgent ?? "")
  ) {
    return "firefox";
  }
  return "chrome";
}

/**
 * LLM models offered in this build: WebLLM/MLC on Chrome, wllama GGUF on
 * Firefox. FireFox rows are hidden rather than removed so a single
 * `DefaultConfig.llmModels` list still resolves storage ids and cache names on
 * both targets.
 */
export function visibleLlmModels(): LlmModelDef[] {
  const browser = currentBrowser();
  const engine: LlmEngine = browser === "firefox" ? "wllama" : "webllm";
  return (DefaultConfig.llmModels as LlmModelDef[]).filter((m) =>
    (m.browsers ?? [m.engine === "wllama" ? "firefox" : "chrome"]).includes(
      browser,
    ) && (m.engine ?? "webllm") === engine,
  );
}

/** Resolve a stored model id, falling back to this build's default (handles cross-engine stale ids). */
export function llmModelDef(id?: string | null): LlmModelDef {
  const list = requireLlmModels();
  if (id === "Qwen3.5-4B-IQ4_XS-GGUF") {
    const upgraded = list.find((m) => m.id === "Qwen3.5-4B-Q3_K_M-GGUF");
    if (upgraded) return upgraded;
  }
  return list.find((m) => m.id === id) ?? list[0];
}

export function defaultLlmModelId(): string {
  // Skip rows this build cannot actually run (e.g. VLM rows while local
  // vision is disabled), so the first pick is always selectable.
  return normalizeLlmModel(null);
}

/**
 * The model list this build must be able to resolve. Guarantees a non-empty
 * array: `visibleLlmModels()` can only be empty if a caller passed a build with
 * no matching engine rows, which would otherwise crash on `[0]`.
 */
export function requireLlmModels(): LlmModelDef[] {
  const list = visibleLlmModels();
  return list.length > 0 ? list : (DefaultConfig.llmModels as LlmModelDef[]);
}

/**
 * Local vision is hidden and disabled for now (2026-12-13), matching `main`.
 * WebLLM's VLM path was unstable in testing, and wllama's multimodal path is
 * not proven on Firefox for the shipped Qwen VLMs (upstream tests cover other,
 * smaller models). API `serverVision` and Gemini image translation are
 * unaffected. The implementation (`translateLocalVision()`, crop batching,
 * merge) is kept intact so re-enabling only means flipping this flag and
 * restoring the checkbox; `sync:llm-vision` keeps its persisted value.
 */
export const LOCAL_VISION_ENABLED = false;

/**
 * True when this build can run image input for the given model right now.
 * While `LOCAL_VISION_ENABLED` is off this is false for every local engine, so
 * stored VLM ids fall back and a stale `sync:llm-vision` cannot start a crop
 * run. When re-enabled, wllama rows additionally need the Firefox build and a
 * multimodal projector file declared on the row.
 */
export function localVisionAvailable(id: string | null | undefined): boolean {
  if (!LOCAL_VISION_ENABLED) return false;
  const def = (DefaultConfig.llmModels as LlmModelDef[]).find(
    (m) => m.id === id,
  );
  if (!def || def.vision !== true) return false;
  if ((def.engine ?? "webllm") === "wllama") {
    return (
      currentBrowser() === "firefox" &&
      !!def.repo &&
      !!def.file &&
      !!def.mmprojFile
    );
  }
  return true;
}

/**
 * Normalize stored LLM model ids.
 * - Known selectable ids pass through untouched.
 * - Falsy, unknown, or deprecated ids fall back to the default LLM model.
 * - A VLM id is selectable only when this build can actually run its vision
 *   path (`localVisionAvailable()`), so a stored VLM id from a pre-disable
 *   profile cannot masquerade as an active vision model.
 */
export function normalizeLlmModel(id: string | null | undefined): string {
  const selectable = requireLlmModels();
  const canSelect = (m: LlmModelDef) =>
    m.vision !== true || localVisionAvailable(m.id);
  if (id && selectable.some((m) => m.id === id && canSelect(m))) {
    return id;
  }
  return (selectable.find(canSelect) ?? selectable[0]).id;
}

/** True only for the known models whose upstream `model_type` is a VLM. */
export function modelSupportsVision(id: string | null | undefined): boolean {
  return DefaultConfig.llmModels.some((m) => m.id === id && m.vision === true);
}
