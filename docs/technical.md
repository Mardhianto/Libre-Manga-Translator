# LMT Technical Reference

Developer-facing details for Libre Manga Translator: models, settings, pipeline internals, project layout, and checks. The user-facing overview lives in [`README.md`](../README.md).

## Contents

- [LMT Technical Reference](#lmt-technical-reference)
  - [Contents](#contents)
  - [Tech Stack](#tech-stack)
  - [Pipeline](#pipeline)
    - [Stage coverage per mode](#stage-coverage-per-mode)
  - [Local LLM backends](#local-llm-backends)
  - [Model Vision Input](#model-vision-input)
  - [Detection Models](#detection-models)
  - [Detection Settings](#detection-settings)
  - [OCR Engines](#ocr-engines)
  - [Inpainting: Fast Ladder \& Quality Mode](#inpainting-fast-ladder--quality-mode)
    - [1. Fast Mode (The Model-Free Engine Ladder, Default)](#1-fast-mode-the-model-free-engine-ladder-default)
    - [2. Quality Mode (Standalone Neural Redraw: LaMa or AOT-GAN, Opt-In)](#2-quality-mode-standalone-neural-redraw-lama-or-aot-gan-opt-in)
    - [Quality Metric \& Rollback](#quality-metric--rollback)
    - [Multi-Layer Canvas Editor \& Incremental Patches](#multi-layer-canvas-editor--incremental-patches)
  - [Script Gate](#script-gate)
  - [Model Storage \& Cache Management](#model-storage--cache-management)
  - [Security Hardening](#security-hardening)
  - [Auto-Translate Engine](#auto-translate-engine)
  - [Page Cache \& Fingerprinting](#page-cache--fingerprinting)
  - [Request Retry \& Backoff Architecture](#request-retry--backoff-architecture)
  - [GPU Controls](#gpu-controls)
    - [What runs on GPU](#what-runs-on-gpu)
  - [Environment Overrides](#environment-overrides)
  - [Project Structure](#project-structure)
  - [Debug Logging \& Sensitive Data](#debug-logging--sensitive-data)
  - [Checks](#checks)
  - [Model \& Runtime Licenses](#model--runtime-licenses)
    - [Runtime libraries and bundled assets](#runtime-libraries-and-bundled-assets)

## Tech Stack

| Layer | Technology |
|---|---|
| Extension framework | [WXT](https://wxt.dev) |
| UI | [Svelte 5](https://svelte.dev) with runes |
| Language | TypeScript |
| Styling | Tailwind CSS |
| Bubble / text detection | RT-DETR ONNX + ComicTextDetector ONNX via ONNX Runtime Web (`onnxruntime-web`) |
| Script gate | OSD script-identification LSTM (~3.7 MB, ONNX Runtime Web) + Unicode-block text verification |
| On-device OCR | PaddleOCR ONNX (`~90 MB` Latin + Chinese/Japanese packs, multilingual default), PP-OCRv6 Manga ONNX (`~21 MB`, Japanese-only manga fine-tune), Manga-OCR ONNX (`~460 MB`, Japanese flagship), or Pororo OCR ONNX (`~74 MB`, Korean specialist) |
| Inpainting | Fast model-free engine ladder (Rung 0: Planar fill, Rung 1: Bilateral denoise, Rung 2: Telea) + independent Quality mode (standalone neural redraw: LaMa `~207 MB` or AOT-GAN `~22 MB`, with Fast ladder fallback) |
| Local translation | Chrome: [WebLLM](https://webllm.mlc.ai/) (Llama-3.2-1B / Qwen3.5-0.8B / Gemma2-2B-JPN / Qwen3.5-2B / Hermes-3-3B / Qwen3.5-4B / Phi-4-mini / Qwen3.5-9B) - Firefox: [wllama](https://github.com/ngxson/wllama) (Qwen3.5-4B / Qwen3-VL-2B / Tiny Aya Global / Tiny Aya Fire GGUF) |
| Model vision translation | API Mode (opt-in); Firefox Local wllama (opt-in, mmproj); WebLLM vision retained but gated off — see [Model Vision Input](#model-vision-input) |
| Cloud translation | Gemini API via REST (always image-based, unchanged) |
| API Mode backends | Ollama (native `/api/chat` with dynamic `num_ctx`), LM Studio (`/v1`), OpenAI-compatible; vision images via OpenAI-compatible `image_url` parts (opt-in) |
| Storage | WXT storage (wraps chrome.storage); model weights in browser cache (see below) |
| Build | Bun + WXT |
| License (program) | AGPL-3.0-or-later (see `LICENSE`; weights on-demand per upstream license) |
| Telemetry | None (100% offline-first, zero tracking) |

Runtime dependencies are minimal by design (`package.json`): `@mlc-ai/web-llm` (Chrome builds only — excluded from Firefox via build-time `import.meta.env.FIREFOX` branches), `@wllama/wllama` (Firefox builds only), `onnxruntime-web`, `lucide-svelte`. No OpenCV.js / no WASM inpainting dependency — the ladder is pure TypeScript plus optional ONNX LaMa / AOT-GAN.

## Pipeline

```mermaid
graph TD
    Img[Manga Page] --> Detect

    subgraph offscreen ["Offscreen Document (isolated inference thread)"]
        Detect["Detection (RT-DETR / ComicText)
ONNX Runtime Web"]
        Detect --> Boxes["Bounding Boxes
(merged, speckle dropped)"]
    end

    Boxes --> Refine[Review and Adjust Boxes in Editor]
    Refine --> Annotate["Number Each Bubble
right-to-left reading order"]
    Annotate --> Mode{Translation Mode?}

    Mode -->|Gemini| CloudImg[Annotated Image]
    CloudImg --> Gemini["Gemini API
OCR + Translation in one call"]
    Gemini --> Text

    Mode -->|Local| OCR["Script gate: pixels + text, then
OCR engine on-device (Paddle / PP-OCRv6 Manga / Manga-OCR, CPU/WASM)"]
    Mode -->|API| OCR

    OCR --> Vision{API Vision Mode?}
    Vision -->|yes| VisionAPI["Vision: per-box crops (6/req),
model returns sourceTexts — OCR + gate skipped"]
    Vision -->|no| Raw[Raw Text per Bubble]
    Raw --> Ctx["Series Context
title + summary + dictionary
+ last 5 translations"]
    Ctx --> LLM{LLM Backend?}
    VisionAPI --> LLM

    LLM -->|Local| WebLLM["WebLLM - Llama-3.2-1B / Qwen3.5 / Gemma2-JPN
GPU accelerated where WebLLM supports it"]
    LLM -->|API| Server["Self-Hosted Server
Ollama / LM Studio / OpenAI-compatible"]

    WebLLM --> Text[Translated Text per Bubble]
    Server --> Text

    Text --> Inpaint["Inpaint Fast or Quality: fitted mask, lightest
engine that passes quality (Quality runs the selected neural model — LaMa or AOT-GAN — first)"]
    Inpaint --> Paint["Repaint with Translated Text
custom font + auto-fit sizing"]
    Paint --> Result[Translated Page]
```

```
detect (RT-DETR / ComicTextDetector) → refine regions (merge/size)
  → script gate + OCR (PaddleOCR / Manga-OCR) → translate
  → inpaint (auto ladder + optional LaMa / AOT-GAN) → paint
```

Mode determines the translate step:

- **Local** (stored id `webgpu`) → `textRecognise()` → local LLM (Chrome: `translateLocal()` via WebLLM MLC; Firefox: `translateWithWllama()` via wllama GGUF — see [Local LLM backends](#local-llm-backends)). With **Enable Vision Mode** on a vision-capable Firefox wllama model, OCR and the gate are skipped and page crops go to `translateWithWllamaVision()` instead; WebLLM's local vision remains gated off (`LOCAL_VISION_ENABLED = false`) — see [Model Vision Input](#model-vision-input).
- **api** → `textRecognise()` → `translateWithServer()` (HTTP to external server)
- **api vision** (API + `local:server-vision`) → `translateWithServerVision()` (per-box crops over HTTP, OCR + gate skipped)
- **gemini** → `translateWithGemini()` (the whole page image — numbered boxes drawn over it, downscaled to ≤1024 px, JPEG q0.75 — to Google; no OCR and no gate)

`"webgpu"` is a persisted storage value, not a display string: `DefaultConfig.modes` in `src/lib/configs.ts` carries `id: "webgpu", label: "Local"`, and every UI surface reads the label. Renaming the id would strand existing installs' settings, so the id stays and only the label changed. The name never claimed that every stage uses the GPU — see [What runs on GPU](#what-runs-on-gpu).

### Stage coverage per mode

The branch is in `src/lib/inference.ts` (the offscreen entry is a thin listener). Detection, inpainting and typesetting are shared; the gate and OCR are not, and Gemini skips box review whenever boxes were found (`src/lib/components/Overlay.svelte`):

| Stage | Local | API | Gemini |
|---|---|---|---|
| Bubble detection (RT-DETR / CTD) | runs | runs | runs |
| Interactive box review | runs unless *Skip bbox refining* / *Auto-translate* | runs unless *Skip bbox refining* / *Auto-translate* | **skipped** when boxes were found (opens only on zero detections); *Refine Boxes* reopens it |
| Script gate | runs (**skipped in Local wllama vision mode**) | runs (**skipped in API vision mode**) | **does not run** |
| OCR (`textRecognise()`) | runs (**skipped in Local wllama vision mode**) | runs (**skipped in API vision mode**) | **does not run** |
| Translation | `translateLocal()` (WebLLM Chrome / wllama text Firefox) / `translateWithWllamaVision()` (Firefox wllama vision; WebLLM vision gated off) | `translateWithServer()` (text only) / `translateWithServerVision()` (vision mode) | `translateWithGemini()` (page image) |
| Source text the renderer sees | OCR output / wllama model's `sourceTexts` transcripts (Local vision) | OCR output / model's `sourceTexts` transcripts (vision mode) | Gemini's own transcript |
| SFX / non-speech protection | gate + box review | gate + box review / none on the first request (vision mode returns `""` for crops with no readable text) | **none on the first request**; delete SFX boxes via *Refine Boxes*, then re-translate |
| Inpaint / typeset | runs | runs | runs |

Consequences the UI must state rather than imply: Gemini's Debug Panel reports the gate as `off` because nothing gated; in API or Local vision mode the Debug Panel reports the gate as `off` as well and shows the batch size in **visionBatches** (6 API, 1 Firefox wllama); **Vision › OCR** settings (engine, min confidence, language gate) do not apply in any vision mode; and a Gemini or vision-mode page has no sound-effect protection on its first request — every detected box is numbered/read by the model, so SFX boxes must be removed via *Refine Boxes* and the page re-translated. Local text mode always runs the gate and OCR.

## Model Vision Input

Three paths can read images instead of OCR text. Gemini is unchanged and always image-based (the whole page). API vision is user-declared per backend. Local vision is opt-in on the Firefox **wllama** engine, where a vision-capable GGUF is loaded together with its multimodal projector (`mmproj`). The Local **WebLLM** vision path (Phi-3.5-vision) is retained but gated off: `LOCAL_VISION_ENABLED = false` in `src/lib/configs.ts` keeps WebLLM VLM rows unselectable and makes `translateLocalVision()` throw if called directly. wllama rows are governed by `localVisionAvailable()` instead, so the same build can run Firefox local vision while WebLLM vision stays disabled.

- **API vision** — user-declared only: the **Enable Vision Mode** checkbox in the API panel (`local:server-vision`; DefaultConfig field `serverVision`), off by default — "Sends bubble crops to your server instead of OCR text"; there is no model metadata for arbitrary servers, so LMT never turns it on.
- **Local vision (Firefox wllama)** — the setup wizard and Settings expose **Enable Vision Mode** (`sync:llm-vision`) only while the selected model declares `vision: true` and `localVisionAvailable(id)` is true. Two rows qualify: Qwen3.5-4B (text and vision from the same weights) and Qwen3-VL-2B. The mmproj is downloaded only when the box is checked, so text-only users never pay the extra download; both GGUF files live in the same CacheStorage bucket keyed by repo. `ensureWllama(..., vision)` loads `[modelBlob, mmprojBlob]`, verifies `getLoadedContextInfo().has_image_input`, and unloads/reloads when switching between text and vision runs so no stale projector is reused.
- **Local vision (WebLLM, gated off)** — `sync:llm-vision` is still persisted but WebLLM cannot consume it: VLM rows are hidden from the model list, stored VLM ids normalize back to a text model, and the old stale-model guard (`Selected Local model cannot read images…`) remains in the unreachable branch.

When vision is on for a page: detection runs unchanged → OCR and the script gate are skipped → each detected box is cropped from the page image and batched → the model reads the text in each crop and returns translations plus its own transcripts → `mergeVisionResults()` (`src/lib/vision/merge.ts`) reassembles results in bbox order → inpaint → typeset with the model's transcripts as `sourceTexts`. Nothing annotated and no whole page is ever sent.

| | API vision | Local wllama vision |
|---|---|---|
| Batch | 6 crops per request | 1 crop per request |
| Crop max edge | 768 px | 512 px |
| Padding / JPEG | 0.06 / q0.85 | 0.06 / q0.85 |
| Transport | OpenAI/LM Studio data URLs; Ollama native gets raw base64 | wllama `{ type: "image", data: ArrayBuffer }` parts |

The WebLLM implementation remains for a future re-enable: 1 crop per request, 512 px max edge, `{ type: "image_url", image_url: { url } }` parts. A WebLLM crop is not cheap — Phi-3.5-vision expands an image into HD tiles (`cropH * 12 * (cropW * 12 + 1)` tokens), so one 512 px crop costs ~1.8–2.5k prompt tokens; the local models keep an `llmModelOverrides` floor of `context_window_size: 8192` (the prebuilt records ship 4096, which two crops plus the prompt overflowed at 4424). wllama runs the GGUF's own chat template, so no context override is needed.

Invalid or zero-area crops emit a 48×48 blank white JPEG instead of an empty URL (documented deviation). Prompts are `buildVisionTranslationPrompts()` (`src/lib/prompts.ts`, `PROMPT_VERSION = 2`); the model returns a `sourceTexts` transcript per box, validated by `validateTranslationResult()` as `sourceTexts`.

Shared response contract (API and wllama): `ocrFailures` is omitted from content, `gateSkip` is `null[]`, the gate is `{ mode: "off", checked: 0, skipped: 0, unavailable: false }`, `timing` has only `translate`; `sourceTexts` are the model's transcripts. A stale-model guard in the offscreen handler returns `Selected Local model cannot read images…` if the stored model no longer satisfies `localVisionAvailable()` when a vision message arrives.

Failure policy: one correction retry per batch; a batch still failing fails the whole page; a partial page is never cached. The vision cache fingerprint is `local:server-vision` (API) or the selected model id (Local wllama). Local text mode contributes `""`, so enabling or disabling vision — or switching VLM — invalidates cached pages. API backends returning 400/422 for image-bearing requests append the hint ` — is the selected model vision-capable?` to the error.

Debug: the Debug Panel shows **visionBatches** (6 API, 1 Local) for vision runs; Gemini debug shows `vision: true` (its page image is always sent). Local wllama vision runs report `vision: true`; Local text runs report `vision: false`.

Deviation (noted): OCR/gate engines never load in vision mode, so the optional `releaseOcrEngines()` / `releaseGate()` mitigation stays with the text path.

## Local LLM backends

WebGPU mode runs fully on-device. The engine is per-browser (Firefox-only swap — Chrome keeps MLC weights, so existing Chrome users never re-download):

| Build | Engine | Models | Weights | Backend code |
|---|---|---|---|---|
| Chrome | WebLLM (`@mlc-ai/web-llm`) | Llama-3.2-1B / Qwen3.5-0.8B / Gemma2-2B-JPN / Qwen3.5-2B / Hermes-3-3B / Qwen3.5-4B / Phi-4-mini / Qwen3.5-9B `q4f16_1-MLC` | 0.4–4.8 GB via WebLLM cache | `src/lib/webllm.ts` |
| Firefox | wllama (`@wllama/wllama`, MIT) | Qwen3.5-4B `Q3_K_M` / Qwen3-VL-2B `Q4_K_M` / Tiny Aya Global `q4_k_m` / Tiny Aya Fire `q4_k_m` GGUF | ~2.1 / ~1.0 / ~2.0 / ~2.0 GB (`unsloth/Qwen3.5-4B-GGUF` via env `WXT_GGUF_MODEL_REPO`, `unsloth/Qwen3-VL-2B-Instruct-GGUF`, `CohereLabs/tiny-aya-*`) via shared CacheStorage | `src/lib/wllama.ts` |

Selection: `llmModelDef()` / `visibleLlmModels()` in `src/lib/configs.ts` (stored `sync:llm-model` ids resolve with cross-engine fallback); the shared handlers route in `translateLocalRouted` / `makeSiteRuleLocalRouted` (`src/lib/inference.ts`, executed in the offscreen document on Chrome and in `offscreen.html` inside a hidden background-page iframe on Firefox). Both backends serve the same `TranslateResult` shape with the same `response_format` JSON-schema contract (`json_schema` on wllama, `json_object` fallback, then unconstrained + `parseLlmJson`), validated by `validateTranslationResult`; Qwen thinking mode is disabled via `chat_template_kwargs` when the template supports it. Vision-capable wllama rows expose a mmproj (`mmprojRepo` / `mmprojFile` / `mmprojBytes`) and route to `translateWithWllamaVision()` when **Enable Vision Mode** is on; the model picker shows the projector size separately and only downloads it when vision is requested. GGUF download/delete flows through the existing model-cache plumbing (`fetchAndCacheWithProgress`, `local:cached-llms`, Model Storage UI), so no new storage keys were needed. Per-request token stats (`LlmPerf`) and WebGPU-fallback reasons surface in the debug log.

Chunk budget (Firefox AMO allows max ~2 MB per `.js`): `wxt.config.ts` forces terser and isolates `onnxruntime-web` / `@mlc-ai/web-llm` / `@wllama/wllama` into `ort-*` / `webllm-*` / `wllama-*` chunks via the `lmt-vendor-chunk-guard` plugin (a static `manualChunks` would break WXT's single-file background/content builds, so the plugin drops it when `inlineDynamicImports` is set). Both LLM vendors are dynamic-only at their use sites (`lib/webllm.ts`, `lib/wllama.ts`, setup page, inference cache handlers) so they ship as lazy async chunks. Each LLM-vendor import additionally sits behind a build-time `import.meta.env.FIREFOX` branch: dead-branch elimination ships web-llm **only** in Chrome builds and wllama (+8.4 MB `.wasm` asset, not `.js`) **only** in Firefox builds. The background entry stays lean by construction: it never statically imports `lib/inference.ts` (that would inline ORT + the whole pipeline into single-file `background.js`) — Firefox runs inference in `offscreen.html` inside a hidden background-page iframe sharing the pages build's split chunks (`background/utils.ts` `ensureFirefoxInferencePage`). Result: `firefox-mv2` has no `webllm-*` chunk and every `.js` stays under the limit (guard: `bun scripts/check-bundle-size.ts .output/firefox-mv2`). wllama's worker runs from a bundled blob URL (`worker-src 'self' blob:` CSP on Firefox builds only — Chrome keeps the strict Web Store policy).

Shared prompts live in `src/lib/prompts.ts` (`buildTranslationPrompts`, `buildSiteRulePrompts`), used by both `webllm.ts` and `server/main.ts`. The offscreen document (`src/entrypoints/offscreen/main.ts`) switches on `currentMode` and serves `OFFSCREEN_*` handlers (WebGPU probe, model prefetch, inpainting). Background (`src/entrypoints/background/index.ts`) forwards messages and handles `TEST_BACKEND`, resumable downloads (`DOWNLOAD_START` / `DOWNLOAD_PAUSE` / `DOWNLOAD_DISCARD`, live `MODEL_DOWNLOAD_PROGRESS` to extension pages plus content-script tabs, real `GET_ACTIVE_DOWNLOADS`), `GET_MODEL_STATUSES`, `GPU_STATE_CHANGED` / `CHECK_WEBGPU_SUPPORT`, and `PROXY_IMAGE` (SSRF-gated, see below). Legacy `PREFETCH_MODEL` / `START_MODEL_DOWNLOAD` remain as fire-and-forget cache warmers.

Content entry (`src/entrypoints/content/index.ts`) mounts the overlay, the sidebar (floating cog), and the hover floating trigger (`FloatingTrigger.svelte`, isolated ShadowRoot). Translation status is deduped through `src/entrypoints/content/translation-registry.ts` so hover, auto-translate, and popup actions never double-translate the same image.

Detection never sends an image anywhere. Detection and OCR run in a dedicated offscreen document, keeping inference off the page thread and away from the popup UI.

## Detection Models

Two selectable detectors. Switch in **Vision › Detection › Model Selection** via the shared `ModelSelect` component (options from `DefaultConfig.detectionModels` in `src/lib/configs.ts`; per-model `Cached` badge plus a single Download ⇄ Pause / Resume toggle with streaming progress — uncached rows cannot be selected).

| Model | Size | License | Notes |
|---|---|---|---|
| Comic Bubble Detector (RT-DETR-v2, default) | 11.1 MB | Apache-2.0 | `ogkalu/comic-text-and-bubble-detector`. Detects `bubble`, `text_bubble`, `text_free`. Good at bubbles and free-floating text. |
| Comic Text Detector & Segmentation | 94.7 MB | GPL-3.0 | `comictextdetector.pt.onnx` (dmMaze via manga-image-translator beta-0.3). Returns text boxes plus a per-pixel segmentation mask (`[1, 1, 1024, 1024]`) upsampled to page resolution; `buildSegmentationSeed` seeds `fitMask()` directly from the mask, falling back to `buildInkSeed` when absent. |

Unknown model ids throw `UNKNOWN_DETECTION_MODEL_MESSAGE` with setup-wizard directions.

**Weights:**

- RT-DETR: [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)
- ComicTextDetector: [dmMaze/comic-text-detector](https://github.com/dmMaze/comic-text-detector) (downloaded on-demand to local browser cache, never bundled)

Inference wrappers: `src/lib/detections/main.ts` (router), `src/lib/detections/rtdetr.ts`, `src/lib/detections/comictext.ts`, `src/lib/detections/segmentation.ts`, `src/lib/detections/boxes.ts` (`refineDetections`: deterministic `(y,x,h,w)` sort, centre-in-box merge, speckle drop, growth tiers, overlap merge).

## Detection Settings

| Setting | Default | Notes |
|---|---|---|
| Model | Comic Bubble Detector (RT-DETR) | RT-DETR default; Comic Text Detector when you want pixel-mask seeding. |
| Min Confidence | 0.5 | Lower catches more bubbles but increases false positives. |
| Model Updates | Manual | Per-model Auto-Update toggle removed post-rework; use **System › Model Storage** update checker (`CHECK_MODEL_UPDATES` / `UPDATE_CACHED_MODEL`). |

Storage key prefix: `sync:detection-*`. Cache keys include the resolved page index plus a `quickHash` of the image source so re-translations of the same page hit the cache reliably (`resolveImagePageIndex` in `src/entrypoints/content/utils.ts`).

## OCR Engines

Selectable in **Vision › Text Recognition (OCR) › OCR Engine** (`src/lib/components/settings/OcrSettings.svelte`, `ModelSelect`). Coordinator: `src/lib/ocr/main.ts`; backends implement `OcrEngine` (`src/lib/ocr/types.ts`): `src/lib/ocr/paddle.ts`, `src/lib/ocr/manga-ocr.ts`.

In-tree runtime: line preprocessing, polarity normalization, CTC decoding, and dictionary matching run in native JS (`src/lib/ocr/paddle.ts`, `src/lib/ocr/utils.ts`); tensor math stays on ONNX Runtime Web (WASM, with WebGPU gating via `src/lib/hardware.ts`). Zero `eval` / `new Function` in `src/lib/ocr/**` — MV3 CSP is `script-src 'self' 'wasm-unsafe-eval'` only (`wxt.config.ts`). Third-party web PaddleOCR packages were audited and rejected (see `scripts/ocr-runtime-audit.ts`, `bun run check:ocr-audit`).

| Engine | Size | Best for |
|---|---|---|
| PaddleOCR (default) | `~90 MB` (Latin + Chinese/Japanese packs ship at setup) | Fast multilingual generalist. Per-language-group `rec.onnx` + `dict.txt` under `languages/<group>/`, resolved per page by `resolveLangGroup()` (`src/lib/configs.ts`) or the script gate's page majority under Auto-Detect; 9 more packs download on first use. |
| PP-OCRv6 Manga | `~21 MB` | Japanese-only manga fine-tune ([fumetodev/PP-OCRv6_small_rec_manga_ONNX](https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX)) — a little bit limited but smaller size. Same CTC contract as PaddleOCR (48px height, stock ppocrv6 dict + space + blank), fixed file + bundled `public/dicts/ppocrv6_dict.txt` (refresh via `bun run extract-dict`). Limits (per model card): Japanese only; furigana is not suppressed — drop ruby lines before recognition; rare kanji outside the manga distribution and the ♥ glyph are the most common residual errors. |
| Manga-OCR | `~460 MB` | Flagship model for Japanese text & vertical writing (ViT encoder + BERT decoder, 6144 vocab). Handles vertical text and stylized lettering that PaddleOCR drops or misreads. One-time large download. |
| Pororo OCR | `~74 MB` | Korean specialist engine ([ogkalu/pororo](https://huggingface.co/ogkalu/pororo)) utilizing Kakao Brain's TPS-VGG-BiLSTM-CTC architecture with 2,589 class vocabulary (`ocr-opt.txt`). Preprocessing resizes lines to 64px height up to 640px width with edge pixel replication padding, running in WASM CPU. |

Related settings:

| Setting | Default | Notes |
|---|---|---|
| Min Confidence | 0.7 | Lower reads more text but admits background noise. Retry pass runs at `0.7×` on failed crops. Single characters (`length === 1`) demand `≥ max(minConfidence, 0.75)` to suppress noise hallucinations. |
| Language Gate | On | See [Script Gate](#script-gate). |
| Model Updates | Manual | Per-model Auto-Update toggle removed post-rework; use **System › Model Storage** update checker. |

Preprocessing per region (`src/lib/ocr/utils.ts`, `src/lib/ocr/main.ts`): polarity normalization → contrast boost → padding. Orientation classification uses stroke-density projection profiles and pulse evidence (`classifyBoxOrientation`, `shouldRotateOcrCrop`) rather than bounding-box aspect ratio alone to distinguish vertical columns from horizontal lines on square or wide bubbles. Line drops and OCR failures are tracked in `ocrFailures` (`src/lib/ocr/accounting.ts`) and surfaced with retry controls in the overlay; unclean results with OCR failures or untranslated boxes are excluded from series context and disk cache via `isCleanResult`. OCR runs at `recImgHeight: 48`, batch size 4 (`src/lib/configs.ts`). The PaddleOCR session is keyed `repo:file` so per-group packs swap and fixed-file engines keep their session; swaps log `[ocr] swapping/loading rec model`.

Current state: per-language packs ship/fetch automatically (Latin + Chinese/Japanese in onboarding, the rest on first use, overlay names the pack while downloading). Remaining OCR work is recognition quality on Chinese/Korean layouts (manhua / manhwa / webtoon).

## Inpainting: Fast Ladder & Quality Mode

Source: `src/lib/inpaint/` (`types.ts`, `models.ts`, `patch-plan.ts`, `mask.ts`, `ring.ts`, `fit.ts`, `fill.ts`, `denoise.ts`, `telea.ts`, `lama.ts`, `aot.ts`, `ladder.ts`, `quality.ts`, `constants.ts`). Pure TypeScript, no runtime canvas/WASM dependencies. Self-check: `bun run check:inpaint` (`scripts/inpaint-selfcheck.ts`).

LMT provides two independently selectable inpainting pipelines via `sync:inpaint-method`:

### 1. Fast Mode (The Model-Free Engine Ladder, Default)
`inpaintImageAuto` operates without any external neural weights, executing 100% on CPU with zero network downloads. It fits a tight text-shaped mask per region (`buildInkSeed`, or `buildSegmentationSeed` when a Comic Text Detector mask exists) and evaluates rungs in ascending order, stopping at the lightest rung that passes the decline metric:

| Rung | Engine | Characteristics & When It Wins |
|---|---|---|
| 0 | Planar fill | Samples the paper annulus around the text (`measureRing`, least-squares 2D plane fit). Instant clean for flat paper or uniform tones. |
| 1 | Bilateral denoise | 5×5 bilateral filter with range σ scaled to page noise floor. Smoothes grain and JPEG compression artifacts while preserving edges. |
| 2 | Telea fast-marching | Localized fast-marching pixel reconstruction. Pure TypeScript/canvas implementation (MV3 CSP safe, zero `eval`). Wins on gradients and complex backgrounds where fill/denoise decline. |

### 2. Quality Mode (Standalone Neural Redraw: LaMa or AOT-GAN, Opt-In)
`inpaintImageQuality` is **completely decoupled from the Fast ladder** and selected independently in **Render › Inpainting** (`sync:inpaint-method = "quality"` plus `sync:inpaint-model = "lama" | "aot"`). Both models share the cluster planner in `patch-plan.ts`, so they receive identical geometry and report model-agnostic provenance; only one Quality session is held at a time (choosing one releases the other).
- **Deep-Learning Models:** Two opt-in ONNX artifacts, each downloaded on demand from the model registry in `src/lib/inpaint/models.ts`:
  - **LaMa** — `lama-manga-dynamic.onnx` (~207 MB download, ~500 MB RAM). Forced onto WASM CPU by the GPU denylist (FFC complex-`Add` has no JSEP kernel). Best for detailed art.
  - **AOT-GAN** — `aot.onnx` (23,068,213 bytes ≈ 22 MB, MIT). Manga-tuned and much smaller/faster. Not GPU-denylisted; it runs WebGPU-first and rebuilds the session on WASM once if a WebGPU `run()` throws.
- **Patch Planning (shared):** Each box is padded by 24px (`INPAINT_PATCH_PAD`), boxes whose padded rects touch (gaps up to 48px) merge into one cluster, and each cluster becomes one native-resolution patch snapped up to a 64px multiple (`INPAINT_PATCH_BUCKET`). The model's mask is the box rects plus a 4px stroke (`INPAINT_MASK_STROKE_WIDTH`), not the fitted ink mask the Fast ladder uses.
- **AOT Size & Tensor Contract:** AOT pads to 64px buckets with a 128px floor (`AOT_MIN_MODEL_DIM`) and caps the longer axis at 1024px (`AOT_MAX_MODEL_DIM`), so every inference axis is a multiple of 8 (`AOT_PAD_MOD`). Input is RGB in NCHW `[-1,1]` with hole pixels zeroed *after* normalization, plus a binarized 0/1 mask; output is decoded as `(v + 1) × 127.5`. Only masked pixels inside the original crop are composited, so unmasked content is preserved exactly.
- **Target Use Case:** Complex screentones, halftones, cross-hatching, and textured artwork behind text where procedural algorithms leave blur or texture seams.
- **Fallback continues on the painted page:** The selected model composites each finished patch straight onto the page canvas, then the Fast ladder cleans only the boxes the model did not paint (`patch.uncovered`). The page is opened without a pixel copy and the fallback reads the canvas once, **after** the model, so finished patches are never re-derived or thrown away and no full-page copy is held while the model runs. Fully covered → no Fast pass and no readback at all. A patch is written only after its run succeeds, so a failed or aborted model leaves those boxes' original pixels for the ladder. A merged cluster smaller than `INPAINT_MIN_PATCH_DIM` (`patch-plan.ts`, 8px) in either dimension is skipped as `"skipped-size"` and handed to the ladder rather than silently dropped from the region list. After the first failed patch the remaining clusters are not attempted (`"not-attempted"`) and also go to the ladder.
- **Region accounting:** `mergeQualityRegions()` (`src/lib/inpaint/ladder.ts`) emits exactly one bbox-order record per box and throws `ladder[quality]: region N has no owner` if a box ends up with neither a painted cluster nor a Fast record — the same failure class `assertRegionCoverage()` guards on the Fast path.
- **Missing-Weights Guard:** `OFFSCREEN_INPAINT_IMAGE` probes the selected model's cache (`repo` + `path`) before touching the model. Absent weights skip the neural pass entirely (no silent re-download, no error): the request runs the Fast ladder and `sync:inpaint-method` flips back to `"fast"` automatically, while `sync:inpaint-model` keeps the user's choice for the next attempt.

### Quality Metric & Rollback
Every **Fast** attempt — on the Fast path and in the Quality fallback — is validated against a single decline metric (`quality.ts`). Model patches are not scored: a patch the selected model produced ships as painted, and only the clusters it did not paint fall back to the ladder.
- Post-edit interior edge-energy `> 2×` the 32px surrounding context, or tone distribution outside p5–p95 of the paper background triggers an automatic rollback.
- If a rung declines, the region climbs to the next one. If all rungs decline, the region is left completely untouched with original pixels preserved and marked with an inpainting-declined badge.
- **Always Inpaint Override:** When `sync:always-inpaint` is enabled (toggle in popup and **Render › Inpainting**), decline rollbacks are bypassed. Text areas are always cleaned using the best passing or final available rung rather than leaving raw source pixels behind.

### Multi-Layer Canvas Editor & Incremental Patches
Post-translation editing operates across three visual layers: **Raw Scan** (original scan), **Cleaned Scan** (inpainted background), and **Result Scan** (typeset translation):
- **Cleaned Scan Cache (`cleanedSrc`):** The inpainted background is persisted in memory (`inpaintedSrcCache`) and `local:cache`, allowing instant layer switching and rapid canvas re-renders without re-running inpainting or OCR.
- **Inpaint Patch Tools (`InpaintCanvasEditor`):** On the cleaned layer, users can interactively draw boxes to add inpaint patches (`add-inpaint`) or restore raw artwork (`restore-raw`). `applyInpaintPatches` incrementally applies these operations onto the cleaned bitmap without re-translating.
- **Contextual Typography & Styling:** Selecting a bubble brings up `ContextualStyleBar` to tweak font family, size, line height, alignment, and color in-place, and `FloatingRawTextPill` to inspect the underlying OCR transcript.
- **Multi-Layer Export:** The export action respects the active editor layer, allowing users to save the final result, the cleaned background, or the raw scan to JPEG.

Method picker (`src/lib/components/settings/InpaintSettings.svelte`, under **Render › Inpainting**): **Fast** (model-free ladder, default) / **Quality** with a model chip for **LaMa** (~207 MB, best for detailed art) or **AOT-GAN** (~22 MB, manga-tuned, smaller and faster), each with Fast ladder fallback. Selecting Quality never auto-downloads — the single Download ⇄ Pause / Resume toggle is explicit opt-in, and switching models invalidates cached page translations. Per-region provenance (`{method, deviation, thickness, ms, model, cluster, clusterBoxes, modelStage, modelError}`) is returned in the inpaint result's `regions[]`. The Debug Panel shows the per-method counts, a **LaMa** or **AOT-GAN** line on Quality runs (boxes painted · too small · failed · not attempted), and the first real model error; a size skip is a note, not an error, so it never appears there. `ms` is the measured wall time of the unit that produced the result — a ladder rung for Fast regions, one model cluster for painted ones — never a page total divided by the box count, so a 4-box cluster reads as one `ms` on all four records instead of an invented per-box share. `cluster` / `clusterBoxes` identify the model patch a region came from; `modelStage` is set on every Quality record (`"painted"`, `"skipped-size"`, `"failed"`, or `"not-attempted"` when the session was not ready or the run stopped before reaching that cluster) and `modelError` carries the matching reason instead of a blanket model label.

## Script Gate

Source: `src/lib/gate/` (`charset.ts`, `ctc.ts`, `osd.ts`, `index.ts`). Self-check: `bun run check:gate` (`scripts/gate-selfcheck.ts`, 57 asserts).

Before translating, each region is checked against the source language: a lightweight on-device script-identification model (`ogkalu/image-script-identification`, `~3.7 MB`, `osd_lstm.onnx`) over the actual pixels, confirmed against the recognized text (`cjkShare`, neutral chars never count). Strict when a CJK source is explicit; additive page-majority under Auto-Detect. Unmapped, low-confidence, or non-CJK labels (e.g. Khmer hallucinations on vertical text) in CJK context fall back to the Chinese recognition pack (`chinese` which Japanese maps to) with `groupSource: "unresolved"` instead of defaulting to Latin. Held-back regions keep their original text, render with a dashed amber outline, and offer **Translate anyway** (`gateForce` bypass). Toggle: **Settings › OCR › Language Gate** (`sync:script-gate`). A broken or offline gate never blocks translation — it degrades to text-only verification. Gemini runs neither the gate nor OCR ([Stage coverage per mode](#stage-coverage-per-mode)).

## Model Storage & Cache Management

**System › Model Storage** (`src/lib/components/settings/ModelStorageSettings.svelte`) lists every downloaded weight with its size plus a language badge parsed from the cached URL (`languages/<group>/` → language badge, otherwise model-name fallback), per-model delete and full cache clear. Detection, OCR, and backend pickers share `src/lib/components/ui/ModelSelect.svelte` (`Cached` badge plus a single Download ⇄ Pause / Resume toggle with progress; popup Home quick-toggles additionally refuse to switch to an uncached target). Popup and sidebar prefetch OCR weights on language/engine change (source-language loader spins while the pack lands). Onboarding ships Latin + Chinese/Japanese PaddleOCR packs so the script gate flips between them with no mid-translate fetch; other packs download on first use while the overlay names the model being downloaded. All interactive downloads run through the background download manager (`src/entrypoints/background/index.ts`, client in `src/lib/download-client.ts`): one owner for setup wizard, popup, and sidebar, so Pause in any UI resumes in any other. Partials are retained per-URL in worker memory with `Range` resume (server ignoring `Range` restarts the file); latest click wins by auto-pausing the active job; deleting a weight rewinds covering jobs and drops partials so re-downloads start from scratch. Translation results are keyed by series + chapter + resolved page + image hash, so re-opening a page reuses prior OCR/translation work.

## Security Hardening

- **SSRF-gated image proxy:** `PROXY_IMAGE` validates every URL with `isAllowedImageUrl()` (`src/lib/security.ts`) — `http(s)` allowlist only; rejects embedded credentials, loopback/local hostnames, RFC1918 private IPs, link-local/cloud-metadata ranges, integer/hex IP bypasses, and internal schemes; `data:`/`blob:` never proxied from background. Self-check: `bun run check` via `scripts/security-selfcheck.ts`.
- **Strict translation schemas:** `validateTranslationResult(raw, expectedCount)` (`src/lib/server/validator.ts`) coerces every `translations` item to a string and throws a typed `TranslationValidationError` on count/shape mismatch (the validator never pads or truncates), so a mismatched page fails loudly; `sourceTexts`/`context` are validated when present. `maskUntranslated` applies a 0.15 threshold to catch single-character Japanese leaks and kana remnants. A single-round targeted correction pass (`src/lib/server/correction.ts`) re-translates untranslated boxes while protecting already-valid translations (`keepBetterTranslation`). Pass `{ strict: true }` to throw on mismatch instead. Wired into `translateWithServer`, `translateLocal` (with null-content guard), and `translateWithGemini`. Self-check: `scripts/validator-selfcheck.ts` (`bun run check:validator`).
- **SHA-256 download integrity:** known-hash manifest (`src/lib/manifests/hashes.ts`) verified in `downloadArtifactHF` (`src/lib/utils.ts`) via Web Crypto; mismatch evicts the cache entry and aborts session creation. Resumable streams (`streamArtifactToCache`) additionally refuse to cache any stream ending short of its advertised length, keeping the partial for Resume instead. Self-check: `scripts/hashes-selfcheck.ts`.

## Auto-Translate Engine

Orchestrator `src/entrypoints/content/auto-translate.ts` (`AutoTranslateOrchestrator` + `AutoTranslateQueue`, sequential `concurrency: 1` default, `WeakSet`/registry dedupe, detached-image skip). Gated by `sync:auto-translate` (default `false`, toggle in popup `Home` and `Vision › Detection` via `AutoTranslateToggle.svelte`); overlay auto-bypasses `refining` when on (same as `skipBboxRefining`). Candidate selection: adapter `imageSelector` within `containerSelector` when the active `SiteRule` provides them, else generic `naturalWidth > 500 && naturalHeight > 500` fallback (`<= 500px` ignored). `IntersectionObserver` (`rootMargin: "200px"`) + `MutationObserver` for lazy chapter pages. Rule fields extended with `containerSelector?`/`imageSelector?` (`src/lib/adapters.ts`, `wxt-env.d.ts`); community adapters carry verified selectors (MangaDex blob-image fix, MangaFire, Comick, WeebCentral, plus `mgeko.cc`, `comix.to`).

Auto-translate resilience:
- **Failure budget & pause:** Pages are capped at `MAX_AUTO_ATTEMPTS = 2` dispatches; a streak of `MAX_CONSECUTIVE_FAILURES = 3` pauses the queue to avoid endless retry loops and provider rate exhaustion.
- **Non-blocking feedback:** Failures during auto-translate show non-intrusive toasts (`pushNotice`) instead of blocking modal dialogs, closing failed overlays cleanly.
- **Isolated Alert Host:** Error dialogs and toasts render via an isolated document-level shadow root on `document.body` (`AlertHost.svelte` + `alerts.ts`, `position: fixed; z-index: 2147483000`), with capture-phase Escape rescue and no parent `z-index` modifications.

## Page Cache & Fingerprinting

Page cache fingerprints (`src/lib/cache/page-cache.ts`, `PageCacheFingerprint`) hash key translation pipeline parameters (`sourceLang`, `targetLang`, `ocrEngine`, `ocrMinConfidence`, `detectionModel`, `llmModel`, `temperature`, `promptVersion`), the vision flags (`vision`: Gemini `true`; API `local:server-vision`; Local `""` for text or the selected wllama model id when vision is live — pre-vision fingerprints miss because `vision` is undefined), and the inpaint selection (`inpaintMethod` + `inpaintModel`; pre-AOT entries missing both normalize to `fast` / `lama` and stay valid, while checksum equality requires both). Changes to any setting invalidate previously cached translations on read. Vision pages themselves are never cached partial: see [Model Vision Input](#model-vision-input). UI: re-translate toolbar button in `OverlayToolbar.svelte`, `lmt:settings-changed` listener, and a "Clear page cache" management panel in `PageCacheSettings.svelte`.

## Request Retry & Backoff Architecture

`src/lib/request-retry.ts` provides a unified retry engine for both API Mode (`server/main.ts`) and Gemini API (`gemini/main.ts`): retries transient errors (transport, HTTP 429, 5xx) with jittered exponential backoff and `Retry-After` header parsing; non-retryable 4xx client errors, parse errors (`markNonRetryable`), and user aborts fail immediately.

## GPU Controls

Shared probe and state live in `src/lib/hardware.ts` (LMT-authored): `checkWebGPUHighPerf()` requests a `high-performance` adapter and caches `true` only (`local:webgpu-supported`); `normalizeGpuState()` merges master + per-area overrides; `isGpuEnabledFor()` resolves one stage against `master && override` and treats a never-probed (`null`) device as "unknown" instead of "unsupported"; `resolveExecutionProviders()` returns WebGPU-first or WASM-only; `resolveExecutionProvidersForModel()` additionally gates known-bad operators down to WASM.

The persisted state is read into the offscreen document by `src/lib/gpu-runtime.ts` (`ensureGpuState()`, `gpuEnabledFor(key)`, `refreshGpuState()`), and each loader passes the resulting boolean explicitly: detection (`detections/main.ts`, including the ComicTextDetector URL path), recognition (`ocr/paddle.ts`, `ocr/manga-ocr.ts`, `ocr/pororo.ts`), script gate (`gate/osd.ts`), and the Quality inpainters (`inpaint/lama.ts`, `inpaint/aot.ts`). Without this the toggles were saved and broadcast by the panel but read by nobody, so every session fell back to "GPU if `navigator.gpu` exists". `downloadArtifactHF` now logs the effective provider once per session as `[ort] <artifact> → webgpu+wasm` (or `→ wasm`), which is the only place the choice is visible because ORT exposes no public `.providers`.

UI: `src/lib/components/settings/GpuAccelerationPanel.svelte` (master `sync:webgpu-master` + `sync:webgpu-overrides {llm,inpaint,ocr,detection}` + re-check probe) in sidebar **System** tab. `llm` covers WebLLM and wllama, `ocr` covers recognition + gate, `detection` covers the detector, `inpaint` covers LaMa and AOT-GAN. The panel only writes when a toggle actually changed, so merely opening Settings no longer re-broadcasts and drops live sessions. Background/offscreen handlers: `CHECK_WEBGPU_SUPPORT`, `GPU_STATE_CHANGED` / `OFFSCREEN_GPU_STATE_CHANGED` (adopt toggles, release every hardware-bound session, and unload the local LLM when `llm` just went off), `OFFSCREEN_MODE_CHANGED` (leaving Local frees local-model memory — WebLLM on Chrome, wllama on Firefox; Gemini ↔ API is a no-op), `OFFSCREEN_*` prefetch/probe.

### What runs on GPU

Turning GPU on is a request, not a guarantee. `WEBGPU_INCOMPATIBLE_MARKERS` in `src/lib/hardware.ts` is the denylist — any model path containing one of these markers resolves to `["wasm"]` even with every toggle on:

| Marker | Model / stage | Why WebGPU cannot run it |
|---|---|---|
| `detector-v4-s_int8.onnx` | RT-DETR detector (default) | `MaxPool` with `ceil_mode=1` unsupported |
| `chinese/rec.onnx`, `languages/chinese/rec.onnx` | Paddle OCR Chinese pack — **the pack `Japanese` resolves to** (`ocrLangGroupMap`, `src/lib/configs.ts`) | `MaxPool` with `ceil_mode=1` unsupported |
| `brainocr.onnx` | Pororo OCR | unsupported operator coverage |
| `lama-manga` | LaMa inpaint | FFC complex-`Add` has no JSEP kernel — `create()` succeeds and `run()` throws, so the failure only appears at inference |

Everything else (ComicTextDetector, script-gate OSD, other Paddle packs, PP-OCRv6, Manga-OCR, WebLLM) keeps `["webgpu", "wasm"]`. **AOT-GAN** is deliberately **not** denylisted — it is manga-tuned and small (~22 MB), so it runs WebGPU-first; if a WebGPU `run()` throws, `fallbackAotToWasm()` rebuilds the session on WASM once per release cycle and the page finishes on CPU instead of failing. `tests/unit/gpu-denylist.test.ts` is the rot guard: every marker must match at least one `KNOWN_MODEL_SHA256` manifest key (a renamed artifact would silently un-denylist a broken model), no marker may be redundant with another, the CPU-forced stages resolve to `["wasm"]` with GPU on, the remaining artifacts keep `["webgpu", "wasm"]`, and GPU off means WASM for everything, denylisted or not. This is also why the mode is labelled **Local** rather than after one execution provider — the most common source language runs its OCR on CPU.

## Environment Overrides

Copy `.env.example` to `.env` before building. You normally do not need to touch the model entries unless you self-host weights (empty = defaults):

```
WXT_RTDETR_MODEL_REPO=ogkalu/comic-text-and-bubble-detector
WXT_COMIC_TEXT_DETECTOR_URL=https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/comictextdetector.pt.onnx
WXT_PADDLE_OCR_MODEL_REPO=monkt/paddleocr-onnx
WXT_MANGA_OCR_MODEL_REPO=mayocream/manga-ocr-onnx
WXT_PPOCRV6_MANGA_REPO=fumetodev/PP-OCRv6_small_rec_manga_ONNX
WXT_PORORO_OCR_MODEL_REPO=ogkalu/pororo
WXT_LAMA_INPAINT_MODEL_REPO=ogkalu/lama-manga-onnx-dynamic
WXT_AOT_INPAINT_MODEL_REPO=ogkalu/aot-inpainting
WXT_GATE_MODEL_REPO=ogkalu/image-script-identification
```

Single typed source at runtime: `src/lib/env.ts` (plus `WXT_GITHUB_REPO` for update links and `WXT_PRIVACY_URL` for onboarding). 9 model keys.

**AOT-GAN artifact:** `ogkalu/aot-inpainting` on Hugging Face (MIT license, `aot.onnx` 23,068,213 bytes, SHA-256 `ffd39ed8...`). Both LaMa and AOT are addressed by repo ID + filename; `WXT_AOT_INPAINT_MODEL_REPO` overrides AOT's repo (default `ogkalu/aot-inpainting`, weights file `aot.onnx`) so a self-hosted mirror can replace it without a code change. Both resolve to a pinned hash in `src/lib/manifests/hashes.ts` (AOT by the `aot.onnx` filename).

## Project Structure

```
src/
  assets/
    app.css              # Obsidian Noir dual-theme tokens + button/panel/badge/switch/slider utilities
    fonts/               # Bundled canvas fonts (Noto Sans, Bangers, Comic Neue — OFL)

  entrypoints/
    background/          # Service worker: message router, SSRF-gated PROXY_IMAGE, model prefetch/status, GPU-state handlers
    content/             # Page injection: overlay + sidebar + floating trigger, auto-translate orchestrator, translation-registry dedupe, debug logging, page-index resolution
    content/debug.ts     # Ring-buffer debug logger (OCR/text/timing only, no images)
    content/auto-translate.ts       # Viewport/mutation observers + sequential queue
    content/translation-registry.ts # Strict per-image status registry (idle/pending/done)
    offscreen/           # Thin host: registers handleOffscreenMessage from lib/inference.ts (detection, OCR, gate, LLM, inpainting, vision)
    popup/               # Extension popup (Home + Settings tabs, 360x540)
    setup/               # Onboarding flow shown on first install (modular steps/ wizard, opt-in per-step downloads via the background manager)

  lib/
    adapters.ts          # Trusted core rules + URL-to-metadata matching + container/image selectors
    adapters/            # Community site adapters (auto-imported at build)
    cache/page-cache.ts  # Fingerprinted page cache with pipeline settings invalidation
    security.ts          # isAllowedImageUrl SSRF allowlist
    hardware.ts          # WebGPU probe + normalizeGpuState + resolveExecutionProviders
    request-retry.ts     # Unified HTTP retry/backoff policy across LLM backends
    manifests/hashes.ts  # SHA-256 manifest for model downloads
    models/updates.ts    # Manual update checker (CHECK_MODEL_UPDATES / UPDATE_CACHED_MODEL)
    components/
      Overlay.svelte     # Translation overlay shell (refining/loading/results/editing, cache-aware)
      FloatingTrigger.svelte  # Hover translate pill + post-translation action hub
      Sidebar.svelte     # On-page sliding panel (Translate / Vision / Render / System)
      overlay/           # BubbleRenderer + BubbleEditor + OverlayToolbar + EditorToolbar + InpaintCanvasEditor + ContextualStyleBar + FloatingRawTextPill + AlertHost.svelte + alerts.ts
      settings/          # Detection / Ocr / Backend / Typography / Inpaint / ModelStorage / ModelUpdateChecker / SiteRules / Debug / GpuAccelerationPanel / AutoTranslateToggle / PageCacheSettings
      ui/ModelSelect.svelte  # Shared picker with Cached badge + download/progress
    configs.ts           # Defaults: modes, models (incl. GGUF/mmproj), languages, fonts, thresholds, inpaint method, lang-group resolution
    inference.ts         # Shared OFFSCREEN_* handlers: dispatch, vision routing, job deadline/cancel, inpaint model guard
    wllama.ts            # Firefox GGUF engine: model + mmproj cache/download, translateWithWllama, translateWithWllamaVision
    canvas/              # text-fit + inpaint + export helpers (extracted from legacy utils)
    detections/          # main.ts (router) + rtdetr.ts + comictext.ts + segmentation.ts + boxes.ts (merge/size/tiers) + utils.ts
    env.ts               # Single typed source for all WXT_* env vars
    gate/                # Script gate: charset math, CTC convention, OSD session, voting/decision
    gemini/              # Gemini API client and prompt construction
    inpaint/             # Fast ladder + Quality dispatch (LaMa / AOT-GAN): mask fit, ring stats, planar fill, denoise, Telea, decline metric, model-agnostic patch-plan
    ocr/                 # main.ts (coordinator) + types.ts + paddle.ts + manga-ocr.ts + pororo.ts + utils.ts + accounting.ts
    prompts.ts           # Shared prompt builders for all backends
    server/              # API Mode: schemas.ts (openai/lmstudio/ollama bodies) + prompt-budget.ts + validator.ts + correction.ts + main.ts (translateWithServerVision: vision mode)
    utils.ts             # Canvas painting, text fitting, bbox math, cache hashing, SHA-256-verified HF download
    vision/              # Model vision input: crops.ts (per-box crops, batch sizes 1/6) + merge.ts (mergeVisionResults + diagnostics)
    webllm.ts            # WebLLM loader and translation interface (validated output) (+ translateLocalVision: vision mode)

scripts/
  inpaint-selfcheck.ts   # Inpaint ladder + AOT model self-check (no framework)
  gate-selfcheck.ts      # Script gate + region build self-check (57 asserts)
  ocr-selfcheck.ts       # OCR preprocessing self-check
  ocr-runtime-audit.ts   # MV3 CSP audit (zero eval/new Function)
  ocr-lang-packs-selfcheck.ts  # 11 groups / 35 langs / HEAD checks
  security-selfcheck.ts  # SSRF URL hardening self-check
  validator-selfcheck.ts # API schema validator self-check
  hashes-selfcheck.ts    # Resource SHA-256 integrity self-check
  extract-ppocrv6-dict.cjs  # Refresh bundled PP-OCRv6 dict
  ollama-live-check.ts   # Ollama native live check with prompt budget
  lmstudio-live-check.ts # LM Studio live check with context window probe
```

## Debug Logging & Sensitive Data

LMT includes an in-memory / local storage ring-buffered debug logger (`src/entrypoints/content/debug.ts`, capped at 50 entries):
- **Local-Only:** Recorded entries reside in `local:debug-logs` in local extension storage.
- **Zero Transmission:** Entries are never transmitted across the network.
- **Sensitive Content Notice:** Debug logs record raw OCR transcripts, prompt text, and translation results from visited pages. Users should not share exported logs publicly if they contain sensitive or private data.

## Checks

```bash
bun install             # install dependencies
bun run check           # svelte-check — must be 0 errors
bun run check:ocr-audit # MV3 CSP audit — zero eval/new Function
bun run test:unit       # unit test suite via bun test (SSRF, validator, boxes, telea, adapters)
bun run test:e2e        # extension E2E suite via Playwright (service worker, popup, setup, content UI)
bun run test            # unit + e2e tests
bun run test:live       # opt-in live LLM suite (needs a server on :8033; start `bun run mock:llm`)
bun run test:e2e:live   # opt-in live translation E2E (same :8033 requirement)
bun run prepublish:check # full pre-publish gate (check -> audit -> unit -> build -> e2e -> firefox)
bun run check:inpaint   # inpaint ladder self-check (scripts/, no framework)
bun run check:gate      # script gate + region build self-check
bun run check:ocr       # OCR engine contracts, incl. structural guards on the
                        # crop->slot positional mapping (paddle.ts, pororo.ts)
bun run check:hashes    # SHA-256 manifest integrity checks
bun run check:security  # SSRF allowlist self-check
bun run check:validator # translation schema self-check
bun run check:ocr-packs # 11 language groups + 35 langs + model HEAD checks
bun run extract-dict    # refresh public/dicts/ppocrv6_dict.txt
bun run ollama:live     # live Ollama acceptance test
bun run lmstudio:live   # live LM Studio acceptance test
bun run build           # produces .output/chrome-mv3/
bun run build:firefox   # produces .output/firefox-mv2/
bun run dev             # Chrome, hot reload
bun run dev:firefox     # Firefox, hot reload
bun run zip             # package Chrome extension zip
bun run zip:firefox     # package Firefox extension zip
```

Manual test matrix: Local hover-pill translate; Gemini with API key; API Mode against Ollama (`http://127.0.0.1:11434`, schema **Ollama (native)**, `bun run scripts/ollama-live-check.ts` for the 40-box/history acceptance) with **Test Connection**; API Mode against LM Studio (`http://127.0.0.1:1234`, schema **LM Studio**, `bun run lmstudio:live` for the same acceptance — it must answer, not return reasoning, and must report the loaded window); Fast inpaint on flat-paper balloon (no ghost rectangle); Japanese page with a Latin SFX box → dashed amber + **Translate anyway**; auto-translate on a chapter reader (one page at a time, no VRAM OOM); Quality inpaint with LaMa weights and the model toggled off mid-page → painted clusters survive, unpainted boxes are cleaned by the ladder, and the Debug Panel's LaMa line counts painted / too small / failed / not-attempted boxes with the first real LaMa error beneath it; Quality inpaint with AOT-GAN on a screentone page → masked redraw, the Debug Panel reports **AOT-GAN** painted counts, and a forced WebGPU failure rebuilds the session on WASM without failing the page.

## Model & Runtime Licenses

LMT's own code is AGPL-3.0-or-later (see `LICENSE`, Copyright (C) 2026 Libre
Manga Translator). No model weights ship with the repository or the release
packages — every weight below downloads on-demand to the user's local browser
cache and follows its upstream license. Full attribution (upstream
codebases, technique inspirations, linked libraries, weights, fonts) lives in
the `LICENSE` appendix.

| Purpose | Model | Upstream | License | Size |
|---|---|---|---|---|
| Bubble detection (default) | `comic-text-and-bubble-detector` RT-DETR-v2 by ogkalu ([Hugging Face](https://huggingface.co/ogkalu/comic-text-and-bubble-detector)) | ogkalu | Apache-2.0 | 11.1 MB |
| Text boxes + segmentation | `comictextdetector.pt.onnx` by dmMaze via manga-image-translator ([GitHub](https://github.com/dmMaze/comic-text-detector)) | dmMaze / zyddnys | GPL-3.0 | ~95 MB |
| Script gate | `image-script-identification` OSD LSTM by ogkalu ([Hugging Face](https://huggingface.co/ogkalu/image-script-identification)) | ogkalu | Apache-2.0 | ~3.7 MB |
| OCR (default) | PaddleOCR ONNX, per language group ([Hugging Face](https://huggingface.co/monkt/paddleocr-onnx)) | PaddlePaddle | Apache-2.0 | ~90 MB shipped (Latin + Chinese/Japanese); ~15 MB / further group |
| OCR (Japanese manga fine-tune) | PP-OCRv6 small rec manga ONNX by fumetodev ([Hugging Face](https://huggingface.co/fumetodev/PP-OCRv6_small_rec_manga_ONNX)) | fumetodev (base: PaddlePaddle) | Apache-2.0 | ~21 MB |
| OCR (Japanese specialist) | Manga-OCR ONNX by mayocream / kha-white ([Hugging Face](https://huggingface.co/mayocream/manga-ocr-onnx)) | mayocream / kha-white | Apache-2.0 | ~460 MB |
| OCR (Korean specialist) | Pororo OCR BrainOCR ONNX by Kakao Brain / ogkalu ([Hugging Face](https://huggingface.co/ogkalu/pororo)) | Kakao Brain / ogkalu | Apache-2.0 | ~74 MB |
| Inpaint redraw (Quality mode, opt-in) | `lama-manga-dynamic.onnx` by ogkalu / dreMaz / advimman ([Hugging Face](https://huggingface.co/ogkalu/lama-manga-onnx-dynamic)) | ogkalu / dreMaz | MIT | ~207 MB |
| Inpaint redraw (Quality mode, opt-in) | `aot.onnx` by ogkalu / zyddnys ([Hugging Face](https://huggingface.co/ogkalu/aot-inpainting), [paper](https://arxiv.org/abs/2104.01431)) | ogkalu / zyddnys | MIT | ~22 MB (23,068,213 bytes) |
| Local translation | WebLLM (MLC-AI): Llama-3.2-1B (Llama 3.2 Community) / Qwen3.5-0.8B, 2B, 4B, 9B (Apache-2.0) / Gemma2-2B-JPN (Gemma Terms of Use) / Hermes-3-3B (Llama 3.2 Community) / Phi-4-mini (MIT) on Chrome; wllama (llama.cpp WASM, MIT) with Qwen3.5-4B, Qwen3-VL-2B (Apache-2.0) / Tiny Aya Global, Fire (Cohere Labs) GGUF on Firefox (`wllama.wasm` bundled, never CDN) | MLC-AI / ngxson | see per-model licence | 0.4–4.8 GB |
| Local vision translation (Firefox wllama) | Qwen3.5-4B / Qwen3-VL-2B GGUF + `mmproj-F16.gguf` multimodal projector (`@wllama/wllama`) | unsloth / MLC-AI | Apache-2.0 | +640–780 MB projector, on demand |
| Local vision translation (WebLLM, gated off) | Phi-3.5-vision-instruct via `@mlc-ai/web-llm` (MLC-AI; VLM, `model_type: 2`) | MLC-AI | see per-model licence | not offered while `LOCAL_VISION_ENABLED = false` |

> All the Model Resources is never bundled — weights download only when the
> user explicitly selects that detector, straight from the upstream public
> release into local cache. LMT's client wrapper (`src/lib/detections/`) is an
> independent TypeScript implementation conveyed under AGPL-3.0 as part of this
> Program; no upstream code was copied.

### Runtime libraries and bundled assets

| Library | License | Use |
|---|---|---|
| WXT + `@wxt-dev/module-svelte` | MIT | Extension framework / build / storage |
| Svelte 5 | MIT | UI runes |
| Tailwind CSS | MIT | Styling |
| `onnxruntime-web` | MIT | Detection / OCR / gate / LaMa / AOT-GAN inference |
| `@mlc-ai/web-llm` | Apache-2.0 | On-device text translation (Qwen3.5 / Llama / Gemma2-JPN / Hermes / Phi) over WebGPU on Chrome; vision retained but gated off (dynamic-only, excluded from Firefox) |
| `@wllama/wllama` | MIT | On-device text and vision GGUF translation on Firefox (dynamic-only, excluded from Chrome) |
| `lucide-svelte` | ISC | Icons |
| Bun (build/dev only) | MIT | Toolchain, not shipped |

Bundled: Noto Sans / Bangers / Comic Neue (`src/assets/fonts/`, SIL OFL 1.1);
`public/dicts/ppocrv6_dict.txt` (PP-OCRv6 stock dict + space + blank,
Apache-2.0; refresh via `bun run extract-dict`); ORT WASM artifacts
(`public/ort-*`, MIT via `onnxruntime-web`).
