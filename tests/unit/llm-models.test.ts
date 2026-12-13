import { describe, it, expect } from "bun:test";
import { ModelType, prebuiltAppConfig } from "@mlc-ai/web-llm";
import {
  DefaultConfig,
  defaultLlmModelId,
  llmModelDef,
  LOCAL_VISION_ENABLED,
  localVisionAvailable,
  normalizeLlmModel,
  requireLlmModels,
  resolveLangGroup,
  type LlmModelDef,
} from "../../src/lib/configs";
import { llmAppConfig } from "../../src/lib/llm-engine";

/**
 * `DefaultConfig.llmModels` is a *hand-picked subset* of WebLLM's prebuilt
 * list, so it can silently rot two ways:
 *  - a model_id is dropped/renamed upstream → `reload()` throws "not found"
 *    only when a user selects it, possibly weeks later;
 *  - `weightMb` (download footprint, LMT-013) drifts from the real repo size.
 *
 * The first failure mode is cheap to bind here: every selectable id must exist
 * in the installed package's `prebuiltAppConfig`.
 *
 * The list also carries the Firefox-only wllama GGUF rows so storage ids/cache
 * names stay engine-agnostic; those are skipped here (they never reach WebLLM)
 * and covered by the GGUF checks below.
 */
const prebuilt = new Map(prebuiltAppConfig.model_list.map((m) => [m.model_id, m]));
const webllmModels: LlmModelDef[] = DefaultConfig.llmModels.filter(
  (m) => (m.engine ?? "webllm") === "webllm",
);
const wllamaModels: LlmModelDef[] = DefaultConfig.llmModels.filter(
  (m) => m.engine === "wllama",
);

/** Run `fn` with a Firefox UA so `currentBrowser()` resolves the Firefox rows. */
function withFirefoxUserAgent<T>(fn: () => T): T {
  const descriptor = Object.getOwnPropertyDescriptor(
    globalThis.navigator,
    "userAgent",
  );
  Object.defineProperty(globalThis.navigator, "userAgent", {
    value:
      "Mozilla/5.0 (X11; Linux x86_64; rv:142.0) Gecko/20100101 Firefox/142.0",
    configurable: true,
  });
  try {
    return fn();
  } finally {
    if (descriptor) {
      Object.defineProperty(globalThis.navigator, "userAgent", descriptor);
    } else {
      delete (globalThis.navigator as { userAgent?: string }).userAgent;
    }
  }
}

describe("Local LLM model list ↔ installed WebLLM", () => {
  it("every selectable model_id exists in the installed prebuilt list", () => {
    for (const model of webllmModels) {
      expect(
        prebuilt.has(model.id),
        `"${model.id}" is not in @mlc-ai/web-llm's prebuiltAppConfig — bump the package or fix the id`,
      ).toBe(true);
    }
  });

  it("only advertises chat models WebLLM can reload (LLM or VLM)", () => {
    for (const model of webllmModels) {
      const rec = prebuilt.get(model.id)!;
      const type = rec.model_type ?? ModelType.LLM;
      expect(
        [ModelType.LLM, ModelType.VLM],
        `${model.id} is not a chat model (model_type=${type})`,
      ).toContain(type);
    }
  });

  it("WebLLM rows mark exactly the upstream VLM ids as vision-capable", () => {
    // The checkbox must follow upstream metadata, not a label guess. wllama
    // rows are covered separately: their vision flag is mmproj metadata.
    for (const model of webllmModels) {
      const rec = prebuilt.get(model.id)!;
      expect(
        model.vision === true,
        `${model.id}: vision=${model.vision ?? false} but upstream model_type=${
          rec.model_type ?? ModelType.LLM
        }`,
      ).toBe(rec.model_type === ModelType.VLM);
    }
  });

  it("every wllama VLM row declares the projector it loads", () => {
    for (const model of wllamaModels) {
      if (model.vision !== true) {
        expect(
          model.mmprojFile,
          `${model.id} declares a projector without vision`,
        ).toBeUndefined();
        continue;
      }
      expect(
        model.mmprojFile?.endsWith(".gguf"),
        `${model.id} has no projector GGUF`,
      ).toBe(true);
      expect(
        model.mmprojBytes,
        `${model.id} has no exact projector size`,
      ).toBeGreaterThan(0);
      expect(
        model.mmprojRepo ?? model.repo,
        `${model.id} has no projector repo`,
      ).toBeTruthy();
    }
  });

  it("keeps the vision-first Qwen3-VL row registered for a future re-enable", () => {
    const shipped = wllamaModels.find(
      (m) => m.id === "Qwen3-VL-2B-Instruct-Q4_K_M-GGUF",
    )!;
    expect(shipped.vision).toBe(true);
    expect(shipped.mmprojFile).toBe("mmproj-F16.gguf");
    expect(shipped.mmprojBytes).toBe(819395232);
    // Qwen3.5-4B is the default text row again; it must not declare a
    // projector while local vision is disabled (the GGUF runs without one).
    const textModel = wllamaModels.find(
      (m) => m.id === "Qwen3.5-4B-Q3_K_M-GGUF",
    )!;
    expect(textModel.vision).toBeUndefined();
    expect(textModel.mmprojFile).toBeUndefined();
  });

  it("keeps Phi-3.5-vision in the registry for a future WebLLM re-enable", () => {
    expect(
      webllmModels.some(
        (model) =>
          model.vision === true &&
          prebuilt.get(model.id)?.model_type === ModelType.VLM,
      ),
    ).toBe(true);
  });

  it("normalizes stored VLM ids to a model this build can actually run", () => {
    expect(LOCAL_VISION_ENABLED).toBe(false);
    const webllmVlm = webllmModels.find((m) => m.vision === true)!;
    const wllamaVlm = wllamaModels.find((m) => m.vision === true)!;

    // Chrome/WebLLM: VLM vision is disabled, so the stored id falls back.
    expect(normalizeLlmModel(webllmVlm.id)).toBe(requireLlmModels()[0].id);
    expect(localVisionAvailable(webllmVlm.id)).toBe(false);

    // Firefox/wllama: local vision is disabled too, so a stored Qwen3-VL id
    // falls back to the default text model instead of becoming active.
    withFirefoxUserAgent(() => {
      expect(normalizeLlmModel(wllamaVlm.id)).toBe(requireLlmModels()[0].id);
      expect(localVisionAvailable(wllamaVlm.id)).toBe(false);
      expect(localVisionAvailable(webllmVlm.id)).toBe(false);
    });

    expect(normalizeLlmModel("not-a-real-model")).toBe(
      requireLlmModels()[0].id,
    );
  });

  it("defaults Firefox to the text Qwen3.5-4B row, not a hidden VLM", () => {
    withFirefoxUserAgent(() => {
      const id = defaultLlmModelId();
      expect(id).toBe("Qwen3.5-4B-Q3_K_M-GGUF");
      expect(llmModelDef(id).vision).toBeUndefined();
    });
  });

  it("llmModelOverrides only patches real WebLLM ids", () => {
    // createLlmEngine merges these onto each matching record; a typo would
    // silently do nothing (e.g. gemma3 window-size fix never applied).
    const ids = new Set(prebuiltAppConfig.model_list.map((m) => m.model_id));
    for (const id of Object.keys(DefaultConfig.llmModelOverrides)) {
      expect(ids.has(id), `${id} is not a WebLLM prebuilt id`).toBe(true);
    }
  });

  it("overrides applied by llmAppConfig keep every WebLLM record addressable", async () => {
    const appConfig = await llmAppConfig();
    const ids = new Set(appConfig.model_list.map((m) => m.model_id));
    for (const model of webllmModels) {
      expect(ids.has(model.id), `${model.id} vanished from llmAppConfig`).toBe(
        true,
      );
    }
  });

  it("requiresFeature entries really are shader-f16 models upstream", () => {
    // Guessing this wrong either hides a working model or downloads GBs
    // before WebLLM throws ShaderF16SupportError.
    for (const model of webllmModels) {
      const upstream = prebuilt.get(model.id);
      if (!upstream) continue;
      const needsF16 = (upstream.required_features ?? []).includes("shader-f16");
      expect(
        model.requiresFeature === "shader-f16",
        `${model.id}: requiresFeature=${model.requiresFeature ?? "none"} but upstream required_features=${JSON.stringify(upstream.required_features ?? [])}`,
      ).toBe(needsF16);
    }
  });

  it("every model carries a positive download footprint", () => {
    // weightMb replaced the VRAM string as the storage-size source (LMT-013);
    // a missing value would silently report 0 B of cached weights.
    for (const model of DefaultConfig.llmModels) {
      expect(model.weightMb, `${model.id} has no weightMb`).toBeGreaterThan(0);
    }
  });

  it("every wllama row carries the GGUF repo + file it downloads", () => {
    for (const model of wllamaModels) {
      expect(model.repo, `${model.id} has no repo`).toBeTruthy();
      expect(
        model.file?.endsWith(".gguf"),
        `${model.id} has no .gguf file`,
      ).toBe(true);
      expect(
        model.bytes,
        `${model.id} has no exact byte size`,
      ).toBeGreaterThan(0);
    }
  });

  it("the default model normalizes to itself", () => {
    const first = requireLlmModels()[0].id;
    // Unknown/deprecated ids must land on a model that exists upstream.
    expect(normalizeLlmModel(first)).toBe(first);
  });
});

/**
 * LMT-030 split "Latin" (an answer) from "Auto-Detect" (a placeholder until
 * the gate speaks). CI caught the selfcheck still asserting the old contract;
 * this pins it in a unit test so the next change to `resolveLangGroup` cannot
 * pass with a stale expectation.
 */
describe("resolveLangGroup contract", () => {
  it("throws nothing and returns a supported group for every UI language", () => {
    for (const lang of DefaultConfig.availableLanguages) {
      const { group } = resolveLangGroup(lang);
      expect(typeof group).toBe("string");
      expect(group.length).toBeGreaterThan(0);
    }
  });

  it('"Latin" is a direct answer, not a fallback', () => {
    expect(resolveLangGroup("Latin")).toEqual({ group: "latin", fellBack: false });
  });

  it('"Auto-Detect" is a latin *placeholder* that admits it fell back', () => {
    expect(resolveLangGroup("Auto-Detect")).toEqual({ group: "latin", fellBack: true });
  });

  it("mapped languages resolve without a fallback", () => {
    for (const lang of ["Japanese", "Korean", "Thai", "Chinese (Simplified)", "English"]) {
      expect(resolveLangGroup(lang).fellBack, lang).toBe(false);
    }
  });

  it("an unknown language falls back to latin and says so", () => {
    expect(resolveLangGroup("Klingon")).toEqual({ group: "latin", fellBack: true });
    expect(resolveLangGroup("")).toEqual({ group: "latin", fellBack: true });
  });
});
