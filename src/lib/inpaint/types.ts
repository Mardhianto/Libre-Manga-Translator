/**
 * Inpainting storage unions and their forward-compatible normalizers.
 *
 * This is a leaf module on purpose: the ladder, the page-cache fingerprint,
 * and the model registry all need these values, but none of them should pull
 * DOM/ORT code just to read a stored string.
 */

/** Top-level method. Only "quality" selects a neural model. */
export type InpaintMethod = "fast" | "quality";

/** Model used inside Quality. LaMa stays the default. */
export type InpaintModel = "lama" | "aot";

/**
 * Stored method values normalize forward: only "quality" selects the neural
 * path — every legacy value ("auto", "telea", old edge-blend "fast") is Fast.
 */
export function normalizeInpaintMethod(value: unknown): InpaintMethod {
  return value === "quality" ? "quality" : "fast";
}

/**
 * Stored model values normalize forward: unknown/legacy values read as LaMa,
 * so an install that never chose a model keeps its previous behaviour.
 */
export function normalizeInpaintModel(value: unknown): InpaintModel {
  return value === "aot" ? "aot" : "lama";
}
