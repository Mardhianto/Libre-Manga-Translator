/**
 * Per-box image crops for model vision input.
 *
 * Lives in the offscreen document: it needs DOM canvas. The batching helper is
 * pure so it can be unit-tested without a browser.
 */

export interface CropOptions {
  /** Longest edge of the output crop, in px. */
  maxEdge: number;
  /** Fractional padding added on every side, e.g. 0.06. */
  paddingPct: number;
  /** JPEG quality, 0–1. */
  quality: number;
}

export interface CropBatch {
  /** Index of the first box in this batch (0-based). */
  start: number;
  /** Number of crops in this batch. */
  count: number;
  /** Data URLs, same order as the box range. */
  images: string[];
}

/** API servers usually have a larger window; six crops keeps requests rare. */
export const VISION_BATCH_API = 6;
/**
 * One crop per request for the local VLM. WebLLM expands a Phi-3.5-vision
 * image into HD tiles (`cropH * 12 * (cropW * 12 + 1)` tokens), so a single
 * 512 px crop already costs ~1.8-2.5k tokens. Two crops plus the prompt and
 * series context exceeded the shipped 4096-token window (4424 tokens); one
 * crop leaves room for the answer even when the 8k override is unavailable.
 */
export const VISION_BATCH_LOCAL = 1;

/** Short edge floor, so a thin SFX box still has pixels to read. */
const MIN_CROP_EDGE = 48;
/** Blank placeholder size; must be non-empty for WebLLM/OpenAI image parts. */
const BLANK_CROP_EDGE = 48;

async function toLocalImageUrl(imageSrc: string): Promise<string> {
  if (imageSrc.startsWith("data:") || imageSrc.startsWith("blob:")) {
    return imageSrc;
  }
  // Fetching first keeps the canvas untainted for cross-origin readers: a
  // direct `img.src = https://...` would make `toDataURL` throw.
  const response = await fetch(imageSrc);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch image for vision crops (HTTP ${response.status})`,
    );
  }
  return URL.createObjectURL(await response.blob());
}

async function loadImage(imageSrc: string): Promise<HTMLImageElement> {
  const localUrl = await toLocalImageUrl(imageSrc);
  const revoke = localUrl === imageSrc ? undefined : () => URL.revokeObjectURL(localUrl);

  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      revoke?.();
      resolve(img);
    };
    img.onerror = () => {
      revoke?.();
      reject(new Error("Failed to load image for vision crops"));
    };
    img.src = localUrl;
  });
}

function blankCropDataUrl(quality: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = BLANK_CROP_EDGE;
  canvas.height = BLANK_CROP_EDGE;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Failed to get 2d canvas context for vision crops");
  }
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", quality);
}

/**
 * Crop every bbox out of `imageSrc` in bbox order.
 *
 * Invalid or zero-area boxes get a tiny blank white JPEG instead of an empty
 * string: WebLLM rejects `image_url.url` values that are not `data:image` or
 * `http`, and an OpenAI server would reject an empty URL. The blank crop keeps
 * batch indices aligned and the prompt treats it as "no text".
 */
export async function cropBoxesToDataUrls(
  imageSrc: string,
  bboxes: Bbox[],
  options: CropOptions,
): Promise<string[]> {
  if (bboxes.length === 0) return [];

  const img = await loadImage(imageSrc);
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Failed to get 2d canvas context for vision crops");
  }

  const crops: string[] = [];
  for (const bbox of bboxes) {
    const rawW = bbox.x2 - bbox.x1;
    const rawH = bbox.y2 - bbox.y1;
    if (
      !Number.isFinite(rawW) ||
      !Number.isFinite(rawH) ||
      rawW <= 0 ||
      rawH <= 0
    ) {
      crops.push(blankCropDataUrl(options.quality));
      continue;
    }

    const padding = Math.max(
      2,
      Math.round(Math.max(rawW, rawH) * options.paddingPct),
    );
    const x1 = Math.max(0, Math.min(img.width, bbox.x1 - padding));
    const y1 = Math.max(0, Math.min(img.height, bbox.y1 - padding));
    const x2 = Math.max(0, Math.min(img.width, bbox.x2 + padding));
    const y2 = Math.max(0, Math.min(img.height, bbox.y2 + padding));

    const sw = x2 - x1;
    const sh = y2 - y1;
    if (!Number.isFinite(sw) || !Number.isFinite(sh) || sw <= 0 || sh <= 0) {
      crops.push(blankCropDataUrl(options.quality));
      continue;
    }

    let scale = 1;
    const shortEdge = Math.min(sw, sh);
    if (shortEdge < MIN_CROP_EDGE) {
      scale = MIN_CROP_EDGE / shortEdge;
    }
    const longEdge = Math.max(sw, sh) * scale;
    if (longEdge > options.maxEdge) {
      scale *= options.maxEdge / longEdge;
    }

    const dw = Math.max(1, Math.round(sw * scale));
    const dh = Math.max(1, Math.round(sh * scale));

    canvas.width = dw;
    canvas.height = dh;
    // Transparent PNGs would otherwise turn black.
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, dw, dh);
    ctx.drawImage(img, x1, y1, sw, sh, 0, 0, dw, dh);
    crops.push(canvas.toDataURL("image/jpeg", options.quality));
  }

  return crops;
}

/** Split crops into index-preserving batches; the last batch may be partial. */
export function batchCrops(crops: string[], batchSize: number): CropBatch[] {
  if (crops.length === 0) return [];
  const safeSize = Number.isFinite(batchSize)
    ? Math.max(1, Math.floor(batchSize))
    : 1;
  const size = Math.min(crops.length, safeSize);

  const batches: CropBatch[] = [];
  for (let start = 0; start < crops.length; start += size) {
    const images = crops.slice(start, start + size);
    batches.push({ start, count: images.length, images });
  }
  return batches;
}
