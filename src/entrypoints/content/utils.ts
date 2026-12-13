import { env } from "@/lib/env";
import { DefaultConfig } from "@/lib/configs";
import { fetchAsImageBitmap } from "@/lib/utils";
import {
  normalizeInpaintMethod,
  type InpaintRegionResult,
} from "@/lib/inpaint/ladder";
import {
  normalizeInpaintModel,
  type InpaintModel,
} from "@/lib/inpaint/types";
import {
  imageToBase64,
  exportCanvasToJpeg,
  BUNDLED_FONT_STACKS,
  resolveFontStack,
  sampleRegionAvg,
  inpaintBbox,
  inpaintLocal,
  wrapText,
  drawFittedText,
  type MangaTargetElement,
} from "@/lib/canvas";

export {
  fetchAsImageBitmap,
  imageToBase64,
  exportCanvasToJpeg,
  BUNDLED_FONT_STACKS,
  resolveFontStack,
  sampleRegionAvg,
  inpaintBbox,
  inpaintLocal,
  wrapText,
  drawFittedText,
  type MangaTargetElement,
};

/**
 * Request inpainting from the offscreen document.
 * Method selection is user-configurable via `sync:inpaint-method`:
 *   "fast"    → model-free ladder: per-region fitted mask, planar fill ->
 *              denoise -> Telea, each rung decline-gated (default).
 *   "quality" → standalone neural pass per region (`sync:inpaint-model`:
 *              LaMa by default, AOT-GAN optional), falling back into the Fast
 *              ladder where the model declines.
 * Legacy stored values ("auto", "telea", old edge-blend "fast") all read as
 * "fast"; unknown model values read as LaMa. Falls back to local pixel-buffer
 * inpainting if offscreen fails or times out. Returns the inpainted data URL,
 * which pipeline produced it ("fast" | "quality" | "fallback"), and per-region
 * provenance.
 */
export async function inpaintImage(
  imageSrc: string,
  bboxes: Bbox[],
): Promise<{
  url: string;
  method: "fast" | "quality" | "fallback";
  model?: InpaintModel;
  regions?: InpaintRegionResult[];
  error?: string;
}> {
  const method = normalizeInpaintMethod(
    await storage.getItem<string>("sync:inpaint-method"),
  );
  const model = normalizeInpaintModel(
    await storage.getItem<string>("sync:inpaint-model"),
  );
  const alwaysInpaint =
    (await storage.getItem<boolean>("sync:always-inpaint")) ??
    DefaultConfig.alwaysInpaint;

  // No client-side race here on purpose: heavy jobs queue behind the
  // unified backend limiter, and the backend owns the execution budget
  // (180s, quality max(300s, n*60s)). A local timeout would false-fire
  // during queue wait and fall back to main-thread inpaint.
  try {
    const response = await browser.runtime.sendMessage({
      type: "INPAINT_IMAGE",
      data: { src: imageSrc, bboxes, method, model, alwaysInpaint },
    });

    if (response?.error) throw new Error(response.error);

    const result = response as {
      url?: string;
      regions?: InpaintRegionResult[];
    };
    if (!result?.url) throw new Error("inpaint returned no image");
    return {
      url: result.url,
      method,
      model: method === "quality" ? model : undefined,
      regions: result.regions,
    };
  } catch (err) {
    const message = (err as Error).message;
    console.warn(
      "LMT: Offscreen inpainting failed, falling back to local pixel-buffer:",
      message,
    );
    const url = await inpaintLocal(imageSrc, bboxes);
    return { url, method: "fallback", error: message };
  }
}

/**
 * Draw translations onto an already-inpainted canvas/image.
 * Takes an inpainted base image and adds text overlays.
 */
export async function drawTranslations(
  inpaintedSrc: string,
  bboxes: Bbox[],
  translations: Translations,
): Promise<string> {
  const fontStack = await resolveFontStack();

  const bitmap = await fetchAsImageBitmap(inpaintedSrc);

  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;

  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();

  for (let i = 0; i < bboxes.length; i++) {
    const text = translations[i];
    if (text) {
      await drawFittedText(ctx, text, bboxes[i], fontStack);
    }
  }

  return canvas.toDataURL("image/png");
}

/**
 * Legacy wrapper: inpaint + draw text in one call.
 * Kept for backward compatibility. New code should use inpaintImage + drawTranslations separately.
 * Only regions with text get inpainted - empty/skipped ones keep their original pixels.
 */
export async function repaintWithTranslations(
  imageSrc: string,
  bboxes: Bbox[],
  translations: Translations,
): Promise<string> {
  const paintable = bboxes.filter((_, i) => translations[i]);
  const { url } = await inpaintImage(imageSrc, paintable);
  return drawTranslations(url, bboxes, translations);
}

/**
 * Resize the overlay wrapper to the live image's rendered box and notify
 * the Overlay (frozen mount-time geometry goes stale when readers re-layout
 * on page change — the translated copy then renders smaller/offset).
 * Returns false when the image has no usable layout yet.
 */
export function syncWrapperGeometry(
  wrapper: HTMLElement,
  img: MangaTargetElement,
): boolean {
  const rect = img.getBoundingClientRect();
  const naturalW = "naturalWidth" in img ? img.naturalWidth : img.width;
  const naturalH = "naturalHeight" in img ? img.naturalHeight : img.height;
  if (
    rect.width <= 0 ||
    rect.height <= 0 ||
    !naturalW ||
    !naturalH
  ) {
    return false;
  }
  const current = wrapper.getBoundingClientRect();
  if (
    Math.abs(current.width - rect.width) < 0.5 &&
    Math.abs(current.height - rect.height) < 0.5
  ) {
    return true;
  }
  wrapper.style.width = `${rect.width}px`;
  wrapper.style.height = `${rect.height}px`;
  wrapper.dispatchEvent(
    new CustomEvent("lmt:geometry-change", {
      detail: {
        scaleX: rect.width / naturalW,
        scaleY: rect.height / naturalH,
        width: rect.width,
        height: rect.height,
      },
      bubbles: true,
    }),
  );
  return true;
}

/**
 * Find the page's live copy of the source we are overlaying.
 *
 * The fast path is a CSS attribute selector, but only for short, plain URLs:
 * a `data:` source is enormous and a `canvas:`/`blob:` source names no element
 * at all, so building `img[src="…"]` for them either throws or matches nothing
 * (LMT-034). Those fall back to comparing `src` directly.
 */
function findLiveSourceElement(
  originalSrc: string,
  wrapper: HTMLElement,
): HTMLImageElement | null {
  const selectorSafe =
    /^https?:\/\//i.test(originalSrc) &&
    originalSrc.length < 2048 &&
    !/["\\]/.test(originalSrc);

  const candidates: HTMLImageElement[] = [];
  if (selectorSafe) {
    try {
      candidates.push(
        ...document.querySelectorAll<HTMLImageElement>(
          `img[src="${originalSrc.replace(/"/g, '\\"')}"]`,
        ),
      );
    } catch {
      // Malformed selector for this particular URL: use the scan below.
    }
  }

  if (!candidates.length) {
    for (const img of document.querySelectorAll<HTMLImageElement>("img")) {
      if (img.src === originalSrc || img.getAttribute("src") === originalSrc) {
        candidates.push(img);
      }
    }
  }

  return candidates.find((img) => img.parentElement !== wrapper) ?? null;
}

export function createImageObservers(
  originalSrc: string,
  wrapper: HTMLElement,
) {
  // Syncs wrapper visibility to whatever img or canvas is currently inside it
  const styleObserver = new MutationObserver(() => {
    const el = wrapper.querySelector<HTMLElement>("img, canvas");
    if (el) wrapper.style.display = el.style.display;
  });

  // Keeps the fixed-px wrapper glued to the live image's rendered box.
  // Reader re-layouts (page change, zoom, container resize) otherwise leave
  // a stale-sized overlay showing a smaller/offset translated copy.
  // Epsilon-guarded: setting wrapper = img rect converges, so no loop.
  let sizeRaf = 0;
  const sizeObserver = new ResizeObserver(() => {
    if (sizeRaf) return;
    sizeRaf = requestAnimationFrame(() => {
      sizeRaf = 0;
      const el = wrapper.querySelector<MangaTargetElement>("img, canvas");
      if (el) syncWrapperGeometry(wrapper, el);
    });
  });

  const observeLiveImg = () => {
    sizeObserver.disconnect();
    const el = wrapper.querySelector<MangaTargetElement>("img, canvas");
    if (el) sizeObserver.observe(el);
  };

  // Re-attaches wrapper when SPA website remounts a fresh img element
  const domObserver = new MutationObserver(() => {
    // `img[src="…"]` is only safe for short, selector-clean URLs. A data: URL
    // is megabytes of base64, and a canvas has no img at all — building the
    // selector for those either throws or matches nothing, so the wrapper was
    // never re-attached and the page kept showing its untranslated copy
    // (LMT-034). Fall back to identity/`src` comparison for those.
    const freshImg = findLiveSourceElement(originalSrc, wrapper);
    if (!freshImg) return;

    domObserver.disconnect();

    wrapper.querySelectorAll("img, canvas").forEach((el) => el.remove());

    freshImg.insertAdjacentElement("beforebegin", wrapper);
    wrapper.appendChild(freshImg);

    wrapper.style.display =
      freshImg.style.display || getComputedStyle(freshImg).display;

    // Fresh element, possibly not laid out yet: sync now, and again on load.
    if (!syncWrapperGeometry(wrapper, freshImg) && !freshImg.complete) {
      freshImg.addEventListener(
        "load",
        () => syncWrapperGeometry(wrapper, freshImg),
        { once: true },
      );
    }
    observeLiveImg();

    styleObserver.disconnect();
    styleObserver.observe(freshImg, {
      attributes: true,
      attributeFilter: ["style"],
    });

    domObserver.observe(document.body, { childList: true, subtree: true });
  });

  observeLiveImg();

  return { styleObserver, domObserver, sizeObserver };
}

/**
 * 32-bit FNV-1a hash returned as 8-character hex string.
 * Used for deterministic cache keying and image src identification.
 */
export function quickHash(str: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

/**
 * Resolves a reliable page number when URL regex returns 0 (e.g. MangaFire, Comix).
 * 1. Image URL pathname / filename (e.g. /page-003.jpg, /03.webp, ?page=3)
 * 2. DOM data attributes (data-page, data-number, data-index, id="page-N")
 * 3. Ordinal index among manga images on the page
 */
export function resolveImagePageIndex(
  img: MangaTargetElement,
  srcUrl: string,
  urlPageIndex: number,
): number {
  if (urlPageIndex > 0) return urlPageIndex;

  // 1. Try image URL pathname / filename
  if (srcUrl && !srcUrl.startsWith("data:") && !srcUrl.startsWith("blob:")) {
    try {
      const base =
        typeof window !== "undefined" && window.location?.href
          ? window.location.href
          : "https://localhost/";
      const parsed = new URL(srcUrl, base);
      const filename = parsed.pathname.split("/").pop() || "";
      const cleanName = filename.replace(/\.[a-z0-9]+$/i, "");
      const match =
        cleanName.match(/(?:page|p|img)?[-_]?(\d+)$/i) ||
        parsed.search.match(/[?&](?:page|p|index)=(\d+)/i);
      if (match) {
        const num = parseInt(match[1], 10);
        if (!isNaN(num) && num > 0) return num;
      }
    } catch {
      // Ignore URL parse errors
    }
  }

  // 2. Try DOM data attributes on img or parent containers
  const attrTargets = [
    img,
    img.closest("[data-page], [data-number], [data-index], [id*='page']"),
  ];
  for (const target of attrTargets) {
    if (!target) continue;
    const rawVal =
      target.getAttribute("data-page") ||
      target.getAttribute("data-number") ||
      target.getAttribute("data-index") ||
      target.id?.match(/page[-_]?(\d+)/i)?.[1];
    if (rawVal) {
      const num = parseInt(rawVal, 10);
      if (!isNaN(num) && num >= 0) return num;
    }
  }

  // 3. Positional index among manga images on the page
  try {
    const allImgs = Array.from(document.querySelectorAll<MangaTargetElement>("img, canvas")).filter(
      (el) => {
        const naturalW = "naturalWidth" in el ? el.naturalWidth : el.width;
        const naturalH = "naturalHeight" in el ? el.naturalHeight : el.height;
        return naturalW >= 260 && naturalH >= 260;
      },
    );
    const idx = allImgs.indexOf(img);
    if (idx >= 0) return idx + 1;
  } catch {
    // Ignore
  }

  return 0;
}
