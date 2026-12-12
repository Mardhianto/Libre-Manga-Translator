import * as ort from "onnxruntime-web/all";
import { downloadArtifactHF } from "../utils";
import { gpuEnabledFor } from "../gpu-runtime";
import { inpaintModelSpec } from "./models";
import {
  createLocalCanvas,
  drawClusterMask,
  mergeBubbleClusters,
  settleModelPatch,
  snapPatchDim,
  INPAINT_MASK_STROKE_WIDTH,
  INPAINT_MIN_PATCH_DIM,
  INPAINT_PATCH_BUCKET,
  INPAINT_PATCH_PAD,
  type ModelClusterRecord,
  type ModelPatchResult,
} from "./patch-plan";

let session: ort.InferenceSession | null = null;
let loadPromise: Promise<ort.InferenceSession | null> | null = null;
let lastAotError: string | null = null;
let sessionWasmFallback = false;

export const aotReady = (): boolean => !!session;
export const getLastAotError = (): string | null => lastAotError;

/** Cluster padding, shared with LaMa (24 px). */
export const AOT_PATCH_PAD = INPAINT_PATCH_PAD;
/** Dimension snapping bucket (64 px), shared with LaMa. */
export const AOT_PATCH_BUCKET = INPAINT_PATCH_BUCKET;
/** Degenerate crop floor (8 px), shared with LaMa. */
export const AOT_MIN_CROP_DIM = INPAINT_MIN_PATCH_DIM;
/** AOT requires at least 128 px on each model axis. */
export const AOT_MIN_MODEL_DIM = 128;
/** AOT's reference cap; longer clusters are downscaled for inference. */
export const AOT_MAX_MODEL_DIM = 1024;
/** AOT's `pad_mod`; every model axis must be a multiple of this. */
export const AOT_PAD_MOD = 8;
/** Mask stroke expansion (4 px), shared with LaMa. */
export const AOT_MASK_STROKE_WIDTH = INPAINT_MASK_STROKE_WIDTH;

export interface AotPatchPlan {
  /** Full-resolution padded canvas size (64 px buckets, >= 128). */
  patchW: number;
  patchH: number;
  /** Inference size after the 1024 px cap, multiple of 8. */
  modelW: number;
  modelH: number;
  /** Horizontal downscale applied before inference; 1 when untouched. */
  scale: number;
}

function clampModelDim(value: number): number {
  const snapped = Math.round(value / AOT_PAD_MOD) * AOT_PAD_MOD;
  return Math.min(AOT_MAX_MODEL_DIM, Math.max(AOT_MIN_MODEL_DIM, snapped));
}

/**
 * AOT size contract: pad to 64 px buckets with a 128 px floor (which also
 * satisfies `pad_mod = 8`), then cap the longer axis at 1024.
 */
export function planAotPatchSize(
  cropW: number,
  cropH: number,
): AotPatchPlan {
  const patchW = snapPatchDim(cropW, AOT_MIN_MODEL_DIM, AOT_PATCH_BUCKET);
  const patchH = snapPatchDim(cropH, AOT_MIN_MODEL_DIM, AOT_PATCH_BUCKET);
  const longest = Math.max(patchW, patchH);
  const scale = Math.min(1, AOT_MAX_MODEL_DIM / longest);
  const modelW = clampModelDim(patchW * scale);
  const modelH = clampModelDim(patchH * scale);
  return { patchW, patchH, modelW, modelH, scale };
}

export interface AotInputTensors {
  image: Float32Array;
  mask: Float32Array;
}

/**
 * Encode one patch for AOT: RGB in NCHW `[-1,1]`, hole pixels zeroed *after*
 * normalization, mask binarized to 0/1.
 */
export function encodeAotInput(
  rgba: Uint8ClampedArray | Uint8Array,
  holes: Uint8Array,
  w: number,
  h: number,
): AotInputTensors {
  const plane = w * h;
  const image = new Float32Array(3 * plane);
  const mask = new Float32Array(plane);

  for (let p = 0; p < plane; p++) {
    const m = holes[p] ? 1 : 0;
    mask[p] = m;
    if (m) continue; // holes stay 0.0 in normalized space, not black -1.0
    const off = p * 4;
    const open = 1 - m;
    image[p] = (rgba[off] / 127.5 - 1) * open;
    image[plane + p] = (rgba[off + 1] / 127.5 - 1) * open;
    image[plane * 2 + p] = (rgba[off + 2] / 127.5 - 1) * open;
  }

  return { image, mask };
}

/** Decode AOT's `[-1,1]` output to RGBA in 0..255. */
export function decodeAotOutput(
  values: ArrayLike<number>,
  w: number,
  h: number,
): Uint8ClampedArray {
  const plane = w * h;
  const out = new Uint8ClampedArray(plane * 4);
  for (let p = 0; p < plane; p++) {
    const off = p * 4;
    out[off] = Math.round((values[p] + 1) * 127.5);
    out[off + 1] = Math.round((values[plane + p] + 1) * 127.5);
    out[off + 2] = Math.round((values[plane * 2 + p] + 1) * 127.5);
    out[off + 3] = 255;
  }
  return out;
}

/**
 * Copy the cluster crop into the padded patch and replicate the right/bottom
 * edge, so the model never sees transparent black as invented context.
 */
function fillPatch(
  patchCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  canvas: HTMLCanvasElement,
  x0: number,
  y0: number,
  pw: number,
  ph: number,
  patchW: number,
  patchH: number,
): void {
  patchCtx.imageSmoothingEnabled = false;
  patchCtx.drawImage(canvas, x0, y0, pw, ph, 0, 0, pw, ph);
  if (patchW > pw) {
    patchCtx.drawImage(canvas, x0 + pw - 1, y0, 1, ph, pw, 0, patchW - pw, ph);
  }
  if (patchH > ph) {
    patchCtx.drawImage(canvas, x0, y0 + ph - 1, pw, 1, 0, ph, pw, patchH - ph);
  }
  if (patchW > pw && patchH > ph) {
    patchCtx.drawImage(
      canvas,
      x0 + pw - 1,
      y0 + ph - 1,
      1,
      1,
      pw,
      ph,
      patchW - pw,
      patchH - ph,
    );
  }
}

function resizeCanvas(
  source: HTMLCanvasElement | OffscreenCanvas,
  w: number,
  h: number,
): HTMLCanvasElement | OffscreenCanvas {
  const out = createLocalCanvas(w, h);
  const outCtx = (out as any).getContext("2d", {
    willReadFrequently: true,
  }) as CanvasRenderingContext2D;
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = "high";
  const src = source as CanvasImageSource;
  outCtx.drawImage(src, 0, 0, source.width, source.height, 0, 0, w, h);
  return out;
}

export async function renderAotPatches(
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  bboxes: Bbox[],
): Promise<ModelPatchResult> {
  const records: ModelClusterRecord[] = [];
  const settle = (error: string | null): ModelPatchResult =>
    settleModelPatch("aot", records, bboxes.length, error);

  const ready = await ensureAot();
  if (!ready || !session) {
    lastAotError = "AOT-GAN session not ready";
    return settle(lastAotError);
  }
  lastAotError = null;

  if (bboxes.length === 0) {
    return settle(null);
  }

  const boxes = mergeBubbleClusters(bboxes, AOT_PATCH_PAD);

  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    const x0 = Math.max(0, Math.floor(b.minX - AOT_PATCH_PAD));
    const y0 = Math.max(0, Math.floor(b.minY - AOT_PATCH_PAD));
    const x1 = Math.min(canvas.width, Math.ceil(b.maxX + AOT_PATCH_PAD));
    const y1 = Math.min(canvas.height, Math.ceil(b.maxY + AOT_PATCH_PAD));

    const pw = x1 - x0;
    const ph = y1 - y0;
    if (pw < AOT_MIN_CROP_DIM || ph < AOT_MIN_CROP_DIM) {
      records.push({
        cluster: i,
        indices: [...b.indices],
        ms: 0,
        outcome: "skipped-size",
      });
      continue;
    }

    const tPatch = performance.now();
    const patchMs = () => Math.round(performance.now() - tPatch);
    const plan = planAotPatchSize(pw, ph);

    const patchCanvas = createLocalCanvas(plan.patchW, plan.patchH);
    const patchCtx = (patchCanvas as any).getContext("2d", {
      willReadFrequently: true,
    }) as CanvasRenderingContext2D;
    fillPatch(patchCtx, canvas, x0, y0, pw, ph, plan.patchW, plan.patchH);

    const maskCanvas = createLocalCanvas(plan.patchW, plan.patchH);
    const maskCtx = (maskCanvas as any).getContext("2d", {
      willReadFrequently: true,
    }) as CanvasRenderingContext2D;
    drawClusterMask(
      maskCtx,
      bboxes,
      b.indices,
      x0,
      y0,
      AOT_MASK_STROKE_WIDTH,
    );

    // Inference input: the 1024-capped size, or the patch itself when it fits.
    const inferenceCanvas =
      plan.modelW === plan.patchW && plan.modelH === plan.patchH
        ? patchCanvas
        : resizeCanvas(patchCanvas, plan.modelW, plan.modelH);
    const inferenceMaskCanvas =
      plan.modelW === plan.patchW && plan.modelH === plan.patchH
        ? maskCanvas
        : resizeCanvas(maskCanvas, plan.modelW, plan.modelH);

    const inferenceCtx = (inferenceCanvas as any).getContext("2d", {
      willReadFrequently: true,
    }) as CanvasRenderingContext2D;
    const inferenceMaskCtx = (inferenceMaskCanvas as any).getContext("2d", {
      willReadFrequently: true,
    }) as CanvasRenderingContext2D;
    const modelRgba = inferenceCtx.getImageData(
      0,
      0,
      plan.modelW,
      plan.modelH,
    ).data;
    const modelMask = inferenceMaskCtx.getImageData(
      0,
      0,
      plan.modelW,
      plan.modelH,
    ).data;

    const plane = plan.modelW * plan.modelH;
    const holes = new Uint8Array(plane);
    for (let p = 0; p < plane; p++) {
      // Re-binarize after any bilinear downscale: a softened stroke must not
      // turn into a partial hole.
      holes[p] = modelMask[p * 4] >= 127 ? 1 : 0;
    }
    const { image, mask } = encodeAotInput(
      modelRgba,
      holes,
      plan.modelW,
      plan.modelH,
    );

    let imageTensor: ort.Tensor | null = null;
    let maskTensor: ort.Tensor | null = null;
    let outTensor: ort.Tensor | null = null;

    try {
      imageTensor = new ort.Tensor("float32", image, [
        1,
        3,
        plan.modelH,
        plan.modelW,
      ]);
      maskTensor = new ort.Tensor("float32", mask, [
        1,
        1,
        plan.modelH,
        plan.modelW,
      ]);

      const inNames = session.inputNames;
      const feeds: Record<string, ort.Tensor> = {
        [inNames[0] ?? "image"]: imageTensor,
        [inNames[1] ?? "mask"]: maskTensor,
      };

      let outputs: Record<string, ort.Tensor>;
      try {
        outputs = await session.run(feeds);
      } catch (runErr) {
        // WebGPU kernels can throw at run() even when create() succeeded.
        // Rebuild once on WASM and retry this patch.
        const retried = await fallbackAotToWasm();
        if (!retried || !session) throw runErr;
        const retryIn = session.inputNames;
        const retryFeeds: Record<string, ort.Tensor> = {
          [retryIn[0] ?? "image"]: imageTensor,
          [retryIn[1] ?? "mask"]: maskTensor,
        };
        outputs = await session.run(retryFeeds);
      }

      const outName = session.outputNames[0];
      outTensor = outputs[outName];
      const outData = (await outTensor.getData()) as Float32Array;
      const dims = outTensor.dims;
      const rawOutH =
        dims.length >= 2 ? Number(dims[dims.length - 2]) : plan.modelH;
      const rawOutW =
        dims.length >= 2 ? Number(dims[dims.length - 1]) : plan.modelW;
      const outH = rawOutH > 0 ? rawOutH : plan.modelH;
      const outW = rawOutW > 0 ? rawOutW : plan.modelW;

      // Decode at the model's own output size, then resize back to the padded
      // patch before compositing.
      const decodedCanvas = createLocalCanvas(outW, outH);
      const decodedCtx = (decodedCanvas as any).getContext("2d", {
        willReadFrequently: true,
      }) as CanvasRenderingContext2D;
      const decoded = decodeAotOutput(outData, outW, outH);
      const decodedImageData = new ImageData(outW, outH);
      decodedImageData.data.set(decoded);
      decodedCtx.putImageData(decodedImageData, 0, 0);

      const fullOutCanvas = createLocalCanvas(plan.patchW, plan.patchH);
      const fullOutCtx = (fullOutCanvas as any).getContext("2d", {
        willReadFrequently: true,
      }) as CanvasRenderingContext2D;
      fullOutCtx.imageSmoothingEnabled = true;
      fullOutCtx.imageSmoothingQuality = "high";
      fullOutCtx.drawImage(
        decodedCanvas as unknown as CanvasImageSource,
        0,
        0,
        outW,
        outH,
        0,
        0,
        plan.patchW,
        plan.patchH,
      );

      // Composite only masked pixels inside the original crop.
      const currentPatch = ctx.getImageData(x0, y0, pw, ph);
      const generatedPatch = fullOutCtx.getImageData(0, 0, pw, ph);
      const localMask = maskCtx.getImageData(0, 0, pw, ph);
      for (let p = 0; p < currentPatch.data.length; p += 4) {
        if (localMask.data[p] < 127) continue;
        currentPatch.data[p] = generatedPatch.data[p];
        currentPatch.data[p + 1] = generatedPatch.data[p + 1];
        currentPatch.data[p + 2] = generatedPatch.data[p + 2];
      }
      ctx.putImageData(currentPatch, x0, y0);

      records.push({
        cluster: i,
        indices: [...b.indices],
        ms: patchMs(),
        outcome: "painted",
      });
    } catch (err) {
      lastAotError = (err as Error)?.message ?? String(err);
      records.push({
        cluster: i,
        indices: [...b.indices],
        ms: patchMs(),
        outcome: "failed",
      });
      console.warn(
        `[inpaint] AOT-GAN patch ${i + 1}/${boxes.length} failed:`,
        err,
      );
      return settle(lastAotError);
    } finally {
      imageTensor?.dispose?.();
      maskTensor?.dispose?.();
      outTensor?.dispose?.();
    }
  }

  return settle(null);
}

export async function ensureAot(): Promise<boolean> {
  if (session) return true;
  if (!loadPromise) {
    loadPromise = (async () => {
      try {
        const spec = inpaintModelSpec("aot");
        // The effective provider is logged once by `downloadArtifactHF`.
        session = await downloadArtifactHF(
          spec.repo,
          spec.path as `${string}.onnx`,
          false,
          { gpu: gpuEnabledFor("inpaint") },
        );
      } catch (err) {
        console.warn("LMT: AOT-GAN inpainter model unavailable:", err);
        session = null;
      } finally {
        loadPromise = null;
      }
      return session;
    })();
  }
  await loadPromise;
  return !!session;
}

/**
 * Rebuild the session forced onto WASM CPU after a WebGPU run() throw.
 * Retried once per release cycle; returns true when a WASM session exists.
 */
async function fallbackAotToWasm(): Promise<boolean> {
  if (sessionWasmFallback) return !!session;
  sessionWasmFallback = true;
  console.warn("[inpaint] AOT-GAN WebGPU run failed, rebuilding session on WASM");
  await releaseAot();
  session = null;
  loadPromise = (async () => {
    try {
      const spec = inpaintModelSpec("aot");
      session = await downloadArtifactHF(
        spec.repo,
        spec.path as `${string}.onnx`,
        false,
        { gpu: false },
      );
      console.info("[inpaint] AOT-GAN WASM fallback session ready");
    } catch (err) {
      console.warn("LMT: AOT-GAN WASM fallback unavailable:", err);
      session = null;
    } finally {
      loadPromise = null;
    }
    return session;
  })();
  await loadPromise;
  return !!session;
}

export async function releaseAot(): Promise<void> {
  if (session) {
    try {
      await session.release();
    } catch (e) {
      console.warn("LMT: error releasing AOT-GAN session:", e);
    }
    session = null;
  }
  // A released session must be allowed to try GPU again (hardware toggle).
  sessionWasmFallback = false;
}
