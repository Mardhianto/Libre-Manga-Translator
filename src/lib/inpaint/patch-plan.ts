/**
 * Cluster mechanics shared by the two Quality inpainters (LaMa and AOT-GAN).
 *
 * Both models consume one patch per merged bubble cluster and paint only the
 * pixels covered by the box rects plus a stroke. Extracting that geometry
 * keeps the two wrappers from drifting apart — and keeps the provenance types
 * model-agnostic.
 */
import type { InpaintModel } from "./types";

/** Padding margin around each speech-bubble component, px (XianScan pad). */
export const INPAINT_PATCH_PAD = 24;
/** Dimension snapping bucket, px (GPU shader-recompile guard). */
export const INPAINT_PATCH_BUCKET = 64;
/** Stroke expansion that swallows character anti-aliasing edges, px. */
export const INPAINT_MASK_STROKE_WIDTH = 4;
/** A patch smaller than this is not worth a model run, in either dimension. */
export const INPAINT_MIN_PATCH_DIM = 8;

export interface BoundingBoxCluster {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  indices: number[];
}

export type ModelClusterOutcome = "painted" | "skipped-size" | "failed";

/**
 * What a model actually did to one cluster. Clustering merges nearby boxes,
 * so a cluster can own several bbox indices — the unit the model paints is the
 * cluster, and its measured time is never divided across the boxes.
 */
export interface ModelClusterRecord {
  cluster: number;
  /** bbox indices this cluster covers. */
  indices: number[];
  /** Measured wall time for this cluster; 0 when it was never attempted. */
  ms: number;
  outcome: ModelClusterOutcome;
}

export interface ModelPatchResult {
  /** Which Quality model produced (or failed to produce) these records. */
  model: InpaintModel;
  /** False when a cluster threw; size-skipped clusters are not a failure. */
  success: boolean;
  error: string | null;
  /** Recorded clusters, in attempt order. Clusters after an abort are absent. */
  clusters: ModelClusterRecord[];
  /** bbox indices the model repainted. */
  painted: number[];
  /** Every other index: size-skipped, failed, or never attempted. */
  uncovered: number[];
}

/** OffscreenCanvas when available, else a DOM canvas (same as LaMa always did). */
export function createLocalCanvas(
  w: number,
  h: number,
): HTMLCanvasElement | OffscreenCanvas {
  if (typeof OffscreenCanvas !== "undefined") {
    return new OffscreenCanvas(w, h);
  }
  if (typeof document !== "undefined") {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }
  throw new Error("No canvas implementation available");
}

/**
 * Group text boxes that belong to the same bubble component: each box is
 * padded by `padPx`, so boxes up to 2 × padPx apart merge.
 */
export function mergeBubbleClusters(
  bboxes: Bbox[],
  padPx = INPAINT_PATCH_PAD,
): BoundingBoxCluster[] {
  const boxes: BoundingBoxCluster[] = bboxes.map((b, idx) => ({
    minX: b.x1,
    minY: b.y1,
    maxX: b.x2,
    maxY: b.y2,
    indices: [idx],
  }));

  let merged = true;
  while (merged) {
    merged = false;
    for (let i = 0; i < boxes.length; i++) {
      for (let j = i + 1; j < boxes.length; j++) {
        const a = boxes[i];
        const b = boxes[j];
        const intersects = !(
          a.maxX + padPx < b.minX - padPx ||
          a.minX - padPx > b.maxX + padPx ||
          a.maxY + padPx < b.minY - padPx ||
          a.minY - padPx > b.maxY + padPx
        );
        if (intersects) {
          boxes[i] = {
            minX: Math.min(a.minX, b.minX),
            minY: Math.min(a.minY, b.minY),
            maxX: Math.max(a.maxX, b.maxX),
            maxY: Math.max(a.maxY, b.maxY),
            indices: [...a.indices, ...b.indices],
          };
          boxes.splice(j, 1);
          merged = true;
          break;
        }
      }
      if (merged) break;
    }
  }
  return boxes;
}

/**
 * Painted-ness is derived from the records, never asserted, so an aborted
 * loop cannot report a region as covered that the model never saw.
 */
export function settleModelPatch(
  model: InpaintModel,
  records: ModelClusterRecord[],
  bboxCount: number,
  error: string | null,
): ModelPatchResult {
  const painted: number[] = [];
  for (const r of records) {
    if (r.outcome === "painted") painted.push(...r.indices);
  }
  const covered = new Set(painted);
  return {
    model,
    success: error === null,
    error,
    clusters: records,
    painted,
    uncovered: Array.from({ length: bboxCount }, (_, i) => i).filter(
      (i) => !covered.has(i),
    ),
  };
}

/** Snap a patch dimension up to the next `bucket` multiple, with a floor. */
export function snapPatchDim(
  value: number,
  floor = INPAINT_PATCH_BUCKET,
  bucket = INPAINT_PATCH_BUCKET,
): number {
  return Math.max(floor, Math.ceil(value / bucket) * bucket);
}

/**
 * Draw the model mask: solid black, white for the cluster's bbox rects with a
 * stroke expansion. `x0`/`y0` are the patch origin in page coordinates.
 */
export function drawClusterMask(
  maskCtx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D,
  bboxes: Bbox[],
  indices: number[],
  x0: number,
  y0: number,
  strokeWidth = INPAINT_MASK_STROKE_WIDTH,
): void {
  maskCtx.fillStyle = "black";
  maskCtx.fillRect(0, 0, maskCtx.canvas.width, maskCtx.canvas.height);

  maskCtx.fillStyle = "white";
  maskCtx.strokeStyle = "white";
  maskCtx.lineWidth = strokeWidth;
  maskCtx.lineJoin = "round";
  maskCtx.lineCap = "round";

  for (const idx of indices) {
    const bbox = bboxes[idx];
    const bx = bbox.x1 - x0;
    const by = bbox.y1 - y0;
    const bw = Math.max(1, bbox.x2 - bbox.x1);
    const bh = Math.max(1, bbox.y2 - bbox.y1);

    maskCtx.beginPath();
    maskCtx.rect(bx, by, bw, bh);
    maskCtx.fill();
    maskCtx.stroke();
  }
}
