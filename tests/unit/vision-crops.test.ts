import { describe, expect, it } from "bun:test";
import {
  VISION_BATCH_API,
  VISION_BATCH_LOCAL,
  batchCrops,
} from "../../src/lib/vision/crops";

describe("batchCrops", () => {
  const crops = ["a", "b", "c", "d", "e", "f", "g"];

  it("returns no batches for no crops", () => {
    expect(batchCrops([], VISION_BATCH_API)).toEqual([]);
  });

  it("keeps global start indices and image order", () => {
    expect(batchCrops(crops, 3)).toEqual([
      { start: 0, count: 3, images: ["a", "b", "c"] },
      { start: 3, count: 3, images: ["d", "e", "f"] },
      { start: 6, count: 1, images: ["g"] },
    ]);
  });

  it("keeps a page smaller than one batch together", () => {
    expect(batchCrops(["a", "b"], VISION_BATCH_API)).toEqual([
      { start: 0, count: 2, images: ["a", "b"] },
    ]);
  });

  it("does not mutate the input array", () => {
    const input = [...crops];
    batchCrops(input, 2);
    expect(input).toEqual(crops);
  });

  it("clamps invalid or fractional batch sizes to at least one", () => {
    expect(batchCrops(["a", "b"], 0)[0]).toEqual({
      start: 0,
      count: 1,
      images: ["a"],
    });
    expect(batchCrops(["a", "b"], 1.9)[0].count).toBe(1);
    expect(batchCrops(["a", "b"], Number.NaN)[0].count).toBe(1);
    expect(batchCrops(["a", "b"], Number.POSITIVE_INFINITY)[0].count).toBe(1);
  });

  it("pins the documented per-backend batch sizes", () => {
    // A local Phi-3.5-vision crop is ~1.8-2.5k tokens (WebLLM HD tiles), so
    // two crops plus the prompt overflowed the 4096-token window. API servers
    // have a larger window and can take six.
    expect(VISION_BATCH_LOCAL).toBe(1);
    expect(VISION_BATCH_API).toBe(6);
    expect(batchCrops(new Array(13).fill("x"), VISION_BATCH_LOCAL)).toHaveLength(13);
    expect(batchCrops(new Array(13).fill("x"), VISION_BATCH_API)).toHaveLength(3);
  });
});
