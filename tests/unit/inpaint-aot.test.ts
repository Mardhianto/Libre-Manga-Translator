import { describe, it, expect } from "bun:test";
import { normalizeInpaintModel } from "../../src/lib/inpaint/types";
import { inpaintModelSpec, INPAINT_MODELS } from "../../src/lib/inpaint/models";
import { inpaintDownloadJob } from "../../src/lib/download-client";
import {
  planAotPatchSize,
  encodeAotInput,
  decodeAotOutput,
  AOT_MIN_MODEL_DIM,
  AOT_MAX_MODEL_DIM,
  AOT_PAD_MOD,
} from "../../src/lib/inpaint/aot";

describe("AOT-GAN inpainting", () => {
  describe("model normalization", () => {
    it("normalizes unknown values to lama", () => {
      expect(normalizeInpaintModel(null)).toBe("lama");
      expect(normalizeInpaintModel(undefined)).toBe("lama");
      expect(normalizeInpaintModel("")).toBe("lama");
      expect(normalizeInpaintModel("unknown")).toBe("lama");
    });

    it("preserves valid model values", () => {
      expect(normalizeInpaintModel("lama")).toBe("lama");
      expect(normalizeInpaintModel("aot")).toBe("aot");
    });
  });

  describe("model registry", () => {
    it("AOT spec has correct download key and size label", () => {
      const spec = inpaintModelSpec("aot");
      expect(spec.id).toBe("aot");
      expect(spec.label).toBe("AOT-GAN");
      expect(spec.sizeLabel).toBe("~22 MB");
      expect(spec.downloadKey).toBe("inpaint:aot");
    });

    it("AOT repo is repo-id + filename", () => {
      const spec = inpaintModelSpec("aot");
      expect(spec.repo).toBe("ogkalu/aot-inpainting");
      expect(spec.path).toBe("aot.onnx");
      expect(spec.path).not.toMatch(/^https?:\/\//);
    });

    it("LaMa spec still works", () => {
      const spec = inpaintModelSpec("lama");
      expect(spec.id).toBe("lama");
      expect(spec.label).toBe("LaMa");
      expect(spec.downloadKey).toBe("inpaint:lama");
    });

    it("inpaintDownloadJob resolves AOT spec", () => {
      const job = inpaintDownloadJob("aot");
      expect(job.key).toBe("inpaint:aot");
      expect(job.files).toHaveLength(1);
      expect(job.files[0].repo).toBe("ogkalu/aot-inpainting");
      expect(job.files[0].path).toBe("aot.onnx");
      expect(job.files[0].label).toContain("AOT-GAN");
    });
  });

  describe("patch size planning", () => {
    it("snaps to 64 px buckets with a 128 px floor", () => {
      expect(planAotPatchSize(50, 50)).toEqual({
        patchW: 128,
        patchH: 128,
        modelW: 128,
        modelH: 128,
        scale: 1,
      });
      expect(planAotPatchSize(100, 100)).toEqual({
        patchW: 128,
        patchH: 128,
        modelW: 128,
        modelH: 128,
        scale: 1,
      });
    });

    it("snaps mid-size crops up to the next bucket", () => {
      expect(planAotPatchSize(200, 150)).toEqual({
        patchW: 256,
        patchH: 192,
        modelW: 256,
        modelH: 192,
        scale: 1,
      });
    });

    it("caps the longer axis at 1024 and scales both down", () => {
      const plan = planAotPatchSize(1500, 800);
      expect(plan.patchW).toBe(1536); // ceil(1500/64)*64
      expect(plan.patchH).toBe(832); // ceil(800/64)*64
      expect(plan.modelW).toBe(1024); // clamped
      expect(plan.modelH).toBe(552); // scaled down proportionally, snapped to mod 8
      expect(plan.scale).toBeLessThan(1);
    });

    it("model dimensions are always multiples of 8", () => {
      for (const [w, h] of [
        [300, 400],
        [700, 500],
        [1200, 900],
      ]) {
        const plan = planAotPatchSize(w, h);
        expect(plan.modelW % AOT_PAD_MOD).toBe(0);
        expect(plan.modelH % AOT_PAD_MOD).toBe(0);
      }
    });

    it("model dimensions respect the 128..1024 range", () => {
      const tiny = planAotPatchSize(10, 10);
      expect(tiny.modelW).toBeGreaterThanOrEqual(AOT_MIN_MODEL_DIM);
      expect(tiny.modelH).toBeGreaterThanOrEqual(AOT_MIN_MODEL_DIM);

      const huge = planAotPatchSize(3000, 3000);
      expect(huge.modelW).toBeLessThanOrEqual(AOT_MAX_MODEL_DIM);
      expect(huge.modelH).toBeLessThanOrEqual(AOT_MAX_MODEL_DIM);
    });
  });

  describe("encoding", () => {
    it("normalizes RGBA to [-1,1] in NCHW layout", () => {
      const rgba = new Uint8ClampedArray([
        0, 0, 0, 255, // black
        255, 255, 255, 255, // white
        127, 127, 127, 255, // mid-gray
      ]);
      const holes = new Uint8Array([0, 0, 0]); // no mask
      const { image } = encodeAotInput(rgba, holes, 3, 1);

      // NCHW: [R, R, R, G, G, G, B, B, B]
      // Black → -1, white → +1, mid-gray → ~0
      expect(image[0]).toBeCloseTo(-1, 1); // R channel, pixel 0 (black)
      expect(image[1]).toBeCloseTo(1, 1);  // R channel, pixel 1 (white)
      expect(image[2]).toBeCloseTo(0, 1);  // R channel, pixel 2 (gray)
      expect(image[3]).toBeCloseTo(-1, 1); // G channel, pixel 0
      expect(image[6]).toBeCloseTo(-1, 1); // B channel, pixel 0
    });

    it("zeroes hole pixels in the image tensor", () => {
      const rgba = new Uint8ClampedArray([
        255, 255, 255, 255, // bright pixel
        255, 255, 255, 255, // also bright, but masked
      ]);
      const holes = new Uint8Array([0, 1]); // second pixel is a hole
      const { image } = encodeAotInput(rgba, holes, 2, 1);

      // NCHW: [R0, R1, G0, G1, B0, B1]
      // First pixel normalized to +1
      expect(image[0]).toBeCloseTo(1, 1); // R channel, pixel 0
      expect(image[2]).toBeCloseTo(1, 1); // G channel, pixel 0
      expect(image[4]).toBeCloseTo(1, 1); // B channel, pixel 0

      // Second pixel zeroed (not normalized to -1)
      expect(image[1]).toBe(0); // R channel, pixel 1
      expect(image[3]).toBe(0); // G channel, pixel 1
      expect(image[5]).toBe(0); // B channel, pixel 1
    });

    it("binarizes the mask to 0 or 1", () => {
      const rgba = new Uint8ClampedArray(4 * 4);
      const holes = new Uint8Array([0, 50, 200, 255]); // partial values
      const { mask } = encodeAotInput(rgba, holes, 4, 1);

      expect(mask[0]).toBe(0);
      expect(mask[1]).toBe(1); // 50 is truthy → 1
      expect(mask[2]).toBe(1);
      expect(mask[3]).toBe(1);
    });
  });

  describe("decoding", () => {
    it("reverses the [-1,1] normalization to 0..255 from NCHW", () => {
      // NCHW input: [R, R, R, G, G, G, B, B, B]
      const values = new Float32Array([
        -1, 0, 1, // R channel: black, gray, white
        -1, 0, 1, // G channel
        -1, 0, 1, // B channel
      ]);
      const out = decodeAotOutput(values, 1, 3);

      // Pixel 0 (black): R=0, G=0, B=0
      expect(out[0]).toBe(0);
      expect(out[1]).toBe(0);
      expect(out[2]).toBe(0);
      expect(out[3]).toBe(255); // A

      // Pixel 1 (gray): R=128, G=128, B=128
      expect(out[4]).toBe(128);
      expect(out[5]).toBe(128);
      expect(out[6]).toBe(128);

      // Pixel 2 (white): R=255, G=255, B=255
      expect(out[8]).toBe(255);
      expect(out[9]).toBe(255);
      expect(out[10]).toBe(255);
    });

    it("clamps out-of-range values", () => {
      const values = new Float32Array([
        -2, 2, // R channel: below -1, above +1
        -2, 2, // G channel
        -2, 2, // B channel
      ]);
      const out = decodeAotOutput(values, 1, 2);

      // Pixel 0: clamped to 0
      expect(out[0]).toBe(0);
      expect(out[1]).toBe(0);
      expect(out[2]).toBe(0);

      // Pixel 1: clamped to 255
      expect(out[4]).toBe(255);
      expect(out[5]).toBe(255);
      expect(out[6]).toBe(255);
    });

    it("produces RGBA with opaque alpha", () => {
      const values = new Float32Array([0, 0, 0]); // one gray pixel
      const out = decodeAotOutput(values, 1, 1);

      expect(out[3]).toBe(255);
    });
  });

  describe("model contract verification", () => {
    it("AOT normalization is symmetric: encode→decode round-trips", () => {
      const rgba = new Uint8ClampedArray([
        128, 128, 128, 255,
        0, 0, 0, 255,
        255, 255, 255, 255,
      ]);
      const holes = new Uint8Array([0, 0, 0]);
      const { image } = encodeAotInput(rgba, holes, 3, 1);
      const decoded = decodeAotOutput(image, 1, 3);

      // Within ±1 due to float rounding
      expect(decoded[0]).toBeCloseTo(128, 0);
      expect(decoded[4]).toBeCloseTo(0, 0);
      expect(decoded[8]).toBeCloseTo(255, 0);
    });

    it("hole pixels stay zeroed, not normalized to black", () => {
      const rgba = new Uint8ClampedArray([255, 255, 255, 255]); // bright white
      const holes = new Uint8Array([1]); // masked
      const { image } = encodeAotInput(rgba, holes, 1, 1);

      // Normalized white is +1, but holes are 0, not -1
      expect(image[0]).toBe(0);
      expect(image[1]).toBe(0);
      expect(image[2]).toBe(0);
    });
  });
});
