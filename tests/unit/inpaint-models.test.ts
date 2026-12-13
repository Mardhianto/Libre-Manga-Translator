import { describe, it, expect } from "bun:test";
import { pickCachedInpaintModel } from "../../src/lib/inpaint/models";

/**
 * The stored Quality model defaults to LaMa, whose weights are ~9x AOT's.
 * When only AOT is on disk the UI must switch to it instead of demanding
 * another 207 MB download; an explicit user pick stays put.
 */
describe("pickCachedInpaintModel", () => {
  it("keeps the preferred model when its weights are cached", () => {
    expect(pickCachedInpaintModel("lama", { lama: true, aot: true })).toBe("lama");
    expect(pickCachedInpaintModel("aot", { lama: true, aot: true })).toBe("aot");
  });

  it("switches to the other model when only its weights are cached", () => {
    expect(pickCachedInpaintModel("lama", { lama: false, aot: true })).toBe("aot");
    expect(pickCachedInpaintModel("aot", { lama: true, aot: false })).toBe("lama");
  });

  it("keeps the preferred model when neither is cached", () => {
    expect(pickCachedInpaintModel("lama", { lama: false, aot: false })).toBe("lama");
    expect(pickCachedInpaintModel("aot", {})).toBe("aot");
  });

  it("treats unknown cache flags as not cached", () => {
    expect(pickCachedInpaintModel("lama", { aot: true })).toBe("aot");
    expect(pickCachedInpaintModel("lama", {})).toBe("lama");
  });
});
