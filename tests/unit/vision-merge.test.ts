import { describe, expect, it } from "bun:test";
import {
  mergeVisionResults,
  type VisionBatchResult,
} from "../../src/lib/vision/merge";

function batch(
  start: number,
  translations: string[],
  overrides: Partial<VisionBatchResult> = {},
): VisionBatchResult {
  return {
    start,
    count: translations.length,
    translations,
    sourceTexts: translations.map((_, i) => `source-${start + i}`),
    diagnostics: {
      expectedCount: translations.length,
      receivedCount: translations.length,
      untranslated: [],
      clean: true,
      llmCalls: 1,
    },
    ...overrides,
  };
}

describe("mergeVisionResults", () => {
  it("concatenates batches in page order", () => {
    const merged = mergeVisionResults(
      [batch(0, ["A", "B"]), batch(2, ["C"])],
      3,
    );
    expect(merged.translations).toEqual(["A", "B", "C"]);
    expect(merged.sourceTexts).toEqual(["source-0", "source-1", "source-2"]);
    expect(merged.diagnostics.expectedCount).toBe(3);
    expect(merged.diagnostics.receivedCount).toBe(3);
  });

  it("offsets each batch's untranslated box indices", () => {
    const first = batch(0, ["A", ""], {
      diagnostics: {
        expectedCount: 2,
        receivedCount: 2,
        untranslated: [1],
        clean: false,
      },
    });
    const second = batch(2, ["", "D"], {
      diagnostics: {
        expectedCount: 2,
        receivedCount: 2,
        untranslated: [0],
        clean: false,
      },
    });

    const merged = mergeVisionResults([first, second], 4);
    expect(merged.diagnostics.untranslated).toEqual([1, 2]);
    expect(merged.diagnostics.clean).toBe(false);
  });

  it("sums per-batch cost and keeps the worst budget verdict", () => {
    const merged = mergeVisionResults(
      [
        batch(0, ["A"], {
          diagnostics: {
            expectedCount: 1,
            receivedCount: 1,
            untranslated: [],
            clean: true,
            promptChars: 100,
            promptTokens: 80,
            promptEvalCount: 70,
            numCtx: 4096,
            llmCalls: 2,
            thinkingDisabled: true,
            budgetLevel: "ok",
          },

        }),
        batch(1, ["B"], {
          diagnostics: {
            expectedCount: 1,
            receivedCount: 1,
            untranslated: [],
            clean: true,
            promptChars: 150,
            promptTokens: 120,
            numCtx: 8192,
            llmCalls: 1,
            thinkingDisabled: true,
            budgetLevel: "warn",
            budgetWarning: "close to the window",
          },
        }),
      ],
      2,
    );

    expect(merged.diagnostics.promptChars).toBe(250);
    expect(merged.diagnostics.promptTokens).toBe(200);
    expect(merged.diagnostics.promptEvalCount).toBe(70);
    expect(merged.diagnostics.numCtx).toBe(8192);
    expect(merged.diagnostics.llmCalls).toBe(3);
    expect(merged.diagnostics.budgetLevel).toBe("warn");
    expect(merged.diagnostics.budgetWarning).toBe("close to the window");
  });

  it("keeps the first batch's context and any truncation", () => {
    const merged = mergeVisionResults(
      [
        batch(0, ["A"], {
          context: { summary: "first", dictionary: "a -> b" },
          diagnostics: {
            expectedCount: 1,
            receivedCount: 1,
            untranslated: [],
            clean: true,
            finishReason: "stop",
          },
        }),
        batch(1, ["B"], {
          context: { summary: "second", dictionary: "c -> d" },
          diagnostics: {
            expectedCount: 1,
            receivedCount: 1,
            untranslated: [],
            clean: true,
            finishReason: "length",
          },
        }),
      ],
      2,
    );

    expect(merged.context).toEqual({ summary: "first", dictionary: "a -> b" });
    expect(merged.diagnostics.finishReason).toBe("length");
    expect(merged.diagnostics.truncated).toBe(true);
  });

  it("pads a short model transcript without shifting translations", () => {
    const merged = mergeVisionResults(
      [
        batch(0, ["A", "B"], {
          sourceTexts: ["one"],
        }),
      ],
      2,
    );
    expect(merged.sourceTexts).toEqual(["one", ""]);
    expect(merged.translations).toEqual(["A", "B"]);
  });
});
