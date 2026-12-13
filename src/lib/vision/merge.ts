/**
 * Pure merge of per-batch vision results into one page result.
 *
 * Kept separate from `crops.ts` so the unit tests need no DOM/canvas.
 */

import {
  isTruncatedFinishReason,
  type ValidatedTranslation,
} from "@/lib/server/validator";

export interface VisionBatchResult extends ValidatedTranslation {
  /** Global index of this batch's first box. */
  start: number;
  /** Number of boxes in this batch. */
  count: number;
}

export interface MergedVisionResult {
  translations: string[];
  sourceTexts: string[];
  context?: { summary: string; dictionary: string };
  diagnostics: TranslationDiagnostics;
}

const BUDGET_RANK = { ok: 0, warn: 1, over: 2 } as const;

function sumDefined(
  values: (number | undefined)[],
): number | undefined {
  let total: number | undefined;
  for (const value of values) {
    if (typeof value !== "number") continue;
    total = (total ?? 0) + value;
  }
  return total;
}

/**
 * Concatenate batch answers in order, offset batch-local indices, and keep the
 * worst diagnostic so the Debug panel describes the page, not one batch.
 */
export function mergeVisionResults(
  batchResults: VisionBatchResult[],
  totalBoxes: number,
): MergedVisionResult {
  const translations: string[] = [];
  const sourceTexts: string[] = [];
  const untranslated: number[] = [];
  const promptChars: (number | undefined)[] = [];
  const promptTokens: (number | undefined)[] = [];
  const promptEvalCounts: (number | undefined)[] = [];
  const numCtxValues: (number | undefined)[] = [];
  let context: MergedVisionResult["context"];
  let rawResponse: string | undefined;
  let finishReason: string | undefined;
  let truncatedReason: string | undefined;
  let llmCalls: number | undefined;
  let thinkingDisabled = batchResults.length > 0;
  let budgetLevel: "ok" | "warn" | "over" | undefined;
  let budgetWarning: string | undefined;
  let truncated = false;
  let clean = true;

  for (const batch of batchResults) {
    translations.push(...batch.translations);

    const batchSource = batch.sourceTexts ?? [];
    for (let i = 0; i < batch.count; i++) {
      sourceTexts.push(batchSource[i] ?? "");
    }

    for (const index of batch.diagnostics.untranslated) {
      untranslated.push(index + batch.start);
    }

    if (!context && batch.context) context = batch.context;
    if (!rawResponse && batch.diagnostics.rawResponse) {
      rawResponse = batch.diagnostics.rawResponse;
    }
    if (!finishReason && batch.diagnostics.finishReason) {
      finishReason = batch.diagnostics.finishReason;
    }
    if (isTruncatedFinishReason(batch.diagnostics.finishReason)) {
      truncatedReason ??= batch.diagnostics.finishReason;
      truncated = true;
    }

    promptChars.push(batch.diagnostics.promptChars);
    promptTokens.push(batch.diagnostics.promptTokens);
    promptEvalCounts.push(batch.diagnostics.promptEvalCount);
    numCtxValues.push(batch.diagnostics.numCtx);

    if (typeof batch.diagnostics.llmCalls === "number") {
      llmCalls = (llmCalls ?? 0) + batch.diagnostics.llmCalls;
    }
    if (batch.diagnostics.thinkingDisabled !== true) {
      thinkingDisabled = false;
    }
    if (batch.diagnostics.truncated) truncated = true;
    if (!batch.diagnostics.clean) clean = false;


    const level = batch.diagnostics.budgetLevel;
    if (level && (!budgetLevel || BUDGET_RANK[level] > BUDGET_RANK[budgetLevel])) {
      budgetLevel = level;
      budgetWarning = batch.diagnostics.budgetWarning;
    }
  }

  const definedNumCtx = numCtxValues.filter(
    (value): value is number => typeof value === "number",
  );

  return {
    translations,
    sourceTexts,
    context,
    diagnostics: {
      expectedCount: totalBoxes,
      receivedCount: translations.length,
      untranslated,
      clean,
      rawResponse,
      finishReason: truncatedReason ?? finishReason,
      promptChars: sumDefined(promptChars),
      promptTokens: sumDefined(promptTokens),
      promptEvalCount: sumDefined(promptEvalCounts),
      llmCalls,
      numCtx:
        definedNumCtx.length > 0 ? Math.max(...definedNumCtx) : undefined,
      thinkingDisabled,
      budgetLevel,
      budgetWarning,
      truncated,
      padded: false,
    },
  };
}
