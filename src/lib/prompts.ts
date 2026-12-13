import { DefaultConfig } from "./configs";
import { MAKE_SITE_RULE_PROMPT } from "./adapters";

/**
 * Increment this whenever prompt structure, system instructions, or rules
 * change. A bumped version invalidates cached page translations so improved
 * prompts immediately take effect on revisited pages.
 */
export const PROMPT_VERSION = 2;

/**
 * Whether the series memory needs a refresh on this page: a missing summary or
 * dictionary, or the periodic context update every `minTranslations` pages.
 */
export function needsSeriesContext(seriesContext?: SeriesContext): boolean {
  return (
    !seriesContext?.summary ||
    !seriesContext?.dictionary ||
    (seriesContext?.translatedCount ?? 0) % DefaultConfig.minTranslations === 0
  );
}

/**
 * Series name, summary, dictionary, and recent-page history. Shared by the
 * text and vision prompt builders so the wording cannot drift.
 */
function seriesContextBlock(seriesContext?: SeriesContext): string {
  const lines: string[] = [];
  if (seriesContext?.summary) {
    lines.push(`\nSeries context: ${seriesContext.summary}`);
  }
  if (seriesContext?.dictionary) {
    lines.push(`\nTerm dictionary (always use these): ${seriesContext.dictionary}`);
  }
  if (seriesContext?.recentHistory?.length) {
    lines.push(
      `\nPrevious pages for continuity:\n${seriesContext.recentHistory
        .map(
          (h, i) =>
            `Page -${seriesContext.recentHistory.length - i}: ${h.text}`,
        )
        .join("\n")}`,
    );
  }
  return lines.join("\n");
}

export function buildTranslationPrompts(
  ocrResults: string[],
  targetLang: string,
  sourceLang: string,
  seriesContext?: SeriesContext,
  /**
   * Script the OCR gate identified when `sourceLang` is "Auto-Detect".
   * Without it the prompt claimed no source language at all, so
   * the model had to guess the input language as well as translate it.
   */
  detectedLabel?: string | null,
) {
  const needsContext = needsSeriesContext(seriesContext);

  const count = ocrResults.length;

  // Quote every box so empty OCR ("") stays visible to the model.
  // Raw interpolation renders empties as `Box 5: ` (invisible) and small
  // models silently merge/drop them → count mismatch downstream.
  const boxLines = ocrResults
    .map((rawText, index) => {
      const text = typeof rawText === "string" ? rawText : String(rawText ?? "");
      const quoted = JSON.stringify(text);
      return text.trim().length === 0
        ? `Box ${index + 1}: "" (empty — return "")`
        : `Box ${index + 1}: ${quoted}`;
    })
    .join("\n");

  // "Auto-Detect" is a UI choice, not a language: pass the script the gate
  // actually identified so the model is not asked to guess the input language
  // as well. When nothing was identified, say that plainly instead of
  // dropping the clause and implying the input is English.
  const autoDetected = sourceLang === "Auto-Detect";
  const sourceClause = autoDetected
    ? detectedLabel
      ? ` FROM ${detectedLabel.toUpperCase()} (auto-detected script)`
      : " FROM the source language of the text in each box"
    : ` FROM ${sourceLang.toUpperCase()}`;

  const rules: string[] = [
    `1. The dialogue inside the "translations" array MUST be strictly in ${targetLang.toUpperCase()}. DO NOT transcribe the original text, and do not leave source-script characters, stray kana, or untranslated words in the output. You must output the translated meaning.`,
    `2. The "translations" array MUST contain EXACTLY ${count} items, in the same order as the input boxes (Box 1 → index 0, Box 2 → index 1, …). NEVER merge, drop, split, or add items — one output string per input box, even if some boxes look alike.`,
    // The reported omissions were whole clauses, not vocabulary errors:
    // the model summarised the box instead of translating it.
    `3. Translate EVERY clause in a box, including sentence endings and trailing particles. Never summarise, abbreviate, merge sentences, or omit a clause because it looks repetitive.`,
    `4. Output ONLY the translation. Never add commentary, notes, explanations, translator asides, or meta text such as "Here is the translation".`,
  ];
  if (needsContext) {
    rules.push(
      `5. The "summary" and "dictionary" fields MUST remain strictly in ENGLISH to act as a system memory pivot.`,
    );
  }
  rules.push(
    `${needsContext ? 6 : 5}. If a box is empty (""), return "" at the same index. Empty input MUST stay empty output — do not delete the entry or borrow a neighbour's text.`,
  );

  const systemPrompt = `You are a professional manga translator${seriesContext?.seriesName ? ` working on "${seriesContext.seriesName}"` : ""}.
Your task is to translate extracted manga dialogue${sourceClause} INTO ${targetLang.toUpperCase()}.
Maintain the tone, emotion, and context of the scene.
${seriesContextBlock(seriesContext)}

CRITICAL INSTRUCTIONS:
${rules.join("\n")}

Output strictly as valid JSON matching this structure exactly (EXACTLY ${count} items in "translations"):
{
  "translations": ["translation for box 1", "translation for box 2"]${
    needsContext
      ? `,\n  "context": {\n    "summary": "1-2 sentence series summary in English",\n    "dictionary": "Original Term -> English Translation"\n  }`
      : ""
  }
}`;

  const userPrompt = `--- CURRENT PAGE DIALOGUE ---
Please translate the following ${count} extracted text boxes. Return EXACTLY ${count} strings in "translations", preserving order and empties:

${boxLines}

${
  needsContext
    ? `\nAlso infer from this text:
1. A 1-2 sentence summary of the tone/genre IN ENGLISH.
2. Any character names or unique terms, formatted as "Original Term -> English Translation". If none, output "None".`
    : ""
}`;

  const schema = {
    type: "object",
    properties: {
      translations: {
        type: "array",
        items: { type: "string" },
        minItems: count,
        maxItems: count,
      },
      ...(needsContext
        ? {
            context: {
              type: "object",
              properties: {
                summary: { type: "string" },
                dictionary: { type: "string" },
              },
              required: ["summary", "dictionary"],
              additionalProperties: false,
            },
          }
        : {}),
    },
    required: ["translations", ...(needsContext ? ["context"] : [])],
    additionalProperties: false,
  };

  return { systemPrompt, userPrompt, schema, needsContext };
}

/**
 * Vision prompt for one batch of per-box crops. The model reads the image and
 * returns both the translation and its own transcript (`sourceTexts`), so the
 * pipeline never needs OCR text for this page.
 */
export function buildVisionTranslationPrompts(args: {
  batchSize: number;
  /** 0-based global box index for each image in this batch, in image order. */
  boxIndexes: number[];
  targetLang: string;
  sourceLang: string;
  seriesContext?: SeriesContext;
  detectedLabel?: string | null;
  /** True only for batch 0 when the series context needs refreshing. */
  includeContext: boolean;
}) {
  const {
    batchSize,
    boxIndexes,
    targetLang,
    sourceLang,
    seriesContext,
    detectedLabel,
    includeContext: requestedIncludeContext,
  } = args;

  const count = batchSize;
  const needsContext = needsSeriesContext(seriesContext);
  const includeContext = requestedIncludeContext && needsContext;

  const boxList = boxIndexes
    .slice(0, count)
    .map((boxIndex, i) => `Image ${i + 1} is page box ${boxIndex + 1}`)
    .join(", ");
  const boxMap = boxIndexes
    .slice(0, count)
    .map((boxIndex, i) => `${i + 1}=box ${boxIndex + 1}`)
    .join(", ");

  const autoDetected = sourceLang === "Auto-Detect";
  const sourceClause = autoDetected
    ? detectedLabel
      ? ` FROM ${detectedLabel.toUpperCase()} (auto-detected script)`
      : " FROM the source language of the text in each image"
    : ` FROM ${sourceLang.toUpperCase()}`;

  const rules: string[] = [
    `1. The "translations" array MUST be strictly in ${targetLang.toUpperCase()}. Do not transcribe the original text. Do not leave source-script characters or untranslated words in the output.`,
    `2. The "sourceTexts" array MUST contain the ORIGINAL text exactly as it appears in each image, transcribed verbatim (not translated). If an image has no readable text, use an empty string.`,
    `3. Both arrays MUST contain EXACTLY ${count} items, in the same order as the images. Never merge, drop, split, or add items.`,
    `4. Translate every clause. Never summarise or omit a clause because it looks repetitive.`,
    `5. If an image is a sound effect, artwork, an empty bubble, or otherwise has no readable dialogue, return "" for both arrays at that index.`,
    `6. Output ONLY valid JSON. No commentary, no markdown.`,
  ];
  if (includeContext) {
    rules.push(
      `7. The "summary" and "dictionary" fields MUST remain strictly in ENGLISH to act as a system memory pivot.`,
    );
  }

  const systemPrompt = `You are a professional manga translator${seriesContext?.seriesName ? ` working on "${seriesContext.seriesName}"` : ""}.
Each attached image is a crop of ONE detected text region from a manga page.
Read the text in each image, then translate it${sourceClause} INTO ${targetLang.toUpperCase()}.
The images are in page order. ${boxList}.
Maintain the tone, emotion, and context of the scene.
${seriesContextBlock(seriesContext)}

CRITICAL INSTRUCTIONS:
${rules.join("\n")}

Output strictly as valid JSON matching this structure exactly (EXACTLY ${count} items in "translations" and "sourceTexts"):
{
  "translations": ["translation for image 1", "translation for image 2"],
  "sourceTexts": ["original text in image 1", "original text in image 2"]${
    includeContext
      ? `,\n  "context": {\n    "summary": "1-2 sentence series summary in English",\n    "dictionary": "Original Term -> English Translation"\n  }`
      : ""
  }
}`;

  const userPrompt = `Read and translate the ${count} text crops in the attached images.
Image order -> page boxes: ${boxMap}.
Return exactly ${count} entries in "translations" and ${count} entries in "sourceTexts", in image order.
${
  includeContext
    ? `\nAlso infer from this text:
1. A 1-2 sentence summary of the tone/genre IN ENGLISH.
2. Any character names or unique terms, formatted as "Original Term -> English Translation". If none, output "None".`
    : ""
}`;

  const schema = {
    type: "object",
    properties: {
      translations: {
        type: "array",
        items: { type: "string" },
        minItems: count,
        maxItems: count,
      },
      sourceTexts: {
        type: "array",
        items: { type: "string" },
        minItems: count,
        maxItems: count,
      },
      ...(includeContext
        ? {
            context: {
              type: "object",
              properties: {
                summary: { type: "string" },
                dictionary: { type: "string" },
              },
              required: ["summary", "dictionary"],
              additionalProperties: false,
            },
          }
        : {}),
    },
    required: [
      "translations",
      "sourceTexts",
      ...(includeContext ? ["context"] : []),
    ],
    additionalProperties: false,
  };

  return { systemPrompt, userPrompt, schema, needsContext };
}

export function buildSiteRulePrompts(title: string, path: string) {
  const prompt = MAKE_SITE_RULE_PROMPT(title, path);
  const schema = {
    type: "object",
    properties: {
      seriesName: {
        type: "object",
        properties: {
          regex: { type: "string" },
          source: { type: "string" },
        },
        required: ["regex", "source"],
        additionalProperties: false,
      },
      chapterId: {
        type: "object",
        properties: {
          regex: { type: "string" },
          source: { type: "string" },
        },
        required: ["regex", "source"],
        additionalProperties: false,
      },
      pageIndex: {
        type: "object",
        properties: {
          regex: { type: "string" },
          source: { type: "string" },
        },
        required: ["regex", "source"],
        additionalProperties: false,
      },
    },
    required: ["seriesName", "chapterId", "pageIndex"],
    additionalProperties: false,
  };

  return { systemPrompt: prompt.system, userPrompt: prompt.user, schema };
}
