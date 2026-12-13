/**
 * Single source of truth for the Quality inpainting model chooser.
 *
 * Labels, sizes, repos and managed-download keys used to be duplicated across
 * the settings panel, the popup, the sidebar and the setup wizard (which is
 * how LaMa ended up described as both ~197 MB and ~207 MB). Everything now
 * reads this registry.
 */
import { DefaultConfig } from "../configs";
import { normalizeInpaintModel, type InpaintModel } from "./types";

export interface InpaintModelSpec {
  id: InpaintModel;
  /** Full display name, e.g. "LaMa" / "AOT-GAN". */
  label: string;
  /** One-line trade-off shown under the model chip. */
  description: string;
  /** Download footprint shown in badges and status lines. */
  sizeLabel: string;
  /** Artifact repo. */
  repo: string;
  /** Filename inside `repo`. */
  path: string;
  /** Managed-download key (`inpaint:lama` / `inpaint:aot`). */
  downloadKey: string;
}

export const INPAINT_MODELS: Record<InpaintModel, InpaintModelSpec> = {
  lama: {
    id: "lama",
    label: "LaMa",
    description: "Heavier · best for detailed art",
    sizeLabel: "~207 MB",
    repo: DefaultConfig.lamaRepo,
    path: DefaultConfig.lamaModelPath,
    downloadKey: "inpaint:lama",
  },
  aot: {
    id: "aot",
    label: "AOT-GAN",
    description: "Manga-tuned · smaller, faster",
    sizeLabel: "~22 MB",
    repo: DefaultConfig.aotModelRepo,
    path: DefaultConfig.aotModelFile,
    downloadKey: "inpaint:aot",
  },
};

export const INPAINT_MODEL_ORDER: InpaintModel[] = ["lama", "aot"];

/** Resolve a stored/unknown value to its spec (unknown → LaMa). */
export function inpaintModelSpec(value: unknown): InpaintModelSpec {
  return INPAINT_MODELS[normalizeInpaintModel(value)];
}

/**
 * Pick which Quality model to use given which weights are already cached.
 *
 * The stored `sync:inpaint-model` defaults to LaMa (~207 MB), so a user who
 * already downloaded AOT (~22 MB) was still shown LaMa's size and told it
 * "needs download". Rule: keep the user's current pick when its weights are
 * cached; otherwise take the other model if *its* weights are cached; if
 * neither is cached, keep the current pick (nothing better to offer).
 */
export function pickCachedInpaintModel(
  preferred: InpaintModel,
  cached: Partial<Record<InpaintModel, boolean>>,
): InpaintModel {
  if (cached[preferred]) return preferred;
  const alternative = INPAINT_MODEL_ORDER.find(
    (id) => id !== preferred && cached[id],
  );
  return alternative ?? preferred;
}
