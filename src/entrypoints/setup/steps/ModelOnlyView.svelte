<script lang="ts">
  import { onMount } from "svelte";
  import { fade, fly } from "svelte/transition";
  import {
    Download,
    LoaderCircle,
    CircleCheck,
    CircleAlert,
    Square,
  } from "lucide-svelte";
  import {
    DefaultConfig,
    defaultLlmModelId,
    llmModelDef,
    localVisionAvailable,
    normalizeLlmModel,
    visibleLlmModels,
  } from "@/lib/configs";
  import type { MLCEngine } from "@mlc-ai/web-llm";
  import { createLlmEngine } from "@/lib/llm-engine";
  import { checkWebGPUFeature } from "@/lib/hardware";
  import { isAbortError, probeLlmsCached } from "@/lib/utils";

  // Dynamic-only: @mlc-ai/web-llm is a multi-MB prebundled file. A static
  // import would pull it into the setup page's initial chunk and break the
  // 2MB-per-.js Firefox AMO limit. It loads on demand in startLlmDownload /
  // cleanLlmModel instead (own async chunk, fetched on user click). On
  // Firefox builds the branch is statically false, so the bundler drops the
  // chunk entirely — Firefox uses wllama (GGUF).
  const loadWebLlm = () =>
    import.meta.env.FIREFOX
      ? Promise.reject(
          new Error("web-llm backend excluded from Firefox builds"),
        )
      : import("@mlc-ai/web-llm");

  const browserLlmModels = visibleLlmModels().filter(
    (m) => m.vision !== true || localVisionAvailable(m.id),
  );
  let selectedLlmModel = $state(defaultLlmModelId());
  let llmVision = $state(DefaultConfig.llmVision);
  let llmDownloading = $state(false);
  let llmProgress = $state(0);
  let llmProgressText = $state("Preparing...");
  let llmDone = $state(false);
  let llmError = $state<string | null>(null);
  let llmCleaning = $state(false);
  let llmCleaned = $state(false);
  let llmCleanError = $state<string | null>(null);
  let llmEngine: MLCEngine | null = null;

  let cachedLlms = $state<string[]>([]);

  /** null = unknown → show every row; false → shader-f16 rows disabled. */
  let hasShaderF16 = $state<boolean | null>(null);

  function blockedByFeature(modelId: string): boolean {
    if (hasShaderF16 !== false) return false;
    return browserLlmModels.some(
      (m) => m.id === modelId && m.requiresFeature === "shader-f16",
    );
  }

  // Check which models are actually cached
  async function checkCacheStatus() {
    try {
      const modelIds = browserLlmModels.map((m) => m.id);
      const verified = await probeLlmsCached(modelIds);
      cachedLlms = verified;
      // If current selection is cached but not showing as done, mark it as done
      if (cachedLlms.includes(selectedLlmModel) && !llmDone) {
        llmDone = true;
        llmError = null;
      }
    } catch {
      // Probe unavailable, keep existing cache state
    }
  }

  onMount(async () => {
    const params = new URLSearchParams(window.location.search);
    const modelParam = params.get("model");
    if (modelParam) {
      // Prefer a known browser-appropriate model; allow unknown IDs if clean=1
      // so users can delete obsolete cached models from the other build target.
      selectedLlmModel =
        llmModelDef(modelParam).id !== modelParam && params.get("clean") === "1"
          ? modelParam
          : normalizeLlmModel(modelParam);
    }

    // Vision state is owned by the setup/settings toggle; a deep-link update
    // must include the projector when the user already enabled vision.
    try {
      const items = await storage.getItems(["sync:llm-vision"]);
      llmVision = Boolean(items[0]?.value);
    } catch {
      // keep the default
    }

    // Cache probe + feature gate: unknown → keep every row enabled.
    await checkCacheStatus();
    hasShaderF16 = await checkWebGPUFeature("shader-f16");

    if (params.get("clean") === "1") {
      cleanLlmModel();
    }
  });

  // Watch for model selection changes and update UI accordingly. An empty
  // probe result means "unknown" on some hosts, so `checkLlmStatus` keeps
  // owning the flag in that case.
  $effect(() => {
    if (llmDownloading || llmCleaning) return;
    if (cachedLlms.length === 0) return;
    if (cachedLlms.includes(selectedLlmModel)) {
      llmDone = true;
      llmError = null;
    } else {
      llmDone = false;
      llmError = null;
    }
  });

  async function cleanLlmModel() {
    llmCleaning = true;
    llmCleaned = false;
    llmCleanError = null;
    llmDone = false;
    try {
      const def = llmModelDef(selectedLlmModel);
      if (def.engine === "wllama" && import.meta.env.FIREFOX) {
        const { deleteWllamaCache } = await import("@/lib/wllama");
        await deleteWllamaCache(def);
      } else {
        const { deleteModelAllInfoInCache } = await loadWebLlm();
        await deleteModelAllInfoInCache(selectedLlmModel);
      }
      const items = await storage.getItems(["local:cached-llms"]);
      const cached = (items[0]?.value as string[]) || [];
      await storage.setItem(
        "local:cached-llms",
        cached.filter((m) => m !== selectedLlmModel),
      );
      llmCleaned = true;
    } catch (err: any) {
      llmCleanError = err?.message ?? "Failed to clear cached model.";
    } finally {
      llmCleaning = false;
    }
  }

  async function checkLlmStatus(requireMmproj = false): Promise<boolean> {
    llmError = null;
    const def = llmModelDef(selectedLlmModel);
    if (def.engine === "wllama" && import.meta.env.FIREFOX) {
      if (!def.repo || !def.file) return false;
      try {
        const { isWllamaModelCached } = await import("@/lib/wllama");
        const cached = await isWllamaModelCached(def, requireMmproj);
        llmDone = cached;
        if (cached) {
          llmProgress = 100;
          llmProgressText = requireMmproj
            ? "Model and vision projector cached"
            : "Model weights cached";
          const items = await storage.getItems(["local:cached-llms"]);
          const list = (items[0]?.value as string[]) || [];
          if (!list.includes(def.id)) {
            await storage.setItems([
              { key: "local:cached-llms", value: [...list, def.id] },
            ]);
          }
        }
        return cached;
      } catch {
        return false;
      }
    } else {
      const items = await storage.getItems(["local:cached-llms"]);
      const cached = ((items[0]?.value as string[]) || []).includes(selectedLlmModel);
      llmDone = cached;
      return cached;
    }
  }

  $effect(() => {
    const model = selectedLlmModel;
    const needsProjector = llmVision && localVisionAvailable(model);
    if (model && !llmDownloading && !llmCleaning) {
      void checkLlmStatus(needsProjector);
    }
  });

  async function startLlmDownload() {
    if (llmDownloading) return;
    llmDownloading = true;
    llmDone = false;
    llmError = null;
    llmProgress = 0;
    llmProgressText = "Initializing...";
    try {
      const def = llmModelDef(selectedLlmModel);
      if (def.engine === "wllama" && import.meta.env.FIREFOX) {
        const { downloadWllamaModel } = await import("@/lib/wllama");
        await downloadWllamaModel(
          def,
          (loaded, total) => {
            llmProgress =
              total > 0 ? Math.round((loaded / total) * 100) : 0;
            llmProgressText = `${(loaded / 1024 / 1024).toFixed(1)} MB${total > 0 ? ` / ${(total / 1024 / 1024).toFixed(1)} MB` : ""}`;
          },
          (stage) => {
            llmProgressText = stage;
          },
          undefined,
          llmVision && localVisionAvailable(def.id),
        );
        llmProgress = 100;
      } else {
        llmEngine = await createLlmEngine({
          initProgressCallback: (p) => {
            llmProgress = Math.round((p.progress ?? 0) * 100);
            llmProgressText = p.text ?? "";
          },
        });
        await llmEngine.reload(selectedLlmModel);
      }
      llmDone = true;
      const items = await storage.getItems(["local:cached-llms"]);
      const cached = (items[0]?.value as string[]) || [];
      if (!cached.includes(selectedLlmModel)) {
        await storage.setItems([
          { key: "local:cached-llms", value: [...cached, selectedLlmModel] },
        ]);
      }
    } catch (err: any) {
      // Stop (engine.unload aborts reload) is user intent — not a failure.
      if (isAbortError(err)) {
        llmProgressText = "Download stopped.";
        return;
      }
      llmError =
        err?.message ??
        "Download failed. Please check your connection and try again.";
    } finally {
      llmDownloading = false;
      llmEngine = null;
    }
  }

  async function stopLlmDownload() {
    if (!llmDownloading) return;
    llmProgressText = "Stopping download...";
    try {
      await llmEngine?.unload();
    } catch {
      // unload abort surfaces as reload rejection — swallowed above
    }
  }

  function finish() {
    window.close();
  }
</script>

<div
  in:fade={{ duration: 250 }}
  class="bg-[var(--surface-panel)] rounded-2xl border border-[var(--border-line)] shadow-[var(--shadow-panel)] overflow-hidden"
>
  <div class="p-6 sm:p-7 space-y-5">
    <div class="flex items-center gap-3">
      <div
        class="p-2.5 bg-[var(--bg-void)] border border-[var(--border-line)] text-[var(--accent-cyan)] rounded-xl"
      >
        <Download size={18} />
      </div>
      <div>
        <h2 class="text-base font-display font-bold text-[var(--text-primary)]">
          Update Language Model
        </h2>
        <p class="text-xs text-[var(--text-muted)]">
          Downloading new local inference model weights for on-device translation.
        </p>
      </div>
    </div>

    <div
      class="max-h-[min(48vh,420px)] overflow-y-auto overscroll-contain custom-scrollbar pr-1 -mr-1"
    >
      <div class="grid grid-cols-2 gap-2.5">
        {#each browserLlmModels as model}
        {@const blocked = blockedByFeature(model.id)}
        {@const shownSize = model.weightMb >= 1024
          ? `~${(model.weightMb / 1024).toFixed(1)} GB`
          : `~${model.weightMb} MB`}
        <button
          type="button"
          onclick={() => (selectedLlmModel = model.id)}
          disabled={llmDownloading || blocked}
          title={blocked ? "This GPU lacks the shader-f16 WebGPU extension" : undefined}
          class="p-3.5 rounded-xl border text-left cursor-pointer transition-all disabled:opacity-50 disabled:cursor-not-allowed bg-[var(--bg-void)]
            {selectedLlmModel === model.id
            ? 'border-[var(--accent-amber)] shadow-[0_0_14px_var(--accent-amber-glow)]'
            : 'border-[var(--border-line)] hover:border-[var(--border-line)]/80'}"
        >
          <div class="flex items-center justify-between mb-1">
            <p
              class="text-xs font-display font-bold {selectedLlmModel === model.id
                ? 'text-[var(--accent-amber)]'
                : 'text-[var(--text-primary)]'}"
            >
              {model.label}
            </p>
            <span
              class="badge-cyber is-amber text-[10px] !py-0.5 !px-1.5 font-mono"
            >
              {model.vram}{model.engine === "wllama" ? " download" : " VRAM"}
            </span>
          </div>
          <p
            class="text-[11px] leading-snug {selectedLlmModel === model.id
              ? 'text-[var(--text-primary)]'
              : 'text-[var(--text-muted)]'}"
          >
            {model.desc}
          </p>
          <p class="text-[10px] text-[var(--text-dim)] font-mono mt-1">
            {shownSize} download{model.vision
              ? ` · +${Math.round((model.mmprojBytes ?? 0) / 1024 / 1024)} MB projector`
              : ""}{blocked ? " · GPU lacks shader-f16" : ""}
          </p>
        </button>
        {/each}
      </div>
    </div>

    {#if llmCleaning}
      <div
        in:fly={{ y: 6, duration: 200 }}
        class="flex items-center gap-2.5 p-3 bg-[var(--bg-void)] border border-[var(--accent-amber)]/40 rounded-xl"
      >
        <LoaderCircle
          size={16}
          class="text-[var(--accent-amber)] animate-spin shrink-0"
        />
        <p class="text-xs font-medium text-[var(--accent-amber)]">
          Cleaning up cached model info...
        </p>
      </div>
    {:else if llmCleaned}
      <div
        in:fly={{ y: 6, duration: 200 }}
        class="flex items-center gap-2.5 p-3 bg-[var(--bg-void)] border border-[var(--accent-emerald)]/40 rounded-xl"
      >
        <CircleCheck size={16} class="text-[var(--accent-emerald)] shrink-0" />
        <p class="text-xs font-medium text-[var(--accent-emerald)]">
          Cached model removed. You can download again below or close this tab.
        </p>
      </div>
    {/if}

    {#if llmCleanError}
      <div
        in:fly={{ y: 4, duration: 200 }}
        class="flex items-start gap-2.5 p-3 bg-[var(--bg-void)] border border-[var(--accent-rose)]/40 rounded-xl text-[var(--accent-rose)]"
      >
        <CircleAlert size={14} class="shrink-0 mt-0.5" />
        <p class="text-xs leading-snug">{llmCleanError}</p>
      </div>
    {/if}

    {#if !llmDone}
      <button
        type="button"
        onclick={startLlmDownload}
        disabled={llmDownloading}
        class="w-full btn-primary !py-2.5 text-xs font-bold transition-all flex items-center justify-center gap-2 cursor-pointer"
      >
        {#if llmDownloading}
          <LoaderCircle size={15} class="animate-spin" />
          Downloading...
        {:else}
          <Download size={15} />
          Download Model
        {/if}
      </button>

      {#if llmDownloading}
        <div
          in:fly={{ y: 6, duration: 200 }}
          class="space-y-1.5 p-3 rounded-xl bg-[var(--bg-void)] border border-[var(--border-line)]"
        >
          <div class="flex items-center justify-between text-xs">
            <span class="text-[var(--text-muted)]">Downloading weights</span>
            <span class="font-mono text-[var(--accent-cyan)] font-bold">{llmProgress}%</span>
          </div>
          <div
            class="h-1.5 bg-[var(--surface-panel)] rounded-full overflow-hidden border border-[var(--border-faint)]"
          >
            <div
              class="h-full bg-[var(--accent-cyan)] shadow-[0_0_8px_var(--accent-cyan-glow)] rounded-full transition-all duration-300"
              style="width: {llmProgress}%"
            ></div>
          </div>
          <p class="text-[11px] text-[var(--text-dim)] truncate font-mono">
            {llmProgressText}
          </p>
          <button
            type="button"
            onclick={stopLlmDownload}
            title="Stop download (completed shards stay cached and resume on next start)"
            class="w-full btn-ghost !py-1.5 text-xs cursor-pointer flex items-center justify-center gap-1.5"
          >
            <Square size={13} />
            Stop Download
          </button>
        </div>
      {/if}
    {:else}
      <div
        in:fly={{ y: 6, duration: 200 }}
        class="flex items-center gap-2.5 p-3 bg-[var(--bg-void)] border border-[var(--accent-emerald)]/40 rounded-xl"
      >
        <CircleCheck size={16} class="text-[var(--accent-emerald)] shrink-0" />
        <p class="text-xs font-medium text-[var(--accent-emerald)]">
          Model weights cached and ready.
        </p>
      </div>
    {/if}

    {#if llmError}
      <div
        class="flex items-start gap-2 p-3 bg-[var(--bg-void)] border border-[var(--accent-rose)]/40 rounded-xl text-[var(--accent-rose)]"
      >
        <CircleAlert size={14} class="shrink-0 mt-0.5" />
        <p class="text-xs leading-snug">{llmError}</p>
      </div>
    {/if}

    <button
      type="button"
      onclick={finish}
      class="w-full btn-ghost text-xs !py-2"
    >
      {llmDone ? "Done" : "Skip"}
    </button>
  </div>
</div>
