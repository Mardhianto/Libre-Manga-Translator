<script lang="ts">
  import { fly } from "svelte/transition";
  import { onMount } from "svelte";
  import {
    Download,
    LoaderCircle,
    CircleCheck,
    CircleAlert,
    ChevronRight,
    Square,
    Pause,
    Play,
    Check,
  } from "lucide-svelte";
  import {
    DefaultConfig,
    defaultLlmModelId,
    llmModelDef,
    LOCAL_VISION_ENABLED,
    localVisionAvailable,
    visibleLlmModels,
  } from "@/lib/configs";
  import { checkWebGPUFeature } from "@/lib/hardware";
  import type { MLCEngine } from "@mlc-ai/web-llm";
  import { createLlmEngine } from "@/lib/llm-engine";
  import { isAbortError, clearPartialDownload } from "@/lib/utils";

  let {
    selectedLlmModel = $bindable(defaultLlmModelId()),
    llmVision = $bindable(DefaultConfig.llmVision),
    onBack,
    onNext,
  }: {
    selectedLlmModel?: string;
    llmVision?: boolean;
    onBack: () => void;
    onNext: () => void;
  } = $props();

  // A VLM row is selectable only when this build can actually run its vision
  // path; local vision is disabled, so VLM rows stay hidden.
  const browserLlmModels = visibleLlmModels().filter(
    (m) => m.vision !== true || localVisionAvailable(m.id),
  );

  let selectedDef = $derived(llmModelDef(selectedLlmModel));
  let visionCapable = $derived(
    selectedDef.vision === true && localVisionAvailable(selectedDef.id),
  );

  // Switching to a text-only model must not leave a stale vision flag on.
  $effect(() => {
    if (!visionCapable && llmVision) llmVision = false;
  });
  let llmDownloading = $state(false);
  let llmPaused = $state(false);
  let llmProgress = $state(0);
  let llmProgressText = $state("Preparing...");
  let llmDone = $state(false);
  let llmError = $state<string | null>(null);
  let llmEngine: MLCEngine | null = null;
  let abortController: AbortController | null = null;

  /**
   * null = not probed / unknown → show everything.
   * false = adapter lacks `shader-f16` → WebLLM's `reload()` would throw
   * `ShaderF16SupportError` after the download, so the row is disabled.
   */
  let hasShaderF16 = $state<boolean | null>(null);

  function blockedByFeature(modelId: string): boolean {
    if (hasShaderF16 !== false) return false;
    return browserLlmModels.some(
      (m) => m.id === modelId && m.requiresFeature === "shader-f16",
    );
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
    const needsProjector = llmVision && visionCapable;
    if (model && !llmDownloading) {
      void checkLlmStatus(needsProjector);
    }
  });

  onMount(() => {
    // Feature gate for shader-f16 models: unknown → keep every row enabled.
    void checkWebGPUFeature("shader-f16").then((ok) => {
      hasShaderF16 = ok;
    });
  });


  async function startLlmDownload() {
    if (llmDownloading) return;
    llmDownloading = true;
    llmPaused = false;
    llmDone = false;
    llmError = null;
    if (!llmPaused) {
      llmProgress = 0;
      llmProgressText = "Initializing...";
    }
    
    abortController = new AbortController();
    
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
          abortController.signal,
          llmVision && visionCapable,
        );
        llmProgress = 100;
      } else {
        // WebLLM: create engine and start loading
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
      // Pause/Resume (abort) is user intent - not a failure.
      if (isAbortError(err)) {
        llmPaused = true;
        llmProgressText = "Download paused.";
        return;
      }
      llmError =
        err?.message ??
        "Download failed. Please check your connection and try again.";
    } finally {
      llmDownloading = false;
      abortController = null;
      if (llmEngine && !llmDone) {
        try {
          await llmEngine.unload();
        } catch {}
        llmEngine = null;
      }
    }
  }

  async function pauseLlmDownload() {
    if (!llmDownloading) return;
    
    const def = llmModelDef(selectedLlmModel);
    if (def.engine === "wllama" && abortController) {
      // For wllama: abort the fetch, chunks are preserved
      abortController.abort();
    } else if (llmEngine) {
      // For WebLLM: unload the engine to stop download
      try {
        await llmEngine.unload();
      } catch {}
      llmEngine = null;
    }
  }

  function resumeLlmDownload() {
    if (llmDownloading) return;
    startLlmDownload();
  }

  async function stopLlmDownload() {
    const def = llmModelDef(selectedLlmModel);
    
    // Stop ongoing download
    if (abortController) {
      abortController.abort();
    }
    
    if (llmEngine) {
      try {
        await llmEngine.unload();
      } catch {}
      llmEngine = null;
    }
    
    // Clear cached chunks for wllama
    if (def?.engine === "wllama" && def.repo && def.file) {
      clearPartialDownload(def.repo, def.file);
      if (def.mmprojFile) {
        clearPartialDownload(
          def.mmprojRepo ?? def.repo,
          def.mmprojFile,
        );
      }
    }

    llmDownloading = false;
    llmPaused = false;
    llmDone = false;
    llmProgress = 0;
    llmProgressText = "Preparing...";
    llmError = null;
    abortController = null;
  }
</script>

<div class="space-y-4">
  <div>
    <h2 class="text-base font-display font-bold text-[var(--text-primary)]">
      Local Language Model
    </h2>
    <p class="text-xs text-[var(--text-muted)] mt-0.5">
      Download on-device LLM weights for offline translation.
    </p>
  </div>

  <!-- Model selection grid: scrolls so every row stays reachable -->
  <div
    class="max-h-[min(48vh,420px)] overflow-y-auto overscroll-contain custom-scrollbar pr-1 -mr-1"
  >
    <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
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
          <span class="badge-cyber is-amber text-[10px] !py-0.5 !px-1.5 font-mono">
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
            ? ` · +${Math.round((model.mmprojBytes ?? 0) / 1024 / 1024)} MB vision projector`
            : ""}{blocked ? " · GPU lacks shader-f16" : ""}
        </p>
      </button>
      {/each}
    </div>
  </div>

  <!-- Local vision is disabled for now (LOCAL_VISION_ENABLED): VLM rows stay
       hidden, so this toggle is only rendered after a future re-enable. -->
  {#if LOCAL_VISION_ENABLED}
    <label
      class="flex items-start gap-3 p-3 rounded-xl border border-[var(--border-line)] bg-[var(--bg-void)] transition-colors {visionCapable
        ? 'cursor-pointer hover:border-[var(--border-line)]/80'
        : 'opacity-60 cursor-not-allowed'}"
    >
      <input
        type="checkbox"
        bind:checked={llmVision}
        disabled={!visionCapable || llmDownloading}
        class="peer sr-only"
      />
      <span
        class="mt-0.5 h-4 w-4 shrink-0 rounded-[4px] border border-[var(--border-line)] bg-[var(--surface-panel)] peer-checked:bg-[var(--accent-cyan)] peer-checked:border-[var(--accent-cyan)] transition-all flex items-center justify-center"
      >
        <Check
          size={11}
          class="text-[#05040b] scale-0 peer-checked:scale-100 transition-transform stroke-[3]"
        />
      </span>
      <span>
        <span class="text-xs font-medium text-[var(--text-primary)]">
          Enable Vision Mode
        </span>
        <span class="block text-[10px] text-[var(--text-dim)] font-normal leading-snug mt-0.5">
          {#if visionCapable}
            Reads page crops directly instead of OCR text. Downloads the
            {Math.round((selectedDef.mmprojBytes ?? 0) / 1024 / 1024)} MB
            multimodal projector.
          {:else}
            Select a vision-capable GGUF model to enable this.
          {/if}
        </span>
      </span>
    </label>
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
        Downloading Weights...
      {:else}
        <Download size={15} />
        Download Model Weights
      {/if}
    </button>

    {#if llmDownloading || llmPaused}
      <div
        in:fly={{ y: 6, duration: 200 }}
        class="space-y-1.5 p-3 rounded-xl bg-[var(--bg-void)] border border-[var(--border-line)]"
      >
        <div class="flex items-center justify-between text-xs">
          <span class="text-[var(--text-muted)]">
            {llmPaused ? "Paused" : "Downloading"}
          </span>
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
        <div class="flex items-center gap-2 pt-1">
          {#if llmPaused}
            <button
              type="button"
              onclick={resumeLlmDownload}
              class="flex-1 btn-primary !py-1.5 text-xs cursor-pointer flex items-center justify-center gap-1.5"
            >
              <Play size={13} />
              Resume
            </button>
          {:else if llmDownloading}
            <button
              type="button"
              onclick={pauseLlmDownload}
              disabled={llmProgress >= 100}
              class="flex-1 btn-ghost !py-1.5 text-xs cursor-pointer flex items-center justify-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Pause size={13} />
              Pause
            </button>
          {/if}
          <button
            type="button"
            onclick={stopLlmDownload}
            disabled={llmProgress >= 100}
            title="Stop and clear cached chunks (download starts from 0 next time)"
            class="flex-1 btn-ghost !py-1.5 text-xs cursor-pointer flex items-center justify-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <Square size={13} />
            Stop
          </button>
        </div>
      </div>
    {/if}
  {:else}
    <div
      in:fly={{ y: 6, duration: 200 }}
      class="flex items-center gap-2.5 p-3 bg-[var(--bg-void)] border border-[var(--accent-emerald)]/40 rounded-xl"
    >
      <CircleCheck size={16} class="text-[var(--accent-emerald)] shrink-0" />
      <p class="text-xs font-medium text-[var(--text-primary)]">
        Model weights downloaded and ready for offline use.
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

  <!-- Navigation -->
  <div class="flex items-center gap-2.5 pt-2 border-t border-[var(--border-faint)]">
    <button
      type="button"
      onclick={onBack}
      class="btn-ghost flex-1 text-xs !py-2.5 cursor-pointer"
    >
      Back
    </button>
    <button
      type="button"
      onclick={onNext}
      disabled={!llmDone}
      class="btn-primary flex-1 text-xs !py-2.5 font-bold cursor-pointer disabled:bg-none disabled:bg-[var(--surface-panel-alt)] disabled:border-[var(--border-line)] disabled:text-[var(--text-dim)] disabled:opacity-60 disabled:shadow-none disabled:cursor-not-allowed"
    >
      Continue
      <ChevronRight size={14} />
    </button>
  </div>
</div>
