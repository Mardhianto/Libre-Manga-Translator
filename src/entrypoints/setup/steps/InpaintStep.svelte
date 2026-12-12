<script lang="ts">
  import { onMount, onDestroy, untrack } from "svelte";
  import {
    Check,
    LoaderCircle,
    CircleCheck,
    CircleAlert,
    Download,
    ChevronRight,
    Play,
    Pause,
    Square,
  } from "lucide-svelte";
  import { DefaultConfig } from "@/lib/configs";
  import { isArtifactCached } from "@/lib/utils";
  import {
    INPAINT_MODELS,
    INPAINT_MODEL_ORDER,
    inpaintModelSpec,
    pickCachedInpaintModel,
  } from "@/lib/inpaint/models";
  import { normalizeInpaintModel, type InpaintModel } from "@/lib/inpaint/types";
  import {
    inpaintDownloadJob,
    startManagedDownload,
    pauseManagedDownload,
    discardManagedDownload,
    getManagedDownloads,
    onManagedDownloadProgress,
    type ManagedDownloadSnapshot,
  } from "@/lib/download-client";

  let {
    selectedInpaintMethod = $bindable("fast"),
    selectedInpaintModel = $bindable(DefaultConfig.inpaintModel),
    onBack,
    onComplete,
  }: {
    selectedInpaintMethod?: "fast" | "quality";
    selectedInpaintModel?: string;
    onBack: () => void;
    onComplete: () => void;
  } = $props();

  const spec = $derived(inpaintModelSpec(selectedInpaintModel));

  let modelDownloading = $state(false);
  let modelPaused = $state(false);
  let modelDownloaded = $state(false);
  let modelChecked = $state(false);
  let modelProgress = $state(0);
  let modelProgressText = $state("");
  let modelError = $state<string | null>(null);
  let prevInpaintMethod = untrack(() => selectedInpaintMethod);
  let prevInpaintModel = untrack(() => selectedInpaintModel);
  let unsubProgress: (() => void) | null = null;
  /** An explicit chip click wins over cached-model auto-selection. */
  let userPickedModel = false;
  // Guards stale probes when auto-selection changes the model mid-probe.
  let probeSeq = 0;

  /** Fold a background-manager snapshot into this step's status UI. */
  function applyModelSnap(snap: ManagedDownloadSnapshot) {
    if (snap.key !== spec.downloadKey) return;
    if (snap.status === "downloading" || snap.status === "paused" || snap.status === "error") {
      modelDownloading = snap.status === "downloading";
      modelPaused = snap.status === "paused";
      modelError = snap.status === "error" ? (snap.error ?? `Failed to download ${spec.label} model weights.`) : null;
      modelProgress = Math.round(snap.fraction * 100);
      if (snap.status === "paused") {
        modelProgressText = `Paused at ${modelProgress}% — resume to continue.`;
      } else if (snap.status === "downloading") {
        modelProgressText = `${(snap.loaded / 1024 / 1024).toFixed(1)} MB${snap.total > 0 ? ` / ${(snap.total / 1024 / 1024).toFixed(1)} MB` : ""}`;
      }
    } else if (snap.status === "done") {
      modelDownloading = false;
      modelPaused = false;
      void checkModelStatus();
    } else {
      // idle (discarded via Stop): reset progress UI.
      modelDownloading = false;
      modelPaused = false;
      modelProgress = 0;
      modelProgressText = "Download stopped.";
    }
  }

  async function refreshDl() {
    const all = await getManagedDownloads();
    applyModelSnap(all[spec.downloadKey]);
  }

  async function checkModelStatus(): Promise<boolean> {
    modelError = null;
    const seq = ++probeSeq;
    const wanted = spec;
    const cached = await isArtifactCached(wanted.repo, wanted.path);
    if (seq !== probeSeq) return modelDownloaded;
    modelChecked = true;
    // The pipeline only consumes the weights in Quality mode; the Quality
    // option's badge still reflects the selected model's download size.
    modelDownloaded =
      selectedInpaintMethod === "quality" ? cached : false;
    return cached;
  }

  /**
   * Prefer weights already on disk. The wizard opens with the stored model
   * (default LaMa), so a cached AOT used to show 207 MB and ask for a second
   * download. Both cached → keep the current choice; explicit chip click wins.
   */
  async function autoSelectCachedModel() {
    if (userPickedModel) return;
    const current = normalizeInpaintModel(selectedInpaintModel);
    const flags: Partial<Record<InpaintModel, boolean>> = {};
    await Promise.all(
      INPAINT_MODEL_ORDER.map(async (id) => {
        const model = INPAINT_MODELS[id];
        flags[id] = await isArtifactCached(model.repo, model.path);
      }),
    );
    const picked = pickCachedInpaintModel(current, flags);
    if (picked !== current) selectedInpaintModel = picked;
  }

  // Opt-in downloads owned by the background manager (same contract as the
  // other wizard steps) — pausing here can resume in popup/sidebar and
  // vice versa. The cache probe stays the source of truth for completion.
  async function startModelDownload() {
    if (selectedInpaintMethod !== "quality") return;
    if (modelDownloading) return;
    modelDownloading = true;
    modelPaused = false;
    modelError = null;
    modelProgressText = "Connecting...";
    try {
      await startManagedDownload(inpaintDownloadJob(selectedInpaintModel));
      await checkModelStatus();
    } catch (err: any) {
      modelError = err?.message ?? `Failed to download ${spec.label} model weights.`;
      modelDownloading = false;
    }
    await refreshDl();
  }

  async function pauseModelDownload() {
    if (!modelDownloading || modelPaused) return;
    await pauseManagedDownload(spec.downloadKey);
    await refreshDl();
  }

  async function stopModelDownload() {
    await discardManagedDownload(spec.downloadKey);
    modelPaused = false;
    modelDownloading = false;
    modelProgress = 0;
    modelProgressText = "Download stopped.";
    modelError = null;
  }

  function selectModel(model: string) {
    if (selectedInpaintModel === model) return;
    userPickedModel = true;
    selectedInpaintModel = model;
    modelChecked = false;
    modelDownloaded = false;
    modelDownloading = false;
    modelPaused = false;
    modelProgress = 0;
    modelProgressText = "";
    modelError = null;
    void checkModelStatus();
    void refreshDl();
  }

  // Opt-in downloads: check cache on entry / method switch, never auto-fetch.
  onMount(() => {
    void autoSelectCachedModel();
    void checkModelStatus();
    void refreshDl();
    unsubProgress = onManagedDownloadProgress(applyModelSnap);
  });

  onDestroy(() => {
    unsubProgress?.();
  });

  $effect(() => {
    if (selectedInpaintMethod && selectedInpaintMethod !== prevInpaintMethod) {
      prevInpaintMethod = selectedInpaintMethod;
      modelDownloaded = false;
      modelPaused = false;
      modelDownloading = false;
      modelProgress = 0;
      modelProgressText = "";
      modelError = null;
      checkModelStatus();
      void refreshDl();
    }
  });

  $effect(() => {
    if (selectedInpaintModel && selectedInpaintModel !== prevInpaintModel) {
      prevInpaintModel = selectedInpaintModel;
      void checkModelStatus();
      void refreshDl();
    }
  });
</script>

<div class="space-y-4">
  <div>
    <h2 class="text-base font-display font-bold text-[var(--text-primary)]">
      Inpainting &amp; Redraw
    </h2>
    <p class="text-xs text-[var(--text-muted)] mt-0.5">
      Configure how original text is cleared before rendering translated text.
    </p>
  </div>

  <!-- 2 Balanced Inpainting Options -->
  <div class="space-y-2.5">
    <button
      type="button"
      onclick={() => (selectedInpaintMethod = "fast")}
      disabled={modelDownloading || modelPaused}
      class="w-full p-3.5 rounded-xl border text-left cursor-pointer transition-all disabled:opacity-60 disabled:cursor-not-allowed flex items-start justify-between gap-3 bg-[var(--bg-void)]
        {selectedInpaintMethod === 'fast'
        ? 'border-[var(--accent-cyan)] shadow-[0_0_14px_var(--accent-cyan-glow)]'
        : 'border-[var(--border-line)] hover:border-[var(--border-line)]/80'}"
    >
      <div class="min-w-0">
        <div class="flex items-center gap-2 mb-1">
          <span
            class="text-xs font-display font-bold {selectedInpaintMethod === 'fast'
              ? 'text-[var(--accent-cyan)]'
              : 'text-[var(--text-primary)]'}"
          >
            Fast (Recommended)
          </span>
          <span class="badge-cyber is-cyan text-[9px] !py-0.5 !px-1.5">
            0 MB Extra
          </span>
        </div>
        <p
          class="text-[11px] leading-snug {selectedInpaintMethod === 'fast'
            ? 'text-[var(--text-primary)]'
            : 'text-[var(--text-muted)]'}"
        >
          Model-free ladder: planar fill, bilateral denoise, and Telea. Instant, zero extra memory, perfectly cleans flat and screentone paper.
        </p>
      </div>
      <div
        class="w-4 h-4 rounded-full border border-[var(--border-line)] flex items-center justify-center shrink-0 {selectedInpaintMethod ===
        'fast'
          ? 'border-[var(--accent-cyan)]'
          : ''}"
      >
        {#if selectedInpaintMethod === "fast"}
          <div
            class="w-2 h-2 rounded-full bg-[var(--accent-cyan)] shadow-[0_0_6px_var(--accent-cyan-glow)]"
          ></div>
        {/if}
      </div>
    </button>

    <button
      type="button"
      onclick={() => (selectedInpaintMethod = "quality")}
      disabled={modelDownloading || modelPaused}
      class="w-full p-3.5 rounded-xl border text-left cursor-pointer transition-all disabled:opacity-60 disabled:cursor-not-allowed flex items-start justify-between gap-3 bg-[var(--bg-void)]
        {selectedInpaintMethod === 'quality'
        ? 'border-[var(--accent-cyan)] shadow-[0_0_14px_var(--accent-cyan-glow)]'
        : 'border-[var(--border-line)] hover:border-[var(--border-line)]/80'}"
    >
      <div class="min-w-0">
        <div class="flex items-center gap-2 mb-1">
          <span
            class="text-xs font-display font-bold {selectedInpaintMethod === 'quality'
              ? 'text-[var(--accent-cyan)]'
              : 'text-[var(--text-primary)]'}"
          >
            Quality (Neural Redraw)
          </span>
          {#if !modelChecked}
            <span class="badge-cyber text-[9px] !py-0.5 !px-1.5">
              checking…
            </span>
          {:else}
            <span class="badge-cyber text-[9px] !py-0.5 !px-1.5">
              {spec.sizeLabel}
            </span>
          {/if}
        </div>
        <p
          class="text-[11px] leading-snug {selectedInpaintMethod === 'quality'
            ? 'text-[var(--text-primary)]'
            : 'text-[var(--text-muted)]'}"
        >
          Finetuned neural inpainter that reconstructs halftone and complex art textures behind speech bubbles.
        </p>
      </div>
      <div
        class="w-4 h-4 rounded-full border border-[var(--border-line)] flex items-center justify-center shrink-0 {selectedInpaintMethod ===
        'quality'
          ? 'border-[var(--accent-cyan)]'
          : ''}"
      >
        {#if selectedInpaintMethod === "quality"}
          <div
            class="w-2 h-2 rounded-full bg-[var(--accent-cyan)] shadow-[0_0_6px_var(--accent-cyan-glow)]"
          ></div>
        {/if}
      </div>
    </button>
  </div>

  <!-- Model Chooser (Quality only) -->
  {#if selectedInpaintMethod === "quality"}
    <div class="grid grid-cols-2 gap-2">
      {#each INPAINT_MODEL_ORDER as id}
        {@const model = INPAINT_MODELS[id]}
        {@const isActive = selectedInpaintModel === id}
        <button
          type="button"
          onclick={() => selectModel(id)}
          disabled={modelDownloading || modelPaused}
          class="p-2.5 rounded-lg border text-left transition-all cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed
          {isActive
            ? 'border-[var(--accent-emerald)] bg-[var(--surface-panel-alt)]'
            : 'border-[var(--border-line)] bg-[var(--bg-void)] hover:border-[var(--border-line)]/80'}"
        >
          <div class="flex items-center justify-between gap-1 mb-0.5">
            <span class="block font-semibold text-[11px] {isActive ? 'text-[var(--accent-emerald)]' : 'text-[var(--text-primary)]'}">
              {model.label}
            </span>
            <span class="badge-cyber {isActive ? 'is-emerald' : 'is-cyan'} text-[9px] !py-0.5 !px-1.5">
              {model.sizeLabel}
            </span>
          </div>
          <span class="block text-[10px] leading-tight text-[var(--text-muted)]">
            {model.description}
          </span>
        </button>
      {/each}
    </div>

    <!-- Download Card / Status -->
    <div
      class="flex flex-col gap-2 p-3.5 rounded-xl border transition-colors bg-[var(--bg-void)]
        {modelDownloaded
        ? 'border-[var(--accent-emerald)]/40'
        : modelError
          ? 'border-[var(--accent-rose)]/40'
          : modelDownloading
            ? 'border-[var(--accent-cyan)]/40'
            : 'border-[var(--border-line)]'}"
    >
      <div class="flex items-center justify-between gap-2">
        <div class="flex items-center gap-2 min-w-0">
          {#if modelPaused}
            <Pause size={15} class="text-[var(--accent-amber)] shrink-0" />
            <span class="text-xs font-medium text-[var(--accent-amber)] truncate">
              {modelProgressText || `Paused at ${modelProgress}%`}
            </span>
          {:else if modelDownloading}
            <LoaderCircle size={15} class="animate-spin text-[var(--accent-cyan)] shrink-0" />
            <span class="text-xs font-medium text-[var(--accent-cyan)] truncate">
              Downloading {spec.label} weights ({spec.sizeLabel})...
            </span>
          {:else if modelDownloaded}
            <CircleCheck size={15} class="text-[var(--accent-emerald)] shrink-0" />
            <span class="text-xs font-medium text-[var(--text-primary)] truncate">
              {spec.label} weights cached and ready.
            </span>
          {:else if modelError}
            <CircleAlert size={15} class="text-[var(--accent-rose)] shrink-0" />
            <span class="text-xs text-[var(--accent-rose)] truncate">
              {modelError}
            </span>
          {:else}
            <Download size={15} class="text-[var(--text-dim)] shrink-0" />
            <span class="text-xs text-[var(--text-muted)] truncate">
              {spec.label} weights ({spec.sizeLabel}) not yet downloaded — you choose when to download.
            </span>
          {/if}
        </div>

        <div class="flex items-center gap-1.5 shrink-0">
          {#if modelDownloading && !modelPaused}
            <button
              type="button"
              onclick={pauseModelDownload}
              title="Pause download (keeps progress)"
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Pause size={13} />
              Pause
            </button>
            <button
              type="button"
              onclick={stopModelDownload}
              title="Stop download (discards progress)"
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Square size={13} />
              Stop
            </button>
          {:else if modelPaused}
            <button
              type="button"
              onclick={startModelDownload}
              title="Resume download from where it paused"
              class="btn-primary !py-1 !px-2.5 text-xs font-bold shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Play size={13} />
              Resume
            </button>
            <button
              type="button"
              onclick={stopModelDownload}
              title="Stop download (discards progress)"
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Square size={13} />
              Stop
            </button>
          {:else if !modelDownloaded && !modelError}
            <button
              type="button"
              onclick={startModelDownload}
              class="btn-primary !py-1 !px-2.5 text-xs font-bold shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Download size={13} />
              Download Now
            </button>
          {:else if modelError}
            <button
              type="button"
              onclick={startModelDownload}
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Play size={13} />
              Retry
            </button>
          {/if}
        </div>
      </div>

      {#if modelDownloading || modelPaused}
        <div class="space-y-1">
          <div
            class="h-1.5 bg-[var(--surface-panel)] rounded-full overflow-hidden border border-[var(--border-faint)]"
          >
            <div
              class="h-full bg-[var(--accent-cyan)] shadow-[0_0_8px_var(--accent-cyan-glow)] rounded-full transition-all duration-300"
              style="width: {modelProgress}%"
            ></div>
          </div>
          <div class="flex justify-between text-[10px] text-[var(--text-dim)] font-mono">
            <span>{modelProgressText}</span>
            <span>{modelProgress}%</span>
          </div>
        </div>
      {/if}
    </div>
  {:else}
    <div
      class="flex items-center gap-2 p-3 bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-xl text-xs text-[var(--text-muted)]"
    >
      <Check size={14} class="text-[var(--accent-emerald)] shrink-0" />
      <span>Built-in mathematical ladder active. Zero extra downloads required.</span>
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
      onclick={onComplete}
      disabled={selectedInpaintMethod === "quality" && (!modelDownloaded || modelDownloading || modelPaused)}
      class="btn-primary flex-1 text-xs !py-2.5 font-bold cursor-pointer disabled:bg-none disabled:bg-[var(--surface-panel-alt)] disabled:border-[var(--border-line)] disabled:text-[var(--text-dim)] disabled:opacity-60 disabled:shadow-none disabled:cursor-not-allowed"
    >
      {#if modelDownloading}
        <LoaderCircle size={14} class="animate-spin" />
        Downloading...
      {:else if modelPaused}
        <Pause size={14} />
        Paused
      {:else}
        Complete Setup
        <ChevronRight size={14} />
      {/if}
    </button>
  </div>
</div>
