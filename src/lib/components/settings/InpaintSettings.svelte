<script lang="ts">
  import { onMount, onDestroy } from "svelte";
  import { DefaultConfig } from "@/lib/configs";
  import { normalizeInpaintMethod } from "@/lib/inpaint/ladder";
  import {
    INPAINT_MODELS,
    INPAINT_MODEL_ORDER,
    inpaintModelSpec,
    pickCachedInpaintModel,
  } from "@/lib/inpaint/models";
  import { normalizeInpaintModel, type InpaintModel } from "@/lib/inpaint/types";
  import { probeArtifactsCached } from "@/lib/utils";
  import {
    inpaintDownloadJob,
    getManagedDownloads,
    onManagedDownloadProgress,
    pauseManagedDownload,
    startManagedDownload,
    type ManagedDownloadSnapshot,
  } from "@/lib/download-client";
  import { Info, Download, LoaderCircle, CircleCheck, CircleAlert, Play, Pause } from "lucide-svelte";

  let {
    inpaintMethod = $bindable(DefaultConfig.inpaintMethod),
    inpaintModel = $bindable(DefaultConfig.inpaintModel),
    alwaysInpaint = $bindable(DefaultConfig.alwaysInpaint),
  }: {
    inpaintMethod: string;
    inpaintModel?: string;
    alwaysInpaint?: boolean;
  } = $props();

  const spec = $derived(inpaintModelSpec(inpaintModel));

  let modelCached = $state(false);
  let modelChecked = $state(false);
  let downloading = $state(false);
  let paused = $state(false);
  let progress = $state(0);
  let progressText = $state("");
  let downloadError = $state<string | null>(null);
  let unsubProgress: (() => void) | null = null;
  let unwatchSettings: (() => void) | null = null;
  // Guards stale probes when the user flips models quickly.
  let probeSeq = 0;
  /** An explicit chip click wins over cached-model auto-selection. */
  let userPickedModel = false;

  function applySnap(snap: ManagedDownloadSnapshot | undefined) {
    if (!snap || snap.key !== spec.downloadKey) return;
    if (snap.status === "downloading" || snap.status === "paused" || snap.status === "error") {
      downloading = snap.status === "downloading";
      paused = snap.status === "paused";
      downloadError = snap.status === "error" ? (snap.error ?? `Failed to download ${spec.label} model weights.`) : null;
      progress = Math.round(snap.fraction * 100);
      if (snap.status === "paused") {
        progressText = `Paused at ${progress}% — resume to continue.`;
      } else if (snap.status === "downloading") {
        progressText = snap.fileLabel
          ? `${snap.fileLabel}: ${(snap.loaded / 1024 / 1024).toFixed(1)} MB${snap.total > 0 ? ` / ${(snap.total / 1024 / 1024).toFixed(1)} MB` : ""}`
          : `${progress}%`;
      }
    } else {
      downloading = false;
      paused = false;
      if (snap.status === "done") void probeModel();
    }
  }

  async function refreshDownloads() {
    const all = await getManagedDownloads();
    applySnap(all[spec.downloadKey]);
  }

  async function probeModel() {
    const seq = ++probeSeq;
    const wanted = spec;
    try {
      // Routed through background: Sidebar runs in page content context whose
      // CacheStorage partition is invisible to the extension partition where
      // the wizard/popup/offscreen download. Direct isArtifactCached() here
      // would always read false after a wizard download.
      const [cached] = await probeArtifactsCached([
        { repo: wanted.repo, path: wanted.path },
      ]);
      if (seq !== probeSeq) return;
      modelCached = cached ?? false;
      modelChecked = true;
    } catch {
      if (seq !== probeSeq) return;
      modelCached = false;
      modelChecked = true;
    }
  }

  /**
   * Prefer weights already on disk. The stored model defaults to LaMa, so a
   * cached AOT used to show 207 MB and a download prompt. Both cached → keep
   * the current choice; an explicit chip click wins.
   */
  async function autoSelectCachedModel() {
    if (userPickedModel) return;
    const current = normalizeInpaintModel(inpaintModel);
    let flags: Partial<Record<InpaintModel, boolean>>;
    try {
      const results = await probeArtifactsCached(
        INPAINT_MODEL_ORDER.map((id) => ({
          repo: INPAINT_MODELS[id].repo,
          path: INPAINT_MODELS[id].path,
        })),
      );
      flags = Object.fromEntries(
        INPAINT_MODEL_ORDER.map((id, i) => [id, results[i] === true]),
      );
    } catch {
      return;
    }
    const picked = pickCachedInpaintModel(current, flags);
    if (picked !== current) {
      modelChecked = false;
      modelCached = false;
      inpaintModel = picked;
    }
  }

  /** Reset per-model state, then probe the newly selected spec. */
  function selectModel(model: string) {
    if (inpaintModel === model) return;
    userPickedModel = true;
    inpaintModel = model;
    modelCached = false;
    modelChecked = false;
    downloading = false;
    paused = false;
    progress = 0;
    progressText = "";
    downloadError = null;
    void probeModel();
    void refreshDownloads();
  }

  onMount(() => {
    void autoSelectCachedModel();
    void probeModel();
    void refreshDownloads();
    unsubProgress = onManagedDownloadProgress(applySnap);
    // The pipeline auto-switches a weightless Quality back to Fast at
    // translate time (offscreen guard) — reflect that here while open.
    try {
      unwatchSettings = storage.watch("sync:inpaint-method", (v) => {
        if (typeof v === "string") inpaintMethod = normalizeInpaintMethod(v);
      });
      // Keep a second watcher: the model can be changed from the popup while
      // this panel is mounted.
      const unwatchModel = storage.watch("sync:inpaint-model", (v) => {
        if (typeof v === "string") inpaintModel = normalizeInpaintModel(v);
      });
      const unwatchMethod = unwatchSettings;
      unwatchSettings = () => {
        unwatchMethod?.();
        unwatchModel();
      };
    } catch {}
  });

  onDestroy(() => {
    unsubProgress?.();
    try {
      unwatchSettings?.();
    } catch {}
  });

  // Re-probe when Quality becomes active or the selected model changes (e.g.
  // weights downloaded in the wizard while the sidebar was already mounted).
  $effect(() => {
    if (inpaintMethod === "quality") {
      void inpaintModel;
      void probeModel();
      void refreshDownloads();
    }
  });

  async function startDownload() {
    if (downloading) return;
    downloadError = null;
    await startManagedDownload(inpaintDownloadJob(inpaintModel));
    await probeModel();
    await refreshDownloads();
  }

  // Single-button Download ⇄ Pause / Resume, owned by the background
  // download manager — no Stop in this compact UI.
  async function toggleDownload() {
    if (downloading && !paused) {
      await pauseManagedDownload(spec.downloadKey);
    } else {
      await startDownload();
    }
    await refreshDownloads();
  }

  // Manual opt-in only: selecting Quality never auto-downloads (consistent
  // with the setup wizard). The pipeline guard falls back to Fast when the
  // selected model's weights are missing at translate time.
  function handleSelectQuality() {
    inpaintMethod = "quality";
    void autoSelectCachedModel();
    void probeModel();
  }

  const OPTIONS = [
    {
      id: "fast",
      label: "Fast",
      desc: "Model-Free Ladder (Telea)",
    },
    {
      id: "quality",
      label: "Quality",
      desc: "Neural redraw, with Fast fallback",
    },
  ];
</script>

<div class="space-y-1.5">
  <span class="kicker ml-0.5">
    Inpainting
  </span>
  <div class="panel-card !p-2.5 space-y-2.5">
    <div class="grid grid-cols-2 gap-2">
      {#each OPTIONS as opt}
        {@const isSelected = inpaintMethod === opt.id}
        <button
          type="button"
          onclick={() => {
            if (opt.id === "quality") {
              handleSelectQuality();
            } else {
              inpaintMethod = opt.id;
            }
          }}
          class="p-2 rounded-lg border text-left transition-all cursor-pointer flex flex-col justify-between
          {isSelected
            ? (opt.id === 'quality'
                ? 'border-[var(--accent-emerald)] bg-[var(--surface-panel-alt)] text-[var(--accent-emerald)] font-medium shadow-[0_0_8px_var(--accent-emerald-glow)]'
                : 'border-[var(--accent-cyan)] bg-[var(--surface-panel-alt)] text-[var(--accent-cyan)] font-medium shadow-[0_0_8px_var(--accent-cyan-glow)]')
            : 'border-[var(--border-line)] bg-[var(--bg-void)] text-[var(--text-primary)] hover:border-[var(--border-line)]/80'}"
        >
          <div>
            <div class="flex items-center justify-between gap-1 mb-0.5">
              <span class="block font-semibold text-xs {isSelected ? (opt.id === 'quality' ? 'text-[var(--accent-emerald)]' : 'text-[var(--accent-cyan)]') : 'text-[var(--text-primary)]'}">
                {opt.label}
              </span>
              {#if opt.id === "quality"}
                {#if !modelChecked}
                  <span class="badge-cyber is-cyan">
                    Checking…
                  </span>
                {:else if modelCached}
                  <span class="badge-cyber is-emerald">
                    Cached
                  </span>
                {:else if downloading}
                  <span class="badge-cyber is-cyan">
                    {progress}%
                  </span>
                {:else}
                  <span class="badge-cyber is-amber">
                    {spec.sizeLabel}
                  </span>
                {/if}
              {:else}
                <span class="badge-cyber is-cyan">
                  0 MB
                </span>
              {/if}
            </div>
            <span class="block text-[11px] leading-tight {isSelected ? 'text-[var(--text-primary)]' : 'text-[var(--text-muted)]'}">
              {opt.desc}
            </span>
          </div>
        </button>
      {/each}
    </div>

    {#if inpaintMethod === "quality"}
      <!-- Model chooser: LaMa stays the default, AOT-GAN is the small/fast option. -->
      <div class="grid grid-cols-2 gap-1.5">
        {#each INPAINT_MODEL_ORDER as id}
          {@const model = INPAINT_MODELS[id]}
          {@const isActive = inpaintModel === id}
          <button
            type="button"
            onclick={() => selectModel(id)}
            class="p-2 rounded-lg border text-left transition-all cursor-pointer
            {isActive
              ? 'border-[var(--accent-emerald)] bg-[var(--surface-panel-alt)]'
              : 'border-[var(--border-line)] bg-[var(--bg-void)] hover:border-[var(--border-line)]/80'}"
          >
            <div class="flex items-center justify-between gap-1">
              <span class="block font-semibold text-[11px] {isActive ? 'text-[var(--accent-emerald)]' : 'text-[var(--text-primary)]'}">
                {model.label}
              </span>
              <span class="badge-cyber {isActive ? 'is-emerald' : 'is-cyan'}">
                {model.sizeLabel}
              </span>
            </div>
            <span class="block text-[10px] leading-tight text-[var(--text-muted)]">
              {model.description}
            </span>
          </button>
        {/each}
      </div>

      <!-- Download & cache status for the selected Quality model -->
      <div
        class="flex flex-col gap-2 p-2.5 rounded-lg border transition-colors bg-[var(--bg-void)]
          {modelCached
          ? 'border-[var(--accent-emerald)]/40'
          : downloadError
            ? 'border-[var(--accent-rose)]/40'
            : downloading
              ? 'border-[var(--accent-cyan)]/40'
              : 'border-[var(--border-line)]'}"
      >
        <div class="flex items-center justify-between gap-2">
          <div class="flex items-center gap-2 min-w-0">
            {#if paused}
              <Pause size={14} class="text-[var(--accent-amber)] shrink-0" />
              <span class="text-xs font-medium text-[var(--accent-amber)] truncate">
                {progressText || `Paused at ${progress}%`}
              </span>
            {:else if downloading}
              <LoaderCircle size={14} class="animate-spin text-[var(--accent-cyan)] shrink-0" />
              <span class="text-xs font-medium text-[var(--accent-cyan)] truncate">
                Downloading {spec.label} weights ({spec.sizeLabel})...
              </span>
            {:else if modelCached}
              <CircleCheck size={14} class="text-[var(--accent-emerald)] shrink-0" />
              <span class="text-xs font-medium text-[var(--text-primary)] truncate">
                {spec.label} weights cached and ready.
              </span>
            {:else if downloadError}
              <CircleAlert size={14} class="text-[var(--accent-rose)] shrink-0" />
              <span class="text-xs text-[var(--accent-rose)] truncate">
                {downloadError}
              </span>
            {:else}
              <Download size={14} class="text-[var(--text-dim)] shrink-0" />
              <span class="text-xs text-[var(--text-muted)] truncate">
                {spec.label} weights ({spec.sizeLabel}) not yet downloaded.
              </span>
            {/if}
          </div>

          {#if downloading && !paused}
            <button
              type="button"
              onclick={toggleDownload}
              title="Pause download (keeps progress)"
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Pause size={13} />
              Pause
            </button>
          {:else if paused}
            <button
              type="button"
              onclick={toggleDownload}
              title="Resume download from where it paused"
              class="btn-primary !py-1 !px-2.5 text-xs font-bold shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Play size={13} />
              Resume
            </button>
          {:else if !modelCached && !downloadError}
            <button
              type="button"
              onclick={toggleDownload}
              class="btn-primary !py-1 !px-2.5 text-xs font-bold shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Download size={13} />
              Download Now
            </button>
          {:else if downloadError}
            <button
              type="button"
              onclick={toggleDownload}
              class="btn-ghost !py-1 !px-2.5 text-xs shrink-0 cursor-pointer flex items-center gap-1"
            >
              <Play size={13} />
              Retry
            </button>
          {/if}
        </div>

        {#if downloading || paused}
          <div class="space-y-1">
            <div class="h-1.5 bg-[var(--surface-panel)] rounded-full overflow-hidden border border-[var(--border-faint)]">
              <div
                class="h-full bg-[var(--accent-cyan)] shadow-[0_0_8px_var(--accent-cyan-glow)] rounded-full transition-all duration-300"
                style="width: {progress}%"
              ></div>
            </div>
            <div class="flex justify-between text-[10px] text-[var(--text-dim)] font-mono">
              <span>{progressText}</span>
              <span>{progress}%</span>
            </div>
          </div>
        {/if}
      </div>

      <div class="p-2 bg-[var(--bg-void)] border border-[var(--border-line)] rounded-lg text-[var(--text-muted)] text-[11px] leading-snug">
        <strong class="text-[var(--text-primary)] font-medium">Neural redraw:</strong> Reconstructs screentone and artwork behind text. Regions the selected model declines fall back into Fast automatically.
        {#if inpaintModel === "aot"}
          AOT-GAN is manga-tuned and much smaller; LaMa holds up better on detailed artwork.
        {:else}
          LaMa is the detailed-art default; AOT-GAN is smaller and faster.
        {/if}
      </div>
    {/if}

    <div class="flex items-center justify-between pt-2 border-t border-[var(--border-faint)]">
      <div class="flex flex-col">
        <span class="text-[13px] font-medium text-[var(--text-primary)]">
          Always inpaint
        </span>
        <span class="text-[11px] text-[var(--text-muted)]">
          Force inpainting even if quality checks decline (never leaves text area as-is)
        </span>
      </div>
      <label class="switch-cyber is-emerald">
        <input type="checkbox" bind:checked={alwaysInpaint} />
        <span class="track"><span class="thumb"></span></span>
      </label>
    </div>

    <div
      class="flex gap-1.5 p-2 bg-[var(--bg-void)] border border-[var(--border-line)] rounded-lg text-[var(--text-muted)] text-[11px] leading-snug"
    >
      <Info size={12} class="shrink-0 mt-0.5 text-[var(--accent-cyan)]" />
      <p>
        <strong class="font-semibold text-[var(--text-primary)]">Fast:</strong> Planar fill → bilateral denoise → Telea fast-marching.<br />
        <strong class="font-semibold text-[var(--text-primary)]">Quality:</strong> Standalone neural pass per region with Fast fallback.
      </p>
    </div>
  </div>
</div>
