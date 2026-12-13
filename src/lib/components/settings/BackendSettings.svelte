<script lang="ts">
  import {
    DefaultConfig,
    defaultLlmModelId,
    llmModelDef,
    LOCAL_VISION_ENABLED,
    localVisionAvailable,
    visibleLlmModels,
  } from "@/lib/configs";
  import { openSetupTab, probeLlmsCached } from "@/lib/utils";
  import { checkWebGPUFeature } from "@/lib/hardware";
  import {
    getManagedDownloads,
    onManagedDownloadProgress,
    type ManagedDownloadSnapshot,
  } from "@/lib/download-client";
  import { onMount, onDestroy } from "svelte";
  import ModelSelect from "@/lib/components/ui/ModelSelect.svelte";
  import type { RowDownloadState } from "@/lib/components/ui/ModelSelect.svelte";
  import {
    Check,
    Eye,
    EyeOff,
    LoaderCircle,
    Play,
  } from "lucide-svelte";

  let {
    currentMode = "webgpu",
    llmModel = $bindable(defaultLlmModelId()),
    llmTemperature = $bindable(DefaultConfig.llmTemperature),
    llmVision = $bindable(DefaultConfig.llmVision),
    serverVision = $bindable(DefaultConfig.serverVision),
    serverHost = $bindable(DefaultConfig.serverHost),
    serverSchema = $bindable(DefaultConfig.serverSchema),
    serverModel = $bindable(DefaultConfig.serverModel),
    serverNumCtx = $bindable(DefaultConfig.serverNumCtx),
    serverDisableThinking = $bindable(DefaultConfig.serverDisableThinking),
    useServerApiKey = $bindable(DefaultConfig.useServerApiKey),
    serverApiKey = $bindable(DefaultConfig.serverApiKey),
    geminiKey = $bindable(""),
    geminiModel = $bindable(DefaultConfig.geminiModels[0].id),
    cachedLlms = $bindable([]),
  }: {
    currentMode?: string;
    llmModel: string;
    llmTemperature: number;
    llmVision: boolean;
    serverVision: boolean;
    serverHost: string;
    serverSchema: string;
    serverModel: string;
    /** Requested context window; native Ollama only (LMT-024). */
    serverNumCtx: number;
    /** Suppress reasoning tokens where the backend supports it. */
    serverDisableThinking: boolean;
    useServerApiKey: boolean;
    serverApiKey: string;
    geminiKey: string;
    geminiModel: string;
    cachedLlms?: string[];
  } = $props();

  let showKey = $state(false);
  let showServerKey = $state(false);
  let serverTesting = $state(false);
  let loadingId: string | null = $state(null);
  let progress: Record<string, number> = $state({});
  let dlById: Record<string, RowDownloadState> = $state({});
  let unsubProgress: (() => void) | null = null;
  /** null = unknown → offer every model; false → drop shader-f16-only rows. */
  let hasShaderF16 = $state<boolean | null>(null);
  let serverTestResult = $state<{
    success: boolean;
    models?: string[];
    error?: string;
    provider?: "ollama" | "lmstudio" | "openai-compatible";
    suggestNativeOllama?: boolean;
    loadedContextLength?: number;
  } | null>(null);
  let deletingLlm = $state(false);
  let deletingLlmError = $state<string | null>(null);
  let showDeleteConfirm = $state(false);
  let llmProbing = $state(false);

  /** Local vision is a wllama-only feature; WebLLM VLM rows stay disabled. */
  const visionCapable = $derived(localVisionAvailable(llmModel));

  // A stale flag must not survive a model switch (or a stored text-only pick):
  // the offscreen branch fails loud, so keep the UI and the job in agreement.
  $effect(() => {
    if (!visionCapable && llmVision) llmVision = false;
  });

  // Intersect the stored list with real local-LLM weight presence.
  // The stored list is stale-prone (written once at setup download);
  // without this the selected row shows Active even when weights are gone.
  async function refreshLlmCacheStatus() {
    if (llmProbing) return;
    llmProbing = true;
    try {
      const listed = [...cachedLlms];
      const visibleIds = visibleLlmModels().map((m) => m.id);
      const candidates = [...new Set([...listed, llmModel, ...visibleIds])];
      const verified = await probeLlmsCached(candidates);
      cachedLlms = verified;
    } finally {
      llmProbing = false;
    }
  }

  function rowIdForKey(key: string): string | null {
    // WebLLM downloads use model IDs directly (e.g., "llama-3.2-1b")
    // Check if key matches any known model ID
    const modelIds = DefaultConfig.llmModels.map(m => m.id);
    return modelIds.includes(key) ? key : null;
  }

  /** Fold one manager snapshot into the single-button row state. */
  function applySnapshot(snap: any) {
    // Handle both ManagedDownloadSnapshot and WebLLM progress messages
    const key = snap.key ?? snap.modelId;
    const status = snap.status;
    const fraction = snap.fraction ?? (snap.progress ?? 0);
    
    if (!key || !status) return;
    
    const rowId = rowIdForKey(key);
    if (!rowId) return;
    
    if (status === "downloading" || status === "paused" || status === "error") {
      dlById = { ...dlById, [rowId]: { status: status as any, progress: fraction } };
      loadingId = rowId;
      progress = { ...progress, [rowId]: fraction };
    } else if (status === "done" || status === "ready" || status === "idle") {
      const { [rowId]: _dropped, ...rest } = dlById;
      dlById = rest;
      if (loadingId === rowId) {
        loadingId = null;
        const { [rowId]: _p, ...prest } = progress;
        progress = prest;
      }
      if (status === "done" || status === "ready") void refreshLlmCacheStatus();
    }
  }

  async function refreshManaged() {
    const all = await getManagedDownloads();
    for (const snap of Object.values(all)) applySnapshot(snap);
    const live = new Set(
      Object.values(all)
        .filter((s) => s.status === "downloading" || s.status === "paused" || s.status === "error")
        .map((s) => rowIdForKey(s.key))
        .filter((v): v is string => v !== null),
    );
    dlById = Object.fromEntries(Object.entries(dlById).filter(([id]) => live.has(id)));
    if (loadingId && !live.has(loadingId)) {
      loadingId = null;
      progress = {};
    }
  }

  $effect(() => {
    // When llmModel changes, refresh cache status for the current model
    // Use a timeout to debounce rapid changes
    const timer = setTimeout(() => {
      refreshLlmCacheStatus();
    }, 100);
    return () => clearTimeout(timer);
  });

  onMount(() => {
    refreshLlmCacheStatus();
    refreshManaged();
    unsubProgress = onManagedDownloadProgress(applySnapshot);
    // shader-f16 rows would fail inside WebLLM's reload() after the download,
    // so hide the claim up front when the adapter can answer definitively.
    void checkWebGPUFeature("shader-f16").then((ok) => {
      hasShaderF16 = ok;
    });
  });

  onDestroy(() => {
    unsubProgress?.();
  });

  async function testServer() {
    serverTesting = true;
    serverTestResult = null;
    try {
      serverTestResult = await browser.runtime.sendMessage({
        type: "TEST_BACKEND",
        data: {
          kind: "api",
          config: {
            serverHost,
            serverSchema,
            serverModel,
            serverNumCtx,
            serverDisableThinking,
            useServerApiKey,
            serverApiKey,
            temperature: llmTemperature,
          },
        },
      });
    } catch (err: any) {
      serverTestResult = { success: false, error: err?.message ?? "Failed" };
    } finally {
      serverTesting = false;
    }
  }

  /** Adopt the native schema in one click when the probe found Ollama. */
  function switchToNativeOllama() {
    serverSchema = "ollama";
    serverNumCtx = DefaultConfig.serverNumCtx;
    serverTestResult = null;
  }

  async function deleteLlmModel() {
    deletingLlm = true;
    deletingLlmError = null;
    try {
      const res = await browser.runtime.sendMessage({
        type: "DELETE_LLM_CACHE",
        data: { modelId: llmModel },
      });
      if (res?.error) throw new Error(res.error);
      await openSetupTab(llmModel, true);
      cachedLlms = cachedLlms.filter((m) => m !== llmModel);
    } catch (err: any) {
      deletingLlmError = err?.message ?? "Failed to delete model.";
    } finally {
      deletingLlm = false;
    }
  }
</script>

{#if currentMode === "webgpu"}
  <div class="space-y-3">
    <div class="space-y-1.5">
      <div class="min-w-0">
        <ModelSelect
          id="llm-model"
          label="Local LLM Model"
          bind:value={llmModel}
          options={visibleLlmModels()
            .filter(
              (m) =>
                // Keep the current pick visible so the dropdown never shows
                // "Select model" for a saved value the user cannot see.
                m.id === llmModel ||
                // Hide VLM rows the active engine cannot run. Local vision is
                // disabled, so no VLM row is offered.
                ((m.vision !== true || localVisionAvailable(m.id)) &&
                  !(hasShaderF16 === false && m.requiresFeature === "shader-f16")),
            )
            .map((m) => {
              const lacksF16 = hasShaderF16 === false && m.requiresFeature === "shader-f16";
              return {
                id: m.id,
                label: m.label,
                size: m.weightMb >= 1024 ? `~${(m.weightMb / 1024).toFixed(1)} GB` : `~${m.weightMb} MB`,
                desc: lacksF16
                  ? `${m.desc} — your GPU lacks the shader-f16 extension, pick another model`
                  : m.desc,
              };
            })}
          cached={Object.fromEntries(cachedLlms.map((id) => [id, true]))}
          {loadingId}
          {progress}
          downloadState={dlById}
          onDownload={(id) => openSetupTab(id)}
          onToggleDownload={(id) => {
            // Handle WebLLM download pause/resume if needed
            console.log("WebLLM download toggle for:", id);
            // Currently WebLLM downloads handled in setup wizard
            // Redirect to setup wizard for download management
            openSetupTab(id);
          }}
        />
      </div>

      {#if cachedLlms.includes(llmModel)}
        <div class="flex items-center gap-2 mt-1.5">
          {#if showDeleteConfirm}
            <span class="text-[10px] text-[var(--accent-rose)] font-medium whitespace-nowrap">
              Delete cached model?
            </span>
            <button
              onclick={() => {
                showDeleteConfirm = false;
                deleteLlmModel();
              }}
              disabled={deletingLlm}
              class="px-2 py-1 bg-[var(--accent-rose)] text-[#05040b] hover:opacity-90 disabled:opacity-50 rounded-lg text-[10px] font-bold cursor-pointer transition-colors"
            >
              {#if deletingLlm}
                <LoaderCircle size={11} class="animate-spin" />
              {:else}
                Delete
              {/if}
            </button>
            <button
              onclick={() => (showDeleteConfirm = false)}
              disabled={deletingLlm}
              class="px-2 py-1 bg-[var(--bg-void)] border border-[var(--border-faint)] hover:border-[var(--text-primary)] text-[var(--text-muted)] rounded-lg text-[10px] font-bold cursor-pointer transition-colors"
            >
              Cancel
            </button>
          {:else}
            <button
              onclick={() => (showDeleteConfirm = true)}
              class="w-full px-3 py-1.5 bg-[var(--bg-void)] border border-[var(--border-faint)] text-[var(--text-primary)] hover:border-[var(--accent-rose)]/50 hover:text-[var(--accent-rose)] rounded-lg transition-colors flex items-center justify-center cursor-pointer text-[10px] font-bold"
              title="Delete cached model to free space"
            >
              Delete Cached Model
            </button>
          {/if}
        </div>
      {/if}

      {#if deletingLlmError}
        <p class="text-[10px] text-rose-400 mt-1">{deletingLlmError}</p>
      {/if}

      {#if LOCAL_VISION_ENABLED && llmModelDef(llmModel).vision === true}
        <label
          class="flex items-start gap-3 p-2.5 rounded-lg border border-[var(--border-line)] bg-[var(--bg-void)] transition-colors {visionCapable
            ? 'cursor-pointer hover:border-[var(--border-line)]/80'
            : 'opacity-60 cursor-not-allowed'}"
        >
          <input
            type="checkbox"
            bind:checked={llmVision}
            disabled={!visionCapable}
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
              Reads bubble crops directly with the local VLM instead of OCR
              text. OCR and the language gate are skipped.
              {#if llmModelDef(llmModel).mmprojFile}
                Adds the model's vision projector
                (~{Math.round(((llmModelDef(llmModel).mmprojBytes ?? 0) / 1024 / 1024))} MB)
                on first use.
              {/if}
            </span>
          </span>
        </label>
      {/if}
    </div>

    <div class="pt-2.5 border-t border-[var(--border-faint)]">
      <div class="flex justify-between items-center mb-1.5">
        <label for="llm-temperature-wgpu" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Temperature
        </label>
        <span class="text-[10px] font-mono font-bold text-[var(--text-primary)]">
          {llmTemperature.toFixed(1)}
        </span>
      </div>
      <input
        id="llm-temperature-wgpu"
        type="range"
        min="0"
        max="1"
        step="0.1"
        bind:value={llmTemperature}
        class="slider-cyber"
      />
      <div class="flex justify-between text-[10px] text-[var(--text-dim)] font-mono mt-1">
        <span>Precise</span>
        <span>Creative</span>
      </div>
    </div>
  </div>

{:else if currentMode === "api"}
  <div class="space-y-3">
    <div class="space-y-1.5">
      <label for="server-host" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
        Server URL
      </label>
      <input
        id="server-host"
        type="text"
        bind:value={serverHost}
        placeholder="http://127.0.0.1:11434/v1"
        class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm focus:border-[var(--border-line)] outline-none transition-all font-mono text-[var(--text-primary)] placeholder:text-[var(--text-dim)]"
      />
    </div>

    <div class="grid grid-cols-2 gap-3">
      <div class="space-y-1.5">
        <label for="server-schema" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Schema
        </label>
        <select
          id="server-schema"
          bind:value={serverSchema}
          class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm outline-none cursor-pointer text-[var(--text-primary)]"
        >
          <option value="ollama">Ollama (native)</option>
          <option value="openai">OpenAI-compatible</option>
          <option value="lmstudio">LM Studio</option>
        </select>
      </div>
      <div class="space-y-1.5">
        <label for="server-model" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Model
        </label>
        <input
          id="server-model"
          type="text"
          bind:value={serverModel}
          placeholder="model name"
          class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm focus:border-[var(--border-line)] outline-none transition-all text-[var(--text-primary)] placeholder:text-[var(--text-dim)]"
        />
      </div>
    </div>

    <div class="space-y-1.5">
      <div class="flex justify-between items-center">
        <label for="server-num-ctx" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Context window
        </label>
        <span class="text-[10px] font-mono font-bold text-[var(--text-primary)]">
          {serverNumCtx.toLocaleString("en-US")} tok
        </span>
      </div>
      <input
        id="server-num-ctx"
        type="number"
        min="1024"
        max="32768"
        step="1024"
        bind:value={serverNumCtx}
        class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm focus:border-[var(--border-line)] outline-none transition-all font-mono text-[var(--text-primary)]"
      />
      <p class="text-[10px] text-[var(--text-dim)] leading-relaxed">
        {#if serverSchema === "ollama"}
          Page prompt + answer must fit here, or Ollama cuts the start of the
          prompt without an error. Grows automatically when a page needs more.
        {:else if serverSchema === "lmstudio"}
          LM Studio sets the window when it loads the model, and ignores this
          value. Press <span class="font-bold">Test Connection</span> to read
          the window it actually allocated — an over-long page fails loudly
          rather than being truncated.
        {:else}
          Only the native Ollama schema applies this. On OpenAI-compatible
          endpoints the server's own default window is used and an over-long
          prompt is silently truncated.
        {/if}
      </p>
    </div>

    <div class="flex items-center gap-3">
      <label class="switch-cyber shrink-0">
        <input type="checkbox" bind:checked={serverDisableThinking} />
        <span class="track"><span class="thumb"></span></span>
      </label>
      <div class="min-w-0">
        <span class="text-xs text-[var(--text-primary)] block">Disable thinking</span>
        <span class="text-[10px] text-[var(--text-dim)] block leading-snug">
          Reasoning tokens are billed to the answer budget.
          {#if serverSchema === "ollama"}
            Native schema.
          {:else}
            Sent as reasoning_effort: none.
          {/if}
        </span>
      </div>
    </div>

    <label class="flex items-start gap-2.5 cursor-pointer group select-none">
      <div class="relative flex items-center shrink-0 mt-0.5">
        <input
          type="checkbox"
          bind:checked={serverVision}
          class="peer sr-only"
        />
        <div
          class="h-4 w-4 rounded-[4px] border border-[var(--border-line)] bg-[var(--bg-void)] peer-checked:bg-[var(--accent-cyan)] peer-checked:border-[var(--accent-cyan)] transition-all flex items-center justify-center"
        >
          <Check
            size={11}
            class="text-[#05040b] scale-0 peer-checked:scale-100 transition-transform stroke-[3]"
          />
        </div>
      </div>
      <span
        class="text-xs font-medium text-[var(--text-primary)] group-hover:text-[var(--accent-cyan)] transition-colors"
      >
        Enable Vision Mode
        <span class="block text-[10px] text-[var(--text-dim)] font-normal leading-snug mt-0.5">
          Sends bubble crops to your server instead of OCR text. Only enable if the
          selected server model accepts image input. Vision requests always skip
          reasoning tokens so the batch budget goes to the answer.
        </span>
      </span>
    </label>

    <div class="flex items-center gap-3">
      <label class="switch-cyber shrink-0">
        <input type="checkbox" bind:checked={useServerApiKey} />
        <span class="track"><span class="thumb"></span></span>
      </label>
      {#if useServerApiKey}
        <input
          type={showServerKey ? "text" : "password"}
          bind:value={serverApiKey}
          placeholder="API key"
          class="flex-1 bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm focus:border-[var(--border-line)] outline-none transition-all text-[var(--text-primary)] placeholder:text-[var(--text-dim)]"
        />
        <button
          type="button"
          onclick={() => (showServerKey = !showServerKey)}
          class="text-[var(--text-dim)] hover:text-[var(--text-primary)] cursor-pointer shrink-0 transition-colors"
          aria-label={showServerKey ? "Hide key" : "Show key"}
        >
          {#if showServerKey}<EyeOff size={15} />{:else}<Eye size={15} />{/if}
        </button>
      {:else}
        <span class="text-xs text-[var(--text-dim)] font-mono">No auth header</span>
      {/if}
    </div>

    <button
      onclick={testServer}
      disabled={serverTesting}
      class="cursor-pointer w-full flex items-center justify-center gap-2 py-2 bg-[var(--bg-void)] border border-[var(--border-line)] text-[var(--text-primary)] hover:border-[var(--accent-cyan)] hover:text-[var(--accent-cyan)] rounded-lg text-xs font-semibold tracking-wide transition-colors disabled:opacity-50"
    >
      {#if serverTesting}
        <LoaderCircle size={13} class="animate-spin text-[var(--accent-cyan)]" />
        Testing…
      {:else}
        <Play size={13} />
        Test Connection
      {/if}
    </button>

    {#if serverTestResult}
      <div
        class="text-xs p-2 rounded-lg border font-mono
        {serverTestResult.success
          ? 'bg-[var(--accent-emerald-soft)] border-[var(--accent-emerald)]/30 text-[var(--accent-emerald)]'
          : 'bg-[var(--accent-rose-soft)] border-[var(--accent-rose)]/30 text-[var(--accent-rose)]'}"
      >
        {#if serverTestResult.success}
          Connected — {serverTestResult.models?.length ?? 0} model(s) found.
        {:else}
          {serverTestResult.error}
        {/if}
      </div>
      {#if serverTestResult.success && serverTestResult.suggestNativeOllama}
        <div
          class="text-[10px] p-2 rounded-lg border bg-[var(--accent-amber-soft)] border-[var(--accent-amber)]/30 text-[var(--accent-amber)] leading-relaxed"
        >
          This is an Ollama server on the OpenAI-compatible path, which cannot
          set the context window — long pages get their prompt cut silently.
          <button
            type="button"
            onclick={switchToNativeOllama}
            class="mt-1.5 block w-full py-1.5 rounded bg-[var(--accent-amber)] text-[#05040b] font-bold cursor-pointer transition-opacity hover:opacity-90"
          >
            Switch to Ollama (native)
          </button>
        </div>
      {/if}
      {#if serverTestResult.success && serverTestResult.loadedContextLength}
        <div
          class="text-[10px] p-2 rounded-lg border bg-[var(--accent-emerald-soft)] border-[var(--accent-emerald)]/30 text-[var(--accent-emerald)] font-mono leading-relaxed"
        >
          Loaded context window: {serverTestResult.loadedContextLength.toLocaleString("en-US")} tok.
          LM Studio owns this value — raise it in the app if a page does not fit.
        </div>
      {/if}
      {#if serverTestResult.success && serverTestResult.error}
        <p class="text-[10px] text-[var(--accent-amber)] font-mono leading-relaxed">
          {serverTestResult.error}
        </p>
      {/if}
    {/if}

    <div class="pt-2.5 border-t border-[var(--border-faint)]">
      <div class="flex justify-between items-center mb-1.5">
        <label for="llm-temperature-api" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Temperature
        </label>
        <span class="text-[10px] font-mono font-bold text-[var(--text-primary)]">
          {llmTemperature.toFixed(1)}
        </span>
      </div>
      <input
        id="llm-temperature-api"
        type="range"
        min="0"
        max="1"
        step="0.1"
        bind:value={llmTemperature}
        class="slider-cyber"
      />
      <div class="flex justify-between text-[10px] text-[var(--text-dim)] font-mono mt-1">
        <span>Precise</span>
        <span>Creative</span>
      </div>
    </div>
  </div>

{:else if currentMode === "gemini"}
  <div class="space-y-3">
    <div class="space-y-1.5">
      <label for="gemini-key" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
        Gemini API Key
      </label>
      <div class="relative">
        <input
          id="gemini-key"
          type={showKey ? "text" : "password"}
          bind:value={geminiKey}
          placeholder="AIzaSy..."
          class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 pr-10 text-sm focus:border-[var(--border-line)] outline-none transition-all text-[var(--text-primary)] placeholder:text-[var(--text-dim)]"
        />
        <button
          type="button"
          onclick={() => (showKey = !showKey)}
          class="absolute inset-y-0 right-0 flex items-center pr-3 text-[var(--text-dim)] hover:text-[var(--text-primary)] transition-colors focus:outline-none cursor-pointer"
        >
          {#if showKey}<EyeOff size={15} />{:else}<Eye size={15} />{/if}
        </button>
      </div>
    </div>

    <div class="space-y-1.5">
      <label for="gemini-model" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
        Gemini Model
      </label>
      <select
        id="gemini-model"
        bind:value={geminiModel}
        class="w-full bg-[var(--bg-void)] border border-[var(--border-faint)] rounded-lg p-2.5 text-sm outline-none cursor-pointer text-[var(--text-primary)]"
      >
        {#each DefaultConfig.geminiModels as model}
          <option value={model.id}>{model.label}</option>
        {/each}
      </select>
      <p class="text-[10px] text-[var(--text-dim)] leading-relaxed">
        Gemini always reads the page image; there is no text-only path.
      </p>
    </div>

    <div class="pt-2.5 border-t border-[var(--border-faint)]">
      <div class="flex justify-between items-center mb-1.5">
        <label for="llm-temperature-gemini" class="text-[10px] font-bold uppercase tracking-widest text-[var(--text-dim)]">
          Temperature
        </label>
        <span class="text-[10px] font-mono font-bold text-[var(--text-primary)]">
          {llmTemperature.toFixed(1)}
        </span>
      </div>
      <input
        id="llm-temperature-gemini"
        type="range"
        min="0"
        max="1"
        step="0.1"
        bind:value={llmTemperature}
        class="slider-cyber"
      />
      <div class="flex justify-between text-[10px] text-[var(--text-dim)] font-mono mt-1">
        <span>Precise</span>
        <span>Creative</span>
      </div>
    </div>
  </div>
{/if}
