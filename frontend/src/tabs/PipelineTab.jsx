import React from 'react'
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Database,
  FileAudio,
  GitBranch,
  Layers,
  Loader2,
  Play,
  Scissors,
  SlidersHorizontal,
  Tag,
  Upload,
  Waves,
} from 'lucide-react'

const CLICK_RULES = [
  { id: 'all', label: 'All Echolocation Clicks (Broadband)' },
  { id: 'delphinid_20_80khz', label: 'Delphinid Rule (20–80 kHz Peak)' },
  { id: 'porpoise_gt100khz', label: 'NBHF Porpoise Rule (>100 kHz)' },
  { id: 'sperm_whale_lt15khz', label: 'Sperm Whale Rule (<15 kHz)' },
]

const PIPELINE_PRESETS = [
  {
    id: 'full_dolphin',
    label: 'Full Cetacean Survey',
    desc: 'LTSA + Clicks + Whistles + GPL + Praat + Slicer + APLOSE',
    patch: {
      channel_mode: 'stereo_array',
      click_rule: 'all',
      enable_clicks: true,
      enable_whistles: true,
      enable_gpl: true,
      enable_baleen: false,
      enable_ltsa: true,
      enable_praat: true,
      enable_slicer: true,
      enable_aplose: true,
    },
  },
  {
    id: 'porpoise',
    label: 'Porpoise NBHF (>100 kHz)',
    desc: 'Filters click classifier strictly to narrowband high-freq clicks',
    patch: {
      click_rule: 'porpoise_gt100khz',
      click_highpass_hz: 60000,
      enable_clicks: true,
      enable_whistles: false,
      enable_gpl: false,
      enable_baleen: false,
      enable_ltsa: true,
      enable_praat: true,
      enable_slicer: false,
      enable_aplose: true,
    },
  },
  {
    id: 'baleen',
    label: 'Baleen & Ship Noise',
    desc: 'Low-freq moans + GPL energy detector + LTSA soundscape',
    patch: {
      click_rule: 'all',
      enable_clicks: false,
      enable_whistles: true,
      whistle_fmin_hz: 120,
      whistle_fmax_hz: 3000,
      enable_gpl: true,
      enable_baleen: true,
      enable_ltsa: true,
      enable_praat: true,
      enable_slicer: true,
      enable_aplose: true,
    },
  },
  {
    id: 'avian',
    label: 'Avian & Bio-Forensics',
    desc: 'Praat F0/Formants + Slicer + APLOSE annotation boxes',
    patch: {
      click_rule: 'all',
      enable_clicks: false,
      enable_whistles: true,
      whistle_fmin_hz: 500,
      whistle_fmax_hz: 12000,
      enable_gpl: false,
      enable_baleen: false,
      enable_ltsa: true,
      enable_praat: true,
      enable_slicer: true,
      enable_aplose: true,
    },
  },
]

export default function PipelineTab({
  sharedFile,
  onUploadGlobal,
  config,
  onChangeConfig,
  onRunPipeline,
  running,
  sessionCache,
  status,
  taxonId,
  onNavigate,
}) {
  const update = (key, value) => onChangeConfig((prev) => ({ ...prev, [key]: value }))

  const activeAcousticModel = status?.models?.acoustic_resnet
  const visionModels = status?.models?.vision_models || []
  const clickSummary = sessionCache?.pipelineSummary?.click_classifier

  const stageDone = {
    ltsa: Boolean(sessionCache?.ltsa),
    dolphin: Boolean(sessionCache?.dolphin),
    aplose: Boolean(sessionCache?.aplose),
    forensics: Boolean(sessionCache?.forensics),
    media: Boolean(sessionCache?.media),
  }

  return (
    <div className="space-y-5">
      {/* Header & Execution Bar */}
      <div className="panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="max-w-2xl">
          <div className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
            <GitBranch className="h-3.5 w-3.5" /> PAMGuard-Style Data Model &amp; Unified Pipeline
          </div>
          <h2 className="mt-1 text-sm font-semibold text-zinc-900">
            Upload Audio Once → Route Across Every Module Automatically
          </h2>
          <p className="mt-0.5 text-xs text-zinc-500">
            Wire your signal flow below (Acquisition → Conditioning → Detectors &amp; Click Classifier → Neural Model Mapping → APLOSE/Storage). Running this pipeline populates all tabs at once so you never need to re-upload files across tabs.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="btn-secondary">
            <Upload className="h-3.5 w-3.5" />
            <span>{sharedFile ? sharedFile.name : 'Select Audio File'}</span>
            <input
              type="file"
              accept=".wav,.flac,.ogg,.mp3,.mp4"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) onUploadGlobal(f, true)
              }}
            />
          </label>
          <button
            type="button"
            onClick={() => onRunPipeline()}
            disabled={!sharedFile || running}
            className="btn-primary"
          >
            {running ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {running ? 'Running Wired Modules...' : 'Run Wired Pipeline'}
          </button>
        </div>
      </div>

      {/* Presets Row */}
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {PIPELINE_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => onChangeConfig((prev) => ({ ...prev, ...p.patch }))}
            className="panel p-3.5 text-left hover:border-zinc-400 transition-colors cursor-pointer"
          >
            <div className="text-xs font-semibold text-zinc-900">{p.label}</div>
            <div className="mt-0.5 text-[11px] text-zinc-500">{p.desc}</div>
          </button>
        ))}
      </div>

      {/* 5-Stage Visual PAMGuard Data Model Architecture */}
      <div className="grid gap-4 lg:grid-cols-5">
        {/* Stage 1: Sound Acquisition */}
        <div className="panel p-4 space-y-3">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
            <span className="label-caps">1. Sound Acquisition</span>
            <Layers className="h-3.5 w-3.5 text-zinc-400" />
          </div>
          <label className="block text-xs">
            <span className="mb-1 block text-zinc-500">Array Geometry</span>
            <select
              value={config.channel_mode}
              onChange={(e) => update('channel_mode', e.target.value)}
              className="input-field w-full"
            >
              <option value="stereo_array">Stereo Array (TDOA)</option>
              <option value="mono_mix">Mono Mixdown</option>
            </select>
          </label>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.calibrate_spl)}
              onChange={(e) => update('calibrate_spl', e.target.checked)}
              className="rounded border-zinc-300"
            />
            Calibrate SPL (dB re 1µPa)
          </label>
          {config.calibrate_spl && (
            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <label>
                <span className="text-zinc-500">Sens dBV</span>
                <input
                  type="number"
                  value={config.sensitivity_dbv}
                  onChange={(e) => update('sensitivity_dbv', Number(e.target.value))}
                  className="input-field mt-0.5 w-full font-mono"
                />
              </label>
              <label>
                <span className="text-zinc-500">Preamp dB</span>
                <input
                  type="number"
                  value={config.preamp_gain_db}
                  onChange={(e) => update('preamp_gain_db', Number(e.target.value))}
                  className="input-field mt-0.5 w-full font-mono"
                />
              </label>
            </div>
          )}
        </div>

        {/* Stage 2: Conditioning & LTSA */}
        <div className="panel p-4 space-y-3">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
            <span className="label-caps">2. Conditioning &amp; LTSA</span>
            <Waves className="h-3.5 w-3.5 text-zinc-400" />
          </div>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.enable_ltsa)}
              onChange={(e) => update('enable_ltsa', e.target.checked)}
            />
            Triton LTSA &amp; Percentiles
          </label>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.reduce_noise)}
              onChange={(e) => update('reduce_noise', e.target.checked)}
            />
            Spectral Noise Subtraction
          </label>
          <label className="block text-xs">
            <span className="mb-1 block text-zinc-500">Click High-Pass (Hz)</span>
            <input
              type="number"
              value={config.click_highpass_hz}
              onChange={(e) => update('click_highpass_hz', Number(e.target.value))}
              className="input-field w-full font-mono"
            />
          </label>
        </div>

        {/* Stage 3: Detectors & Click Rules */}
        <div className="panel p-4 space-y-2.5">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
            <span className="label-caps">3. Detectors &amp; Rules</span>
            <Activity className="h-3.5 w-3.5 text-zinc-400" />
          </div>
          {[
            ['enable_clicks', 'TKEO Click & Buzz Detector'],
            ['enable_whistles', 'Whistle Contour & DTW'],
            ['enable_gpl', 'GPL Energy Detector'],
            ['enable_baleen', 'Baleen Low-Freq Moans'],
          ].map(([k, lbl]) => (
            <label key={k} className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(config[k])}
                onChange={(e) => update(k, e.target.checked)}
              />
              {lbl}
            </label>
          ))}
          <label className="block pt-1 text-xs">
            <span className="mb-1 block text-zinc-500">Click Classifier Band Rule</span>
            <select
              value={config.click_rule}
              onChange={(e) => update('click_rule', e.target.value)}
              className="input-field w-full"
            >
              {CLICK_RULES.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        {/* Stage 4: Model & Taxon Mapping */}
        <div className="panel p-4 space-y-2.5">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
            <span className="label-caps">4. Model Mapping</span>
            <Cpu className="h-3.5 w-3.5 text-zinc-400" />
          </div>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.enable_praat)}
              onChange={(e) => update('enable_praat', e.target.checked)}
            />
            Praat &amp; Librosa Forensics
          </label>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.enable_slicer)}
              onChange={(e) => update('enable_slicer', e.target.checked)}
            />
            Audio Slicer &amp; CNN Match
          </label>
          <div className="panel-muted p-2.5 space-y-1 text-[11px]">
            <div className="text-zinc-500">
              Taxon Profile: <strong className="font-mono text-zinc-900">{taxonId}</strong>
            </div>
            <div className="text-zinc-500">
              Acoustic Model:{' '}
              <strong className="font-mono text-zinc-900">
                {activeAcousticModel?.inference_mode || 'resnet18'}
              </strong>
            </div>
            <div className="text-zinc-500">
              Vision Model:{' '}
              <strong className="font-mono text-zinc-900">
                {visionModels[0]?.id || 'yolo26n.pt'}
              </strong>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('lab')}
              className="mt-1 inline-flex items-center gap-1 text-[11px] font-medium text-zinc-700 hover:text-zinc-900 cursor-pointer"
            >
              Configure Backbones <ArrowRight className="h-3 w-3" />
            </button>
          </div>
        </div>

        {/* Stage 5: Storage & APLOSE Sync */}
        <div className="panel p-4 space-y-2.5">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
            <span className="label-caps">5. Storage &amp; Display</span>
            <Database className="h-3.5 w-3.5 text-zinc-400" />
          </div>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.enable_aplose)}
              onChange={(e) => update('enable_aplose', e.target.checked)}
            />
            Build APLOSE Spectrogram
          </label>
          <label className="flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(config.auto_send_to_aplose)}
              onChange={(e) => update('auto_send_to_aplose', e.target.checked)}
            />
            Auto-Import Detections → APLOSE
          </label>
          <label className="block text-xs">
            <span className="mb-1 block text-zinc-500">Target Campaign</span>
            <input
              type="text"
              value={config.aplose_campaign}
              onChange={(e) => update('aplose_campaign', e.target.value)}
              className="input-field w-full font-mono"
            />
          </label>
          <div className="pt-1 text-[11px] text-zinc-500">
            SQLite history + Raven TSV + Praat TextGrid ready on run.
          </div>
        </div>
      </div>

      {/* Live Output Matrix & 1-Click Jump Across Populated Tabs */}
      <div className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900">
            <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-500" />
            Active Single-File Session Cache
          </div>
          {sessionCache?.pipelineSummary && (
            <span className="font-mono text-[11px] text-zinc-500">
              {sessionCache.pipelineSummary.filename} · {sessionCache.pipelineSummary.duration_sec}s @{' '}
              {sessionCache.pipelineSummary.sample_rate} Hz ({sessionCache.pipelineSummary.channels} ch)
            </span>
          )}
        </div>

        {sessionCache?.pipelineSummary?.analysis_scope?.mode === 'peak_window' && (
          <div className="rounded-md border border-zinc-300 bg-zinc-50 px-3.5 py-2 text-xs text-zinc-700">
            <strong>Large-File Fast Mode:</strong> Triton LTSA streamed across the full{' '}
            <span className="font-mono">{sessionCache.pipelineSummary.analysis_scope.full_duration_sec}s</span>{' '}
            recording. Dolphin, Praat, Slicer &amp; APLOSE focused on peak-activity window{' '}
            <span className="font-mono">
              [{sessionCache.pipelineSummary.analysis_scope.window_start_sec}s –{' '}
              {sessionCache.pipelineSummary.analysis_scope.window_end_sec}s]
            </span>{' '}
            (use <strong>Triton LTSA → Zoom-to-Raw</strong> to inspect any other timestamp).
          </div>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          {[
            {
              tab: 'ltsa',
              title: 'Triton LTSA',
              icon: Waves,
              ready: stageDone.ltsa,
              metric: sessionCache?.ltsa
                ? `${sessionCache.ltsa.num_time_bins} bins · max ${sessionCache.ltsa.nyquist_hz} Hz`
                : 'Not run yet',
            },
            {
              tab: 'dolphin',
              title: 'PAMGuard Workbench',
              icon: Activity,
              ready: stageDone.dolphin,
              metric: sessionCache?.dolphin
                ? `${sessionCache.dolphin.clicks_analysis.click_count} clicks · ${sessionCache.dolphin.whistles_analysis.whistle_count} whistles`
                : 'Not run yet',
            },
            {
              tab: 'aplose',
              title: 'APLOSE Studio',
              icon: Tag,
              ready: stageDone.aplose,
              metric: sessionCache?.aplose
                ? `${sessionCache.aplose.duration_sec}s spec (${sessionCache.pipelineSummary?.imported_aplose || 0} auto-tags)`
                : 'Not run yet',
            },
            {
              tab: 'forensics',
              title: 'Praat Forensics',
              icon: FileAudio,
              ready: stageDone.forensics,
              metric: sessionCache?.forensics
                ? `F0 ${sessionCache.forensics.praat?.summary?.avg_pitch_hz ?? 0} Hz · ${sessionCache.forensics.praat?.summary?.hnr_classification}`
                : 'Not run yet',
            },
            {
              tab: 'analyzer',
              title: 'Slicer & Classifier',
              icon: Scissors,
              ready: stageDone.media,
              metric: sessionCache?.media
                ? `${sessionCache.media.segment_count ?? sessionCache.media.segments?.length ?? 0} segments sliced`
                : 'Not run yet',
            },
          ].map((card) => {
            const Icon = card.icon
            return (
              <button
                key={card.tab}
                type="button"
                onClick={() => onNavigate(card.tab)}
                className="panel-muted p-3.5 text-left hover:border-zinc-400 transition-colors cursor-pointer"
              >
                <div className="flex items-center justify-between">
                  <Icon className="h-4 w-4 text-zinc-600" />
                  {card.ready ? (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] text-emerald-800">
                      <CheckCircle2 className="h-2.5 w-2.5" /> Cached
                    </span>
                  ) : (
                    <span className="font-mono text-[10px] text-zinc-400">Idle</span>
                  )}
                </div>
                <div className="mt-2 text-xs font-semibold text-zinc-900">{card.title}</div>
                <div className="mt-0.5 truncate font-mono text-[11px] text-zinc-500">{card.metric}</div>
              </button>
            )
          })}
        </div>

        {clickSummary && clickSummary.total_raw_clicks > 0 && (
          <div className="panel-muted p-3 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-zinc-900">
                Click Classifier Spectral Rule Breakdown ({clickSummary.matched_clicks}/{clickSummary.total_raw_clicks} clicks matched rule <code className="font-mono">{clickSummary.rule}</code>)
              </span>
            </div>
            <div className="grid gap-2 sm:grid-cols-4">
              {Object.entries(clickSummary.band_counts || {}).map(([clsName, count]) => (
                <div key={clsName} className="rounded border border-zinc-200 bg-white px-2.5 py-1.5">
                  <div className="text-[10px] text-zinc-500">{clsName}</div>
                  <div className="font-mono text-xs font-semibold text-zinc-900">{count} clicks</div>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
