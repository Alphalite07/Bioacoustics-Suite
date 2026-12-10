import React, { useEffect, useState } from 'react'
import { Activity, ArrowRight, Database, FileAudio, GitBranch, Loader2, Play, Radio, ShieldCheck, Sparkles, Tag, Video, Waves } from 'lucide-react'

export default function OverviewTab({
  status,
  mlStatus,
  activeFile,
  pipelineRunning = false,
  onRunPipeline = null,
  onLoadDemo,
  onNavigate,
  onUploadGlobal,
}) {
  const [loadingDemo, setLoadingDemo] = useState('')
  const [historyList, setHistoryList] = useState([])

  useEffect(() => {
    fetch('/api/history?limit=8')
      .then((r) => r.json())
      .then((d) => setHistoryList(d.history || []))
      .catch(() => {})
  }, [])

  const triggerDemo = async (preset) => {
    setLoadingDemo(preset)
    try {
      await onLoadDemo(preset)
    } finally {
      setLoadingDemo('')
    }
  }

  const cards = [
    {
      id: 'pipeline',
      title: 'Data Model & Pipeline',
      desc: 'PAMGuard-style 5-stage visual wiring (Acquisition → Conditioning → Detectors & Click Rules → Backbones → APLOSE).',
      icon: GitBranch,
    },
    {
      id: 'ltsa',
      title: 'Triton LTSA & Logger',
      desc: 'Stream long hydrophone deployments, view 5th–95th percentiles, 1/3-octave SPL, diel actograms, log encounters, and Zoom-to-Raw.',
      icon: Waves,
    },
    {
      id: 'dolphin',
      title: 'PAMGuard Workbench',
      desc: 'TKEO echolocation clicks, terminal buzzes, Bearing-Time Display (BTD), GPL baleen detector, and DTW signature whistle clustering.',
      icon: Activity,
    },
    {
      id: 'aplose',
      title: 'APLOSE Studio',
      desc: 'Draw & verify time-frequency boxes with quick-label tags, keyboard shortcuts, Raven/Praat TextGrid import-export, and active learning.',
      icon: Tag,
    },
    {
      id: 'forensics',
      title: 'Praat & Signal Forensics',
      desc: 'Pitch F0, Jitter, Shimmer, HNR, Burg Formants (F1–F3), LTAS slope, calibrated SPL, and *_omni.npz archives.',
      icon: FileAudio,
    },
    {
      id: 'lab',
      title: 'AI Studio & Data',
      desc: 'Train on acoustic signals, dolphin dorsal fin / wildlife photos, HuggingFace datasets, ZIP archives, and CSV behavior tables.',
      icon: Database,
    },
    {
      id: 'sentinel',
      title: 'Kinematic Sentinel & Radar',
      desc: 'Live WebSocket waterfall radar + YOLO/ByteTrack video tracking with synchronized audio-visual velocity fusion.',
      icon: Video,
    },
  ]

  return (
    <div className="space-y-5">
      {/* Hero Onboarding & Instant Demo */}
      <div className="panel p-6 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-2xl space-y-1.5">
            <div className="inline-flex items-center gap-1.5 rounded-full border border-zinc-200 bg-zinc-50 px-2.5 py-0.5 text-[11px] font-medium text-zinc-700">
              <Sparkles className="h-3 w-3" /> Unified PAM · Bioacoustics · AI Workbench
            </div>
            <h2 className="text-base font-semibold tracking-tight text-zinc-900">
              Start Analyzing in Seconds — No Coding or MATLAB Required
            </h2>
            <p className="text-xs leading-relaxed text-zinc-600">
              Upload any recording once and explore it seamlessly across <strong>Triton LTSA</strong>, <strong>PAMGuard Workbench</strong>, <strong>APLOSE Studio</strong>, and <strong>Praat Forensics</strong> — or load a built-in synthetic encounter below to test every tool immediately.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="btn-secondary">
              <FileAudio className="h-3.5 w-3.5" />
              <span>{activeFile ? `Active: ${activeFile.name}` : 'Load Audio Into Workspace'}</span>
              <input
                type="file"
                accept=".wav,.flac,.ogg,.mp3,.mp4"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) onUploadGlobal(f)
                }}
              />
            </label>
            {activeFile && onRunPipeline && (
              <button
                type="button"
                onClick={() => onRunPipeline()}
                disabled={pipelineRunning}
                className="btn-secondary"
              >
                {pipelineRunning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                {pipelineRunning ? 'Analyzing...' : 'Run Full Suite'}
              </button>
            )}
            <button
              type="button"
              onClick={() => triggerDemo('hydrophone')}
              disabled={Boolean(loadingDemo)}
              className="btn-primary"
            >
              {loadingDemo === 'hydrophone' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Demo Dolphin Encounter (96 kHz)
            </button>
            <button
              type="button"
              onClick={() => onNavigate('tutorial')}
              className="btn-secondary"
            >
              Full Tutorial &amp; Docs
            </button>
            <button
              type="button"
              onClick={() => triggerDemo('avian')}
              disabled={Boolean(loadingDemo)}
              className="btn-secondary"
            >
              {loadingDemo === 'avian' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
              Demo Avian Song
            </button>
          </div>
        </div>

        {/* Live System Readiness */}
        <div className="grid gap-3 pt-2 sm:grid-cols-4">
          <div className="panel-muted p-3">
            <div className="label-caps">Compute Hardware</div>
            <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
              {status ? `${status.device.toUpperCase()} (${status.cuda_available ? 'CUDA Accelerated' : 'CPU'})` : 'Connecting...'}
            </div>
          </div>
          <div className="panel-muted p-3">
            <div className="label-caps">Acoustic Classifier</div>
            <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
              {status?.models?.acoustic_resnet?.ready
                ? `TRAINED (${status.classes.length} classes)`
                : `${status?.baseline_pool?.total || 0} ref samples`}
            </div>
          </div>
          <div className="panel-muted p-3">
            <div className="label-caps">Photo ID &amp; Tabular ML</div>
            <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
              {mlStatus?.visual?.ready ? 'Photo ID Trained' : `${mlStatus?.visual?.pool_total || 0} photos`} ·{' '}
              {mlStatus?.tabular?.ready ? 'CSV ML Ready' : 'CSV Ready'}
            </div>
          </div>
          <div className="panel-muted p-3">
            <div className="label-caps">Active Recording</div>
            <div className="mt-1 truncate font-mono text-xs font-semibold text-zinc-900">
              {activeFile ? activeFile.name : 'None loaded'}
            </div>
          </div>
        </div>
      </div>

      {/* Workspace Quick-Launch Grid */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {cards.map((c) => {
          const Icon = c.icon
          return (
            <button
              key={c.id}
              type="button"
              onClick={() => onNavigate(c.id)}
              className="panel group flex flex-col justify-between p-4 text-left transition-colors hover:border-zinc-400 cursor-pointer"
            >
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <div className="flex h-8 w-8 items-center justify-center rounded-md border border-zinc-200 bg-zinc-50 text-zinc-800 group-hover:bg-zinc-900 group-hover:text-white transition-colors">
                    <Icon className="h-4 w-4" />
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-zinc-400 group-hover:text-zinc-900 transition-colors" />
                </div>
                <div className="text-xs font-semibold text-zinc-900">{c.title}</div>
                <p className="text-[11px] leading-relaxed text-zinc-500">{c.desc}</p>
              </div>
            </button>
          )
        })}
      </div>

      {/* Recent Runs */}
      <div className="panel p-4 space-y-3">
        <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900">
            <ShieldCheck className="h-3.5 w-3.5 text-zinc-500" />
            Recent Persisted Runs
          </div>
          <button type="button" onClick={() => onNavigate('radar')} className="inline-flex items-center gap-1 text-[11px] font-medium text-zinc-600 hover:text-zinc-900 cursor-pointer">
            <Radio className="h-3 w-3" /> Open Live Radar
          </button>
        </div>
        {historyList.length === 0 ? (
          <p className="text-xs text-zinc-500">
            No runs saved yet. Click <strong>Demo Dolphin Encounter (96 kHz)</strong> above to see the full suite in action.
          </p>
        ) : (
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            {historyList.map((item) => (
              <div key={item.id} className="panel-muted p-2.5">
                <div className="flex items-center justify-between">
                  <span className="rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-800">
                    {item.kind}
                  </span>
                  <span className="font-mono text-[10px] text-zinc-400">
                    {new Date(item.created_at).toLocaleTimeString()}
                  </span>
                </div>
                <div className="mt-1 truncate font-medium text-zinc-900">{item.title}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
