import React, { useCallback, useEffect, useState } from 'react'
import { HelpCircle, History, X } from 'lucide-react'
import AnalyzerTab from './tabs/AnalyzerTab'
import AploseTab from './tabs/AploseTab'
import DolphinTab from './tabs/DolphinTab'
import ForensicsTab from './tabs/ForensicsTab'
import BatchTab from './tabs/BatchTab'
import LtsaTab from './tabs/LtsaTab'
import RadarTab from './tabs/RadarTab'
import SentinelTab from './tabs/SentinelTab'
import LabTab from './tabs/LabTab'

const TABS = [
  { id: 'analyzer', label: 'Slicer & Classifier' },
  { id: 'dolphin', label: 'Dolphin Lab' },
  { id: 'ltsa', label: 'Triton LTSA' },
  { id: 'aplose', label: 'APLOSE Annotator' },
  { id: 'forensics', label: 'Forensics' },
  { id: 'batch', label: 'Batch' },
  { id: 'radar', label: 'Live Radar' },
  { id: 'sentinel', label: 'Kinematic Sentinel' },
  { id: 'lab', label: 'Models & Data' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('analyzer')
  const [taxonId, setTaxonId] = useState('universal')
  const [taxaList, setTaxaList] = useState([])
  const [cmap, setCmap] = useState('gray')
  const [status, setStatus] = useState(null)

  const [showGuide, setShowGuide] = useState(false)
  const [showHistory, setShowHistory] = useState(false)
  const [historyList, setHistoryList] = useState([])

  // Cross-tab handoffs (LTSA -> Dolphin/APLOSE, Dolphin/Slicer -> APLOSE)
  const [dolphinHandoffFile, setDolphinHandoffFile] = useState(null)
  const [aploseHandoff, setAploseHandoff] = useState(null)

  const refreshTaxa = useCallback(() => {
    fetch('/api/taxa')
      .then((r) => r.json())
      .then((d) => setTaxaList(d.taxa || []))
      .catch(() => {})
  }, [])

  const refreshStatus = useCallback(() => {
    fetch(`/api/status?taxon_id=${encodeURIComponent(taxonId)}`)
      .then((r) => r.json())
      .then((d) => setStatus(d))
      .catch(() => {})
  }, [taxonId])

  const loadHistory = useCallback(() => {
    fetch('/api/history?limit=15')
      .then((r) => r.json())
      .then((d) => setHistoryList(d.history || []))
      .catch(() => {})
  }, [])

  useEffect(() => {
    refreshTaxa()
  }, [refreshTaxa])

  useEffect(() => {
    refreshStatus()
  }, [refreshStatus])

  const activeTaxon = status?.taxon || taxaList.find((t) => t.id === taxonId)

  const sendSliceToDolphin = useCallback((wavFile) => {
    setDolphinHandoffFile(wavFile)
    setActiveTab('dolphin')
  }, [])

  const sendToAplose = useCallback((payload) => {
    setAploseHandoff({ ...payload, nonce: Date.now() })
    setActiveTab('aplose')
  }, [])

  return (
    <div className="min-h-screen bg-[#F6F6F4] text-zinc-900">
      <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-baseline gap-3">
            <h1 className="text-sm font-semibold tracking-tight text-zinc-900">
              Bioacoustics Suite
            </h1>
            <span className="hidden text-xs text-zinc-400 md:inline">
              Avian · Marine Mammals · Wildlife
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <label className="flex items-center gap-1.5 text-zinc-500">
              <span>Taxon</span>
              <select
                value={taxonId}
                onChange={(e) => setTaxonId(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-900 focus:border-zinc-900 focus:outline-none"
              >
                {(taxaList.length ? taxaList : [{ id: 'universal', name: 'Universal Multi-Taxa' }]).map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5 text-zinc-500">
              <span>Colormap</span>
              <select
                value={cmap}
                onChange={(e) => setCmap(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-1 font-mono text-[11px] text-zinc-800 focus:border-zinc-900 focus:outline-none"
              >
                {['gray', 'magma', 'viridis', 'inferno', 'plasma', 'coolwarm'].map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              onClick={() => {
                setShowGuide((v) => !v)
                setShowHistory(false)
              }}
              className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium cursor-pointer ${
                showGuide
                  ? 'border-zinc-900 bg-zinc-900 text-white'
                  : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-50'
              }`}
            >
              <HelpCircle className="h-3 w-3" /> Quick Guide
            </button>

            <button
              type="button"
              onClick={() => {
                if (!showHistory) loadHistory()
                setShowHistory((v) => !v)
                setShowGuide(false)
              }}
              className={`inline-flex items-center gap-1 rounded border px-2 py-1 text-[11px] font-medium cursor-pointer ${
                showHistory
                  ? 'border-zinc-900 bg-zinc-900 text-white'
                  : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-50'
              }`}
            >
              <History className="h-3 w-3" /> History
            </button>

            <div className="flex items-center gap-1.5 border-l border-zinc-200 pl-3 font-mono text-[11px] tabular-nums text-zinc-600">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  status ? (status.cuda_available ? 'bg-emerald-600' : 'bg-zinc-900') : 'bg-zinc-300'
                }`}
              />
              {status
                ? `${status.device.toUpperCase()} · ${status.baseline_pool.total} refs · ${activeTaxon?.fmin ?? 20}–${activeTaxon?.fmax ?? 16000} Hz`
                : 'offline'}
            </div>
          </div>
        </div>

        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <nav className="-mb-px flex gap-6 overflow-x-auto">
            {TABS.map((t) => {
              const active = activeTab === t.id
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`shrink-0 border-b-2 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    active
                      ? 'border-zinc-900 text-zinc-900'
                      : 'border-transparent text-zinc-500 hover:border-zinc-300 hover:text-zinc-800'
                  }`}
                >
                  {t.label}
                </button>
              )
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6 space-y-5">
        {showGuide && (
          <div className="panel p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
              <span className="text-xs font-semibold text-zinc-900">
                Beginner Quick-Start Workflow (No Coding Required)
              </span>
              <button type="button" onClick={() => setShowGuide(false)} className="text-zinc-400 hover:text-zinc-700 cursor-pointer">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="grid gap-3 sm:grid-cols-4 text-xs text-zinc-600">
              <div className="panel-muted p-3">
                <div className="font-semibold text-zinc-900">1. Pick Your Species Taxon</div>
                <p className="mt-1">Use the top <strong>Taxon</strong> selector (Dolphins, Baleen Whales, Birds, Seals) to calibrate frequency bands and pitch limits automatically.</p>
              </div>
              <div className="panel-muted p-3">
                <div className="font-semibold text-zinc-900">2. Explore Long Recordings</div>
                <p className="mt-1">Open <strong>Triton LTSA</strong> to scan multi-hour deployments, view soundscape percentiles, and click any hotspot to Zoom-to-Raw.</p>
              </div>
              <div className="panel-muted p-3">
                <div className="font-semibold text-zinc-900">3. Detect &amp; Measure Physics</div>
                <p className="mt-1">Use <strong>Dolphin Lab</strong> (clicks, buzzes, whistles, TDOA) or <strong>Forensics</strong> (Praat F0, Jitter, Shimmer, HNR, Formants).</p>
              </div>
              <div className="panel-muted p-3">
                <div className="font-semibold text-zinc-900">4. Verify &amp; Train AI</div>
                <p className="mt-1">Send detections to <strong>APLOSE Annotator</strong> to verify boxes, then 1-click crop them into <strong>Models &amp; Data</strong> to train your ResNet-18.</p>
              </div>
            </div>
          </div>
        )}

        {showHistory && (
          <div className="panel p-4 space-y-3">
            <div className="flex items-center justify-between border-b border-zinc-100 pb-2">
              <span className="text-xs font-semibold text-zinc-900">Recent Analysis Runs (Persisted)</span>
              <button type="button" onClick={() => setShowHistory(false)} className="text-zinc-400 hover:text-zinc-700 cursor-pointer">
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            {historyList.length === 0 ? (
              <p className="text-xs text-zinc-500">No saved runs yet. Run an analysis in any tab to record it here.</p>
            ) : (
              <div className="grid gap-2 sm:grid-cols-3 text-xs">
                {historyList.map((item) => (
                  <div key={item.id} className="panel-muted p-2.5 flex flex-col justify-between">
                    <div className="flex items-center justify-between gap-2">
                      <span className="rounded bg-zinc-200 px-1.5 py-0.5 font-mono text-[10px] uppercase text-zinc-800">
                        {item.kind}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-400">
                        {new Date(item.created_at).toLocaleTimeString()}
                      </span>
                    </div>
                    <div className="mt-1 font-medium text-zinc-900 truncate">{item.title}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeTab === 'analyzer' && (
          <AnalyzerTab
            cmap={cmap}
            taxonId={taxonId}
            taxonProfile={activeTaxon}
            modelReady={Boolean(status?.models?.acoustic_resnet?.ready)}
            onSendToAplose={sendToAplose}
          />
        )}
        {activeTab === 'dolphin' && (
          <DolphinTab
            handoffFile={dolphinHandoffFile}
            onSendToAplose={sendToAplose}
          />
        )}
        {activeTab === 'ltsa' && (
          <LtsaTab
            cmap={cmap}
            onSendToDolphin={sendSliceToDolphin}
            onSendToAplose={sendToAplose}
          />
        )}
        {activeTab === 'aplose' && (
          <AploseTab
            cmap={cmap}
            taxonId={taxonId}
            handoff={aploseHandoff}
            onRefreshStatus={() => {
              refreshStatus()
              refreshTaxa()
            }}
          />
        )}
        {activeTab === 'forensics' && (
          <ForensicsTab cmap={cmap} taxonId={taxonId} taxonProfile={activeTaxon} />
        )}
        {activeTab === 'batch' && <BatchTab taxonId={taxonId} taxonProfile={activeTaxon} />}
        {activeTab === 'radar' && <RadarTab taxonId={taxonId} />}
        {activeTab === 'sentinel' && (
          <SentinelTab status={status} onRefreshStatus={refreshStatus} />
        )}
        {activeTab === 'lab' && (
          <LabTab
            taxonId={taxonId}
            status={status}
            onRefreshStatus={() => {
              refreshStatus()
              refreshTaxa()
            }}
          />
        )}
      </main>
    </div>
  )
}
