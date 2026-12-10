import React, { useCallback, useEffect, useState } from 'react'
import {
  Activity,
  BookOpen,
  Database,
  FileAudio,
  FolderKanban,
  Home,
  Layers,
  Menu,
  Moon,
  Radio,
  Scissors,
  Sun,
  Tag,
  Video,
  Waves,
  X,
} from 'lucide-react'
import OverviewTab from './tabs/OverviewTab'
import TutorialTab from './tabs/TutorialTab'
import AnalyzerTab from './tabs/AnalyzerTab'
import AploseTab from './tabs/AploseTab'
import DolphinTab from './tabs/DolphinTab'
import ForensicsTab from './tabs/ForensicsTab'
import BatchTab from './tabs/BatchTab'
import LtsaTab from './tabs/LtsaTab'
import RadarTab from './tabs/RadarTab'
import SentinelTab from './tabs/SentinelTab'
import LabTab from './tabs/LabTab'

const NAV_GROUPS = [
  {
    label: 'Workspace',
    items: [
      { id: 'overview', label: 'Overview & Demo', icon: Home },
      { id: 'tutorial', label: 'Tutorial & Field Guide', icon: BookOpen },
    ],
  },
  {
    label: 'Marine & PAM',
    items: [
      { id: 'ltsa', label: 'Triton LTSA & Logger', icon: Waves },
      { id: 'dolphin', label: 'PAMGuard Workbench', icon: Activity },
      { id: 'radar', label: 'Live Radar', icon: Radio },
    ],
  },
  {
    label: 'Annotation & Physics',
    items: [
      { id: 'aplose', label: 'APLOSE Studio', icon: Tag },
      { id: 'forensics', label: 'Praat Forensics', icon: FileAudio },
      { id: 'analyzer', label: 'Slicer & Classifier', icon: Scissors },
    ],
  },
  {
    label: 'Scale, Vision & AI',
    items: [
      { id: 'batch', label: 'Batch & Actograms', icon: FolderKanban },
      { id: 'sentinel', label: 'Kinematic Sentinel', icon: Video },
      { id: 'lab', label: 'AI Studio & Data', icon: Database },
    ],
  },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [darkMode, setDarkMode] = useState(() => {
    try {
      const saved = localStorage.getItem('bioacoustics_theme')
      return saved ? saved === 'dark' : true
    } catch {
      return true
    }
  })

  useEffect(() => {
    const root = document.documentElement
    if (darkMode) root.classList.add('dark')
    else root.classList.remove('dark')
    try {
      localStorage.setItem('bioacoustics_theme', darkMode ? 'dark' : 'light')
    } catch {
      // ignore
    }
  }, [darkMode])
  const [taxonId, setTaxonId] = useState('universal')
  const [taxaList, setTaxaList] = useState([])
  const [cmap, setCmap] = useState('gray')
  const [status, setStatus] = useState(null)
  const [mlStatus, setMlStatus] = useState(null)

  // Shared active recording across tabs + cross-tab handoffs
  const [sharedAudioFile, setSharedAudioFile] = useState(null)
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
    fetch('/api/ml/status')
      .then((r) => r.json())
      .then((d) => setMlStatus(d))
      .catch(() => {})
  }, [taxonId])

  useEffect(() => {
    refreshTaxa()
  }, [refreshTaxa])

  useEffect(() => {
    refreshStatus()
  }, [refreshStatus])

  const activeTaxon = status?.taxon || taxaList.find((t) => t.id === taxonId)

  const handleLoadDemo = useCallback(async (preset) => {
    const res = await fetch(`/api/demo/wav?preset=${encodeURIComponent(preset)}`)
    if (!res.ok) return
    const blob = await res.blob()
    const fname = preset === 'avian' ? 'demo_avian_song_44k.wav' : 'demo_cetacean_encounter_96k.wav'
    const demoFile = new File([blob], fname, { type: 'audio/wav' })
    setSharedAudioFile(demoFile)
    if (preset === 'avian') {
      setTaxonId('avian')
      setActiveTab('forensics')
    } else {
      setTaxonId('marine_cetacean')
      setDolphinHandoffFile(demoFile)
      setActiveTab('dolphin')
    }
  }, [])

  const handleGlobalUpload = useCallback((f) => {
    setSharedAudioFile(f)
    setDolphinHandoffFile(f)
  }, [])

  const sendSliceToDolphin = useCallback((wavFile) => {
    setSharedAudioFile(wavFile)
    setDolphinHandoffFile(wavFile)
    setActiveTab('dolphin')
  }, [])

  const sendToAplose = useCallback((payload) => {
    if (payload?.file) setSharedAudioFile(payload.file)
    setAploseHandoff({ ...payload, nonce: Date.now() })
    setActiveTab('aplose')
  }, [])

  const selectTab = (id) => {
    setActiveTab(id)
    setMobileNavOpen(false)
  }

  return (
    <div className="min-h-screen bg-[#F6F6F4] text-zinc-900 flex flex-col">
      {/* Sticky Top Context Bar */}
      <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileNavOpen((v) => !v)}
              className="rounded border border-zinc-200 p-1.5 text-zinc-700 lg:hidden cursor-pointer"
              aria-label="Toggle Menu"
            >
              {mobileNavOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <div className="flex items-baseline gap-2.5">
              <span className="text-sm font-semibold tracking-tight text-zinc-900">
                Bioacoustics Suite
              </span>
              <span className="hidden text-[11px] text-zinc-400 sm:inline">
                Triton · PAMGuard · APLOSE · Praat · AI
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            {sharedAudioFile && (
              <div className="hidden md:flex items-center gap-1.5 rounded-md border border-zinc-200 bg-zinc-50 px-2.5 py-1 text-[11px] text-zinc-700">
                <Layers className="h-3 w-3 text-zinc-500" />
                <span className="max-w-44 truncate font-mono">{sharedAudioFile.name}</span>
              </div>
            )}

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
              onClick={() => setDarkMode((d) => !d)}
              title={darkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="inline-flex items-center gap-1 rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-700 hover:bg-zinc-50 cursor-pointer"
            >
              {darkMode ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
              <span className="hidden sm:inline">{darkMode ? 'Light' : 'Dark'}</span>
            </button>

            <div className="hidden sm:flex items-center gap-1.5 border-l border-zinc-200 pl-3 font-mono text-[11px] tabular-nums text-zinc-600">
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
      </header>

      <div className="flex flex-1">
        {/* Left Studio Sidebar */}
        <aside
          className={`${
            mobileNavOpen ? 'fixed inset-y-12 left-0 z-20 block shadow-lg' : 'hidden'
          } w-56 shrink-0 border-r border-zinc-200 bg-white p-3 lg:block`}
        >
          <div className="space-y-4">
            {NAV_GROUPS.map((group) => (
              <div key={group.label}>
                <div className="px-2 pb-1 text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                  {group.label}
                </div>
                <div className="space-y-0.5">
                  {group.items.map((item) => {
                    const Icon = item.icon
                    const active = activeTab === item.id
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => selectTab(item.id)}
                        className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer ${
                          active
                            ? 'bg-zinc-900 text-white'
                            : 'text-zinc-600 hover:bg-zinc-100 hover:text-zinc-900'
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5 shrink-0" />
                        <span className="truncate">{item.label}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            ))}
          </div>
        </aside>

        {/* Main Workspace Canvas */}
        <main className="min-w-0 flex-1 p-4 sm:p-6">
          <div className="mx-auto max-w-6xl">
            {activeTab === 'overview' && (
              <OverviewTab
                status={status}
                mlStatus={mlStatus}
                activeFile={sharedAudioFile}
                onLoadDemo={handleLoadDemo}
                onNavigate={selectTab}
                onUploadGlobal={handleGlobalUpload}
              />
            )}
            {activeTab === 'tutorial' && (
              <TutorialTab onNavigate={selectTab} onLoadDemo={handleLoadDemo} />
            )}
            {activeTab === 'analyzer' && (
              <AnalyzerTab
                cmap={cmap}
                taxonId={taxonId}
                taxonProfile={activeTaxon}
                modelReady={Boolean(status?.models?.acoustic_resnet?.ready)}
                sharedFile={sharedAudioFile}
                onFileChange={setSharedAudioFile}
                onSendToAplose={sendToAplose}
              />
            )}
            {activeTab === 'dolphin' && (
              <DolphinTab
                handoffFile={dolphinHandoffFile}
                sharedFile={sharedAudioFile}
                onFileChange={setSharedAudioFile}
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
                sharedFile={sharedAudioFile}
                onFileChange={setSharedAudioFile}
                onRefreshStatus={() => {
                  refreshStatus()
                  refreshTaxa()
                }}
              />
            )}
            {activeTab === 'forensics' && (
              <ForensicsTab
                cmap={cmap}
                taxonId={taxonId}
                taxonProfile={activeTaxon}
                sharedFile={sharedAudioFile}
                onFileChange={setSharedAudioFile}
              />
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
          </div>
        </main>
      </div>
    </div>
  )
}
