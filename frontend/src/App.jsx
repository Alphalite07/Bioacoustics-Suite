import React, { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  BookOpen,
  Database,
  FileAudio,
  FolderKanban,
  GitBranch,
  Home,
  Loader2,
  Menu,
  Moon,
  Play,
  Radio,
  Scissors,
  Sun,
  Tag,
  Upload,
  Video,
  Waves,
  X,
} from 'lucide-react'
import OverviewTab from './tabs/OverviewTab'
import TutorialTab from './tabs/TutorialTab'
import PipelineTab from './tabs/PipelineTab'
import AnalyzerTab from './tabs/AnalyzerTab'
import DolphinTab from './tabs/DolphinTab'
import ForensicsTab from './tabs/ForensicsTab'
import BatchTab from './tabs/BatchTab'
import RadarTab from './tabs/RadarTab'
import ProjectBar from './components/ProjectBar'
import TritonWorkstation from './components/TritonWorkstation'

const AploseTab = lazy(() => import('./tabs/AploseTab'))
const SentinelTab = lazy(() => import('./tabs/SentinelTab'))
const LabTab = lazy(() => import('./tabs/LabTab'))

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
      { id: 'pipeline', label: 'Data Model & Pipeline', icon: GitBranch },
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
      { id: 'sentinel', label: 'Optional Multimodal Sync', icon: Video },
      { id: 'lab', label: 'AI Studio & Data', icon: Database },
    ],
  },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('overview')
  const [mobileNavOpen, setMobileNavOpen] = useState(false)
  const [openAppMenu, setOpenAppMenu] = useState(null)
  const topAudioInputRef = useRef(null)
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

  // Shared active recording across tabs + cross-tab session cache
  const [sharedAudioFile, setSharedAudioFile] = useState(null)
  const [workspaceMode, setWorkspaceMode] = useState('quick')
  const [activeProjectId, setActiveProjectId] = useState(null)
  const [projectRevision, setProjectRevision] = useState(0)
  const [projectTrainingMetrics, setProjectTrainingMetrics] = useState(null)
  const [dolphinHandoffFile, setDolphinHandoffFile] = useState(null)
  const [aploseHandoff, setAploseHandoff] = useState(null)
  const [pipelineRunning, setPipelineRunning] = useState(false)
  const [pipelineError, setPipelineError] = useState('')
  const [audioSessionCache, setAudioSessionCache] = useState(null)
  const [pipelineConfig, setPipelineConfig] = useState({
    channel_mode: 'stereo_array',
    calibrate_spl: false,
    sensitivity_dbv: -165,
    preamp_gain_db: 0,
    mic_spacing_m: 0.5,
    click_highpass_hz: 5000,
    min_ici_ms: 2.0,
    threshold_sigma: 6.0,
    buzz_threshold_ms: 12.0,
    click_rule: 'all',
    whistle_fmin_hz: 2000,
    whistle_fmax_hz: 30000,
    snr_percentile: 82,
    time_expansion: 0.2,
    gpl_nu: 2.5,
    baleen_fmin_hz: 15,
    baleen_fmax_hz: 600,
    enable_clicks: true,
    enable_whistles: true,
    enable_gpl: true,
    enable_baleen: false,
    enable_ltsa: true,
    enable_praat: true,
    enable_slicer: true,
    enable_aplose: true,
    auto_send_to_aplose: false,
    aplose_campaign: 'default_campaign',
    reduce_noise: true,
  })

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

  const updateTabCache = useCallback((tabKey, payload) => {
    setAudioSessionCache((prev) => ({
      ...(prev || {}),
      [tabKey]: payload,
    }))
  }, [])

  const runFullPipeline = useCallback(
    async (fileOverride = null, configOverride = null, taxonOverride = null) => {
      const target = fileOverride || sharedAudioFile
      if (!target) return null
      setPipelineRunning(true)
      setPipelineError('')
      try {
        const effTaxon = taxonOverride || taxonId
        const effCfg = {
          ...(configOverride || pipelineConfig),
          taxon_id: effTaxon,
          cmap,
        }
        const form = new FormData()
        form.append('file', target)
        form.append('pipeline_config', JSON.stringify(effCfg))
        const res = await fetch('/api/pipeline/run', { method: 'POST', body: form })
        const json = await res.json()
        if (!res.ok) throw new Error(json.detail || 'Unified pipeline failed')
        setAudioSessionCache({
          fileKey: `${target.name}::${target.size}::${target.lastModified}`,
          taxonId: effTaxon,
          pipelineSummary: json,
          ltsa: json.ltsa || null,
          dolphin: json.dolphin || null,
          aplose: json.aplose || null,
          forensics: json.forensics || null,
          media: json.media || null,
        })
        return json
      } catch (err) {
        setPipelineError(err.message || 'Unified pipeline failed')
        return null
      } finally {
        setPipelineRunning(false)
      }
    },
    [sharedAudioFile, pipelineConfig, taxonId, cmap],
  )

  const handleLoadDemo = useCallback(
    async (preset) => {
      const res = await fetch(`/api/demo/wav?preset=${encodeURIComponent(preset)}`)
      if (!res.ok) return
      const blob = await res.blob()
      const fname = preset === 'avian' ? 'demo_avian_song_44k.wav' : 'demo_cetacean_encounter_96k.wav'
      const demoFile = new File([blob], fname, { type: 'audio/wav' })
      const nextTaxon = preset === 'avian' ? 'avian' : 'marine_cetacean'
      setTaxonId(nextTaxon)
      setSharedAudioFile(demoFile)
      await runFullPipeline(demoFile, pipelineConfig, nextTaxon)
      setActiveTab(preset === 'avian' ? 'forensics' : 'pipeline')
    },
    [runFullPipeline, pipelineConfig],
  )

  const handleGlobalUpload = useCallback(
    (f, autoRun = true) => {
      if (!f) return
      setSharedAudioFile(f)
      if (autoRun) {
        runFullPipeline(f)
      }
    },
    [runFullPipeline],
  )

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
    setOpenAppMenu(null)
  }

  const appMenuItems = {
    File: [
      ['Open Audio / Deployment', () => topAudioInputRef.current?.click()],
      ['Project Workspace', () => { setWorkspaceMode('deployment'); selectTab('ltsa') }],
    ],
    Tools: [
      ['Make LTSA / Audio tools', () => selectTab('ltsa')],
      ['Benchmark Runner', () => selectTab('batch')],
      ['Praat Pipeline', () => selectTab('forensics')],
    ],
    Parameters: [
      ['Triton analysis controls', () => selectTab('ltsa')],
      ['Pipeline parameter presets', () => selectTab('pipeline')],
    ],
    Remoras: [
      ['Logger & Soundscape Metrics', () => selectTab('ltsa')],
      ['Active Learning / AI Lab', () => selectTab('lab')],
      ['APLOSE Review', () => selectTab('aplose')],
      ['Sentinel Multimodal Sync', () => selectTab('sentinel')],
    ],
    Help: [
      ['Keyboard shortcuts & quick guide', () => selectTab('tutorial')],
      ['About Bioacoustics Suite', () => selectTab('overview')],
    ],
  }

  return (
    <div className="min-h-screen bg-[#F6F6F4] text-zinc-900 flex flex-col">
      {/* Sticky Top Context Bar */}
      <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white">
        <nav aria-label="Application menu" className="relative flex items-center gap-1 border-b border-zinc-100 px-4 py-1 text-[11px] font-medium text-zinc-600">
          {Object.keys(appMenuItems).map((menu) => (
            <div className="relative" key={menu}>
              <button key={menu} type="button" aria-expanded={openAppMenu === menu}
                onClick={() => setOpenAppMenu((current) => current === menu ? null : menu)}
                className="rounded px-2 py-1 hover:bg-zinc-100 hover:text-zinc-900">
                {menu}
              </button>
              {openAppMenu === menu && <div className="absolute left-0 top-full z-50 mt-1 min-w-48 rounded border border-zinc-200 bg-white p-1 shadow-lg dark:border-zinc-700 dark:bg-zinc-900">
                {appMenuItems[menu].map(([label, action]) => (
                  <button type="button" key={label} onClick={action}
                    className="block w-full rounded px-2.5 py-2 text-left text-xs hover:bg-zinc-100 dark:hover:bg-zinc-800">{label}</button>
                ))}
              </div>}
            </div>
          ))}
          <input ref={topAudioInputRef} type="file" accept=".wav,.flac,.ogg,.xwav" className="hidden"
            onChange={(event) => {
              const file = event.target.files?.[0]
              if (file) handleGlobalUpload(file, false)
              event.target.value = ''
              setOpenAppMenu(null)
            }} />
          <span className="ml-auto hidden font-mono text-zinc-400 sm:inline">LTSA · Spectrogram · Spectra · Timeseries</span>
        </nav>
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
            <ProjectBar
              mode={workspaceMode}
              onModeChange={(mode) => {
                setWorkspaceMode(mode)
                if (mode === 'deployment') setActiveTab('ltsa')
              }}
              activeProjectId={activeProjectId}
              onProjectChange={setActiveProjectId}
              onProjectUpdated={() => setProjectRevision((revision) => revision + 1)}
            />
            <label className="inline-flex items-center gap-1.5 rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-700 hover:bg-zinc-50 cursor-pointer">
              <Upload className="h-3 w-3" />
              <span>{sharedAudioFile ? 'Switch Audio' : 'Upload Audio Once'}</span>
              <input
                type="file"
                accept=".wav,.flac,.ogg,.mp3,.mp4"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleGlobalUpload(f, true)
                }}
              />
            </label>

            {sharedAudioFile && (
              <button
                type="button"
                onClick={() => runFullPipeline()}
                disabled={pipelineRunning}
                title="Analyze active audio across LTSA, PAMGuard, APLOSE, Praat & Slicer in one pass"
                className="inline-flex items-center gap-1.5 rounded border border-zinc-300 bg-zinc-50 px-2.5 py-1 text-[11px] font-medium text-zinc-800 hover:bg-zinc-100 cursor-pointer"
              >
                {pipelineRunning ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Play className="h-3 w-3" />
                )}
                <span className="max-w-36 truncate font-mono">{sharedAudioFile.name}</span>
                <span className="hidden md:inline text-zinc-500">
                  {pipelineRunning ? '· Running...' : '· Run All'}
                </span>
              </button>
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
            {pipelineError && (
              <div className="mb-4 rounded-md border border-red-300 bg-red-50 px-4 py-2.5 text-xs text-red-800">
                Pipeline error: {pipelineError}
              </div>
            )}
            <Suspense
              fallback={
                <div role="status" className="panel-muted p-4 text-xs text-zinc-500">
                  Loading workspace view…
                </div>
              }
            >
            {activeTab === 'overview' && (
              <OverviewTab
                status={status}
                mlStatus={mlStatus}
                activeFile={sharedAudioFile}
                pipelineRunning={pipelineRunning}
                onRunPipeline={() => runFullPipeline()}
                onLoadDemo={handleLoadDemo}
                onNavigate={selectTab}
                onUploadGlobal={(f) => handleGlobalUpload(f, true)}
              />
            )}
            {activeTab === 'tutorial' && (
              <TutorialTab onNavigate={selectTab} onLoadDemo={handleLoadDemo} />
            )}
            {activeTab === 'pipeline' && (
              <PipelineTab
                sharedFile={sharedAudioFile}
                onUploadGlobal={handleGlobalUpload}
                config={pipelineConfig}
                onChangeConfig={setPipelineConfig}
                onRunPipeline={runFullPipeline}
                running={pipelineRunning}
                sessionCache={audioSessionCache}
                status={status}
                taxonId={taxonId}
                onNavigate={selectTab}
              />
            )}
            {activeTab === 'analyzer' && (
              <AnalyzerTab
                cmap={cmap}
                taxonId={taxonId}
                taxonProfile={activeTaxon}
                modelReady={Boolean(status?.models?.acoustic_resnet?.ready)}
                sharedFile={sharedAudioFile}
                cachedData={audioSessionCache?.media || null}
                onCacheUpdate={(val) => updateTabCache('media', val)}
                onFileChange={(f) => handleGlobalUpload(f, false)}
                onSendToAplose={sendToAplose}
              />
            )}
            {activeTab === 'dolphin' && (
              <DolphinTab
                handoffFile={dolphinHandoffFile}
                sharedFile={sharedAudioFile}
                cachedData={audioSessionCache?.dolphin || null}
                onCacheUpdate={(val) => updateTabCache('dolphin', val)}
                onFileChange={(f) => handleGlobalUpload(f, false)}
                onSendToAplose={sendToAplose}
              />
            )}
            {activeTab === 'ltsa' && (
              <TritonWorkstation
                cmap={cmap}
                sharedFile={sharedAudioFile}
                cachedData={audioSessionCache?.ltsa || null}
                onCacheUpdate={(val) => updateTabCache('ltsa', val)}
                onSendToDolphin={sendSliceToDolphin}
                onSendToAplose={sendToAplose}
                onNavigate={selectTab}
                onFileChange={(file) => handleGlobalUpload(file, false)}
                workspaceMode={workspaceMode}
                projectId={activeProjectId}
                projectRevision={projectRevision}
              />
            )}
            {activeTab === 'aplose' && (
              <AploseTab
                cmap={cmap}
                taxonId={taxonId}
                handoff={aploseHandoff}
                sharedFile={sharedAudioFile}
                cachedData={audioSessionCache?.aplose || null}
                onCacheUpdate={(val) => updateTabCache('aplose', val)}
                onFileChange={(f) => handleGlobalUpload(f, false)}
                onRefreshStatus={() => {
                  refreshStatus()
                  refreshTaxa()
                }}
                onOpenTraining={(result) => {
                  setProjectTrainingMetrics(result)
                  selectTab('lab')
                }}
              />
            )}
            {activeTab === 'forensics' && (
              <ForensicsTab
                cmap={cmap}
                taxonId={taxonId}
                taxonProfile={activeTaxon}
                sharedFile={sharedAudioFile}
                cachedData={audioSessionCache?.forensics || null}
                onCacheUpdate={(val) => updateTabCache('forensics', val)}
                onFileChange={(f) => handleGlobalUpload(f, false)}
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
                projectTrainingMetrics={projectTrainingMetrics}
                onRefreshStatus={() => {
                  refreshStatus()
                  refreshTaxa()
                }}
              />
            )}
            </Suspense>
          </div>
        </main>
      </div>
    </div>
  )
}
