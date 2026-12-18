import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { computeSpectrogram, formatFrequency, monoFrom, parseWav } from './dsp'
import {
  PlaybackEngine,
  decodeAudioFile,
  encodeWavMono,
  exportCanvasPng,
  exportCanvasSvg,
} from './engine'
import { paletteFor } from './Plots'
import {
  AiForensicsWorkspace,
  FullStudioWorkspace,
  PamguardWorkspace,
  RavenWorkspace,
  TritonWorkspace,
} from './workspaces'
import { Field, NumberField, Slider, ToolButton } from './panels'
import {
  KEY_REFERENCES,
  PROJECT_AUTHOR,
  PROJECT_BIBTEX,
  PROJECT_DOI,
  PROJECT_DOI_URL,
  PROJECT_LICENSE,
  PROJECT_ORCID,
  PROJECT_VERSION,
} from './citations'

export const PRESETS = [
  { id: 'raven', label: 'Raven Pro', hint: 'Waveform + spectrogram + selection table' },
  { id: 'triton', label: 'Triton LTSA', hint: 'Multi-hour LTSA pick-and-zoom' },
  { id: 'pamguard', label: 'PAMGuard', hint: 'Module chain, BTDisplay, click inspector' },
  { id: 'ai', label: 'AI & Forensics', hint: 'APLOSE review + Praat + AI studio' },
  { id: 'full', label: 'Full Studio', hint: 'Custom multi-pane layout' },
]

const SPECIES_PRESETS = {
  dolphin: { label: '96 kHz Dolphin', demo: 'cetacean', highFreq: 96000 / 2, lowFreq: 0, fftSize: 1024, cmap: 'grayscale' },
  avian: { label: 'Avian Song', demo: 'avian', highFreq: 12000, lowFreq: 0, fftSize: 1024, cmap: 'grayscale' },
}

const MENUS = ['File', 'Project', 'Deployment', 'Tools', 'Parameters', 'Help']
const MAX_BROWSER_DECODE_BYTES = 150 * 1024 * 1024
const STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === 'true'
const BASE_URL = import.meta.env.BASE_URL || '/'
const LOCAL_ONLY_TIP = 'Available in local / Windows .exe / Docker mode'

function exportSelectionsRavenTxt(selections, filename = 'biosuite_selections.txt') {
  const header = [
    'Selection', 'View', 'Channel', 'Begin Time (s)', 'End Time (s)',
    'Low Freq (Hz)', 'High Freq (Hz)', 'Delta Time (s)', 'Delta Freq (Hz)',
    'Peak Freq (Hz)', 'Peak Power (dB)', 'SNR (dB)', 'Annotation', 'Status',
  ].join('\t')
  const rows = selections.map((sel, index) => [
    index + 1,
    sel.view || 'Spectrogram 1',
    sel.channel ?? 1,
    sel.beginTime.toFixed(4),
    sel.endTime.toFixed(4),
    sel.lowFreq.toFixed(1),
    sel.highFreq.toFixed(1),
    (sel.endTime - sel.beginTime).toFixed(4),
    (sel.highFreq - sel.lowFreq).toFixed(1),
    sel.peakFreq != null ? sel.peakFreq.toFixed(1) : '',
    sel.peakPower != null ? sel.peakPower.toFixed(2) : '',
    sel.snr != null ? sel.snr.toFixed(2) : '',
    sel.label || 'unlabelled',
    sel.status || 'pending',
  ].join('\t'))
  const blob = new Blob([[header, ...rows].join('\n') + '\n'], { type: 'text/tab-separated-values;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function hydrateLtsaPayload(payload, fallbackTave = 0.5, fallbackDfreq = 200) {
  const rows = payload?.ltsa_db || []
  const bins = rows.length
  const columns = rows[0]?.length || 0
  const flat = new Float32Array(bins * columns)
  rows.forEach((row, rowIndex) => {
    row.forEach((value, columnIndex) => {
      flat[columnIndex * bins + rowIndex] = value
    })
  })
  return {
    db: flat,
    columns,
    bins,
    freqs: Float32Array.from(payload?.freqs || []),
    times: Float32Array.from(payload?.times || []),
    taveSec: payload?.time_bin_sec ?? fallbackTave,
    dfreqHz: payload?.freq_bin_hz ?? fallbackDfreq,
    minDb: -120,
    maxDb: -20,
    totalDurationSec: payload?.total_duration_sec || 0,
    fileMap: payload?.file_map || [],
  }
}

function hydrateForensicsPayload(payload, beginSec = 0) {
  const summary = payload?.praat?.summary || payload?.summary
  if (!summary) return null
  const pitchTimes = payload?.praat?.contours?.pitch?.times || []
  const pitchHz = payload?.praat?.contours?.pitch?.hz || []
  return {
    f0: summary.avg_pitch_hz,
    jitterPct: summary.jitter_local_pct ?? null,
    shimmerPct: summary.shimmer_local_pct ?? null,
    hnrDb: summary.avg_hnr_db,
    formants: [summary.avg_f1_hz, summary.avg_f2_hz, summary.avg_f3_hz],
    voicedFrames: summary.voiced_percentage,
    pitchTrack: pitchTimes
      .map((time, index) => ({ timeSec: beginSec + time, f0: pitchHz[index] }))
      .filter((point) => point.f0 != null && Number.isFinite(point.f0)),
    source: 'praat-parselmouth',
  }
}

let selectionCounter = 0

function newSelection(values) {
  selectionCounter += 1
  return {
    id: `sel-${Date.now()}-${selectionCounter}`,
    view: 'Spectrogram 1',
    channel: 1,
    label: '',
    confidence: null,
    status: 'pending',
    source: 'human',
    peakFreq: null,
    peakPower: null,
    snr: null,
    ...values,
  }
}

function bandForClick(click) {
  if (click.type === 'buzz_or_burst' || (click.ici_ms != null && click.ici_ms <= 12)) return 'Buzz'
  const label = click.click_species_class || ''
  if (label.includes('Porpoise')) return 'NBHF Porpoise'
  if (label.includes('Delphinid')) return 'Delphinid'
  if (label.includes('Sperm')) return 'Sperm Whale'
  const khz = Number(click.peak_freq_khz) || 0
  if (khz >= 100) return 'NBHF Porpoise'
  if (khz >= 20) return 'Delphinid'
  if (khz > 0 && khz <= 15) return 'Sperm Whale'
  return 'Unclassified'
}

function mapBackendClicks(analysis) {
  const clicks = analysis?.clicks_analysis?.clicks || []
  return clicks.map((click) => ({
    id: click.id,
    timeSec: click.time_sec,
    amplitude: click.amplitude,
    peakFreqHz: (click.peak_freq_khz || 0) * 1000,
    centroidHz: (click.centroid_khz || 0) * 1000,
    iciMs: click.ici_ms,
    buzz: click.type === 'buzz_or_burst' || (click.ici_ms != null && click.ici_ms <= 12),
    band: bandForClick(click),
    bearingDeg: click.bearing_deg,
    type: click.type,
    waveform: click.waveform_snippet || [],
    spectrum: {
      f: (click.spectrum_khz || []).map((value) => value * 1000),
      db: click.spectrum_db || [],
    },
  }))
}

function mapBackendContours(analysis) {
  const whistles = analysis?.whistles_analysis?.whistles || []
  return whistles
    .map((whistle) => {
      const hz = whistle.contour_hz || []
      if (hz.length < 2) return null
      return hz.map((frequency, index) => ({
        t: whistle.start_sec + ((whistle.end_sec - whistle.start_sec) * index) / (hz.length - 1),
        f: frequency,
      }))
    })
    .filter(Boolean)
}

function loadStoredTheme() {
  try {
    const stored = localStorage.getItem('biosuite_workbench_theme')
    if (stored === 'dark' || stored === 'light') return stored
  } catch {
    // ignore
  }
  return 'light'
}

export default function Workbench({ initialPreset = 'raven', onBackToOverview = null } = {}) {
  const [theme, setTheme] = useState(loadStoredTheme)
  const [preset, setPreset] = useState(initialPreset)
  const [openMenu, setOpenMenu] = useState(null)
  const [audio, setAudio] = useState(null)
  const [sourceFile, setSourceFile] = useState(null)
  const [channelMode, setChannelMode] = useState('mix')
  const [view, setView] = useState({ startSec: 0, durationSec: 8, lowFreq: 0, highFreq: 48000 })
  const [spec, setSpecState] = useState({
    fftSize: 1024, window: 'hann', overlap: 75, cmap: 'grayscale',
    brightness: 0, contrast: 1, floorDb: -110, ceilingDb: -20, calibration: 165,
  })
  const [settings, setSettingsState] = useState({
    thresholdSigma: 6, minIciMs: 2, tave: 5, dfreq: 200,
    whistleMinHz: 2000, whistleMaxHz: 30000, gplNu: 2.5,
    minPitch: 80, maxPitch: 1800, backbone: 'resnet18', seed: 42,
    sensitivity: -165, highpassHz: 5000, retrainMode: 'probe', epochs: 1,
  })
  const [selections, setSelections] = useState([])
  const [activeSelection, setActiveSelection] = useState(-1)
  const [cursor, setCursor] = useState(null)
  const [playhead, setPlayhead] = useState(null)
  const [playing, setPlaying] = useState(false)
  const [playRate, setPlayRate] = useState(1)
  const [loopSelection, setLoopSelection] = useState(false)
  const [filterToBox, setFilterToBox] = useState(false)
  const [gain, setGainState] = useState(1)
  const [overlays, setOverlays] = useState({ selections: true, ai: true, whistles: true, clicks: true, pitch: false })
  const [bearingMode, setBearingMode] = useState('tdoa')
  const [selectedClick, setSelectedClick] = useState(null)
  const [loggerEntries, setLoggerEntries] = useState([])
  const [projects, setProjects] = useState([])
  const [projectId, setProjectId] = useState(null)
  const [project, setProject] = useState(null)
  const [projectFiles, setProjectFiles] = useState([])
  const [activeFileId, setActiveFileId] = useState(null)
  const [sliceInfo, setSliceInfo] = useState(null)
  const [annotations, setAnnotations] = useState([])
  const [training, setTraining] = useState(null)
  const [trainingBusy, setTrainingBusy] = useState(false)
  const [ltsa, setLtsa] = useState(null)
  const [ltsaBusy, setLtsaBusy] = useState(false)
  const [ltsaMessage, setLtsaMessage] = useState('')
  const [sliceDuration, setSliceDuration] = useState(8)
  const [analysis, setAnalysis] = useState(null)
  const [analysisBusy, setAnalysisBusy] = useState(false)
  const [analysisError, setAnalysisError] = useState('')
  const [analysisJobId, setAnalysisJobId] = useState(null)
  const [analysisKind, setAnalysisKind] = useState(null)
  const [forensics, setForensics] = useState(null)
  const [forensicsJobId, setForensicsJobId] = useState(null)
  const [forensicsBusy, setForensicsBusy] = useState(false)
  const [moduleEnabled, setModuleEnabled] = useState({})
  const [status, setStatus] = useState('')
  const [video, setVideo] = useState({ url: null, tracks: [] })
  const [videoOffset, setVideoOffset] = useState(0)
  const [projectDialog, setProjectDialog] = useState(null)
  const [helpOpen, setHelpOpen] = useState(false)
  const [aboutOpen, setAboutOpen] = useState(false)
  const [bibtexCopied, setBibtexCopied] = useState(false)
  const [indices, setIndices] = useState(null)
  const [indicesBusy, setIndicesBusy] = useState(false)
  const [summary, setSummary] = useState(null)
  const [summaryBusy, setSummaryBusy] = useState(false)
  const [busyMessage, setBusyMessage] = useState('')
  const [largeFileNotice, setLargeFileNotice] = useState(null)
  const engineRef = useRef(null)
  const videoRef = useRef(null)
  const mainCanvasRef = useRef(null)

  const palette = paletteFor(theme)
  const samples = useMemo(
    () => (audio ? monoFrom(audio.channels, channelMode) : null),
    [audio, channelMode],
  )

  // The spectrogram tile is a rendering transform only; all detections and
  // measurements come from the Python backend.
  const tile = useMemo(() => {
    if (!samples) return null
    return computeSpectrogram(samples, audio.sampleRate, {
      fftSize: spec.fftSize,
      windowName: spec.window,
      overlapPct: spec.overlap,
      startSec: view.startSec,
      durationSec: view.durationSec,
      maxFreq: view.highFreq,
      maxFrames: 1400,
    })
  }, [samples, audio, spec.fftSize, spec.window, spec.overlap, view.startSec, view.durationSec, view.highFreq])

  const clicks = useMemo(() => mapBackendClicks(analysis), [analysis])
  const contours = useMemo(() => {
    if (!overlays.whistles) return []
    return mapBackendContours(analysis)
  }, [analysis, overlays.whistles])

  const aiDetections = useMemo(
    () => annotations
      .filter((item) => item.source === 'ai' || item.source === 'detector')
      .filter((item) => !activeFileId || item.file_id === activeFileId)
      .map((item) => ({
        startSec: item.start_sec,
        endSec: item.end_sec,
        lowFreqHz: item.min_hz,
        highFreqHz: item.max_hz,
        label: item.label,
      })),
    [annotations, activeFileId],
  )

  const selectionSummary = useMemo(() => {
    const selection = selections[activeSelection]
    return selection ? { low: selection.lowFreq, high: selection.highFreq } : null
  }, [selections, activeSelection])

  const setSpec = useCallback((patch) => setSpecState((current) => ({ ...current, ...patch })), [])
  const setSettings = useCallback((patch) => setSettingsState((current) => ({ ...current, ...patch })), [])

  useEffect(() => {
    const root = document.documentElement
    if (theme === 'dark') root.classList.add('dark')
    else root.classList.remove('dark')
    try {
      localStorage.setItem('biosuite_workbench_theme', theme)
    } catch {
      // ignore
    }
  }, [theme])

  useEffect(() => {
    if (!engineRef.current) engineRef.current = new PlaybackEngine()
    return () => engineRef.current?.stop()
  }, [])

  const resetAnalysisState = useCallback(() => {
    setAnalysis(null)
    setAnalysisJobId(null)
    setAnalysisKind(null)
    setAnalysisError('')
    setSelectedClick(null)
    setForensics(null)
    setForensicsJobId(null)
  }, [])

  const adoptAudio = useCallback((decoded, { keepLtsa = false } = {}) => {
    setAudio(decoded)
    setSelections([])
    setActiveSelection(-1)
    setCursor(null)
    setPlayhead(0)
    if (!keepLtsa) setLtsa(null)
    resetAnalysisState()
    setBearingMode('amplitude')
    setView({
      startSec: 0,
      durationSec: Math.min(8, Math.max(0.5, decoded.durationSec)),
      lowFreq: 0,
      highFreq: Math.min(decoded.sampleRate / 2, 96000),
    })
    engineRef.current?.load(decoded.channels, decoded.sampleRate)
    setStatus(`${decoded.name} · ${(decoded.sampleRate / 1000).toFixed(3)} kHz native · ${decoded.durationSec.toFixed(2)} s`)
  }, [resetAnalysisState])

  // --- Python detector runs ------------------------------------------------

  const runDetectors = useCallback(async (options = {}) => {
    if (STATIC_DEMO) {
      setStatus('Static demo uses precomputed Python detector outputs · Download Windows .exe or run biosuite serve for live re-runs')
      return analysis
    }
    const project = options.projectId ?? projectId
    const fileId = options.fileId ?? activeFileId
    const uploadFile = options.file ?? sourceFile
    const durationSec = options.durationSec ?? (audio ? Math.min(30, audio.durationSec) : 0)
    if (!fileId && !uploadFile) return null
    setAnalysisBusy(true)
    setAnalysisError('')
    try {
      let payload
      if (project && fileId) {
        const response = await fetch(`/api/projects/${project}/files/${fileId}/analyze`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            start_sec: 0,
            duration_sec: Math.max(0.5, Math.min(30, durationSec)),
            click_highpass_hz: settings.highpassHz,
            min_ici_ms: settings.minIciMs,
            threshold_sigma: settings.thresholdSigma,
            buzz_threshold_ms: 12,
            whistle_fmin_hz: settings.whistleMinHz,
            whistle_fmax_hz: settings.whistleMaxHz,
            snr_percentile: 82,
            detect_gpl: true,
            gpl_nu: settings.gplNu,
          }),
        })
        payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Detector run failed')
        setAnalysisKind('project')
      } else {
        const form = new FormData()
        form.append('file', uploadFile)
        form.append('click_highpass_hz', String(settings.highpassHz))
        form.append('min_ici_ms', String(settings.minIciMs))
        form.append('threshold_sigma', String(settings.thresholdSigma))
        form.append('buzz_threshold_ms', '12')
        // Signed dB re 1 V/uPa. 0 dB is the Uncalibrated preset, so it stays uncalibrated.
        form.append('sensitivity_dbv', String(settings.sensitivity))
        form.append('calibrate_spl', settings.sensitivity !== 0 ? 'true' : 'false')
        form.append('whistle_fmin_hz', String(settings.whistleMinHz))
        form.append('whistle_fmax_hz', String(settings.whistleMaxHz))
        form.append('snr_percentile', '82')
        form.append('detect_gpl', 'true')
        form.append('gpl_nu', String(settings.gplNu))
        form.append('cluster_whistles', 'true')
        const response = await fetch('/api/analyze/dolphin', { method: 'POST', body: form })
        payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Detector run failed')
        setAnalysisKind('dolphin')
      }
      setAnalysis(payload)
      setAnalysisJobId(payload.job_id || null)
      const hasBearing = (payload.clicks_analysis?.clicks || []).some(
        (click) => click.bearing_deg != null,
      )
      setBearingMode(hasBearing ? 'tdoa' : 'amplitude')
      setStatus(
        `Backend detectors · ${payload.clicks_analysis?.click_count ?? 0} clicks · `
        + `${payload.whistles_analysis?.whistle_count ?? 0} whistles`,
      )
      return payload
    } catch (error) {
      setAnalysisError(error.message)
      setStatus(`Detector run failed: ${error.message}`)
      return null
    } finally {
      setAnalysisBusy(false)
    }
  }, [projectId, activeFileId, audio, sourceFile, settings])

  // --- Audio loading -------------------------------------------------------

  const loadFile = useCallback(async (file) => {
    if (!file) return
    if (STATIC_DEMO) {
      setStatus(`Local audio upload is disabled in GitHub Pages Static Demo (${LOCAL_ONLY_TIP}).`)
      return
    }
    if (file.size > MAX_BROWSER_DECODE_BYTES) {
      const sizeMb = (file.size / 1048576).toFixed(0)
      setBusyMessage(`Streaming ${file.name} (${sizeMb} MB) to Python backend (0%)…`)
      setStatus(`Streaming ${file.name} (${sizeMb} MB) in constant-memory mode…`)
      try {
        const payload = await new Promise((resolve, reject) => {
          const xhr = new XMLHttpRequest()
          xhr.open('POST', '/api/audio/open-large')
          xhr.upload.onprogress = (evt) => {
            if (evt.lengthComputable) {
              const pct = Math.min(99, Math.round((evt.loaded / evt.total) * 100))
              setBusyMessage(`Streaming ${file.name} (${sizeMb} MB) to backend · ${pct}%…`)
            }
          }
          xhr.onload = () => {
            try {
              const data = JSON.parse(xhr.responseText || '{}')
              if (xhr.status >= 200 && xhr.status < 300) resolve(data)
              else reject(new Error(data.detail || `Upload failed (HTTP ${xhr.status})`))
            } catch {
              reject(new Error(`Upload failed (HTTP ${xhr.status})`))
            }
          }
          xhr.onerror = () => reject(new Error('Network error while streaming large audio file'))
          const form = new FormData()
          form.append('file', file)
          form.append('hydrophone_sensitivity_db', String(settings.sensitivity))
          form.append('species_preset', 'marine_cetacean')
          xhr.send(form)
        })

        const proj = payload.project
        const indexedFile = payload.file
        const files = payload.audio_files || (indexedFile ? [indexedFile] : [])
        setProjectId(proj.id)
        setProject(proj)
        setProjectFiles(files)
        setSourceFile(null)
        setPreset('triton')
        setBusyMessage(`Indexing complete · streaming first ${sliceDuration} s native ${(indexedFile.sample_rate / 1000).toFixed(1)} kHz slice…`)

        // 1. Immediately load the first native-rate slice so the spectrogram is live right away
        const firstDur = Math.min(sliceDuration, indexedFile.duration_sec)
        const sliceResp = await fetch(
          `/api/projects/${proj.id}/files/${indexedFile.id}/slice?start_sec=0&duration_sec=${firstDur.toFixed(4)}`,
        )
        if (!sliceResp.ok) throw new Error('Could not load initial native-rate slice')
        const parsed = parseWav(await sliceResp.arrayBuffer())
        setActiveFileId(indexedFile.id)
        setSliceInfo({ fileId: indexedFile.id, startSec: 0, durationSec: firstDur })
        adoptAudio({ ...parsed, name: indexedFile.filepath, native: true }, { keepLtsa: true })
        setView((current) => ({ ...current, startSec: 0, durationSec: Math.min(firstDur, parsed.durationSec) }))

        // 2. Build the full-file constant-memory LTSA in the background and run detectors on the slice
        setBusyMessage(`Building full ${(indexedFile.duration_sec / 60).toFixed(1)}-min LTSA (${sizeMb} MB)…`)
        const ltsaResp = await fetch(`/api/projects/${proj.id}/ltsa`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            time_bin_sec: settings.tave,
            freq_bin_hz: settings.dfreq,
            max_freq_hz: Math.min(indexedFile.sample_rate / 2, 96000),
          }),
        })
        if (ltsaResp.ok) {
          const { job_id: jobId } = await ltsaResp.json()
          for (let attempt = 0; attempt < 600; attempt += 1) {
            const job = await fetch(`/api/projects/${proj.id}/ltsa/${jobId}`).then((r) => r.json())
            if (job.status === 'completed') {
              const rows = job.ltsa_db || []
              const bins = rows.length
              const columns = rows[0]?.length || 0
              const flat = new Float32Array(bins * columns)
              rows.forEach((row, rIdx) => {
                row.forEach((val, cIdx) => {
                  flat[cIdx * bins + rIdx] = val
                })
              })
              setLtsa({
                db: flat,
                columns,
                bins,
                freqs: Float32Array.from(job.freqs || []),
                times: Float32Array.from(job.times || []),
                taveSec: job.time_bin_sec ?? settings.tave,
                dfreqHz: job.freq_bin_hz ?? settings.dfreq,
                minDb: -120,
                maxDb: -20,
                totalDurationSec: job.total_duration_sec,
                fileMap: job.file_map || [],
              })
              setLtsaMessage(`LTSA ready · ${job.total_duration_sec?.toFixed(0)} s`)
              break
            }
            if (job.status === 'failed') break
            setBusyMessage(`Building LTSA · ${Math.round((job.progress || 0) * 100)}%…`)
            await new Promise((resolve) => setTimeout(resolve, 600))
          }
        }
        setBusyMessage('')
        await runDetectors({ projectId: proj.id, fileId: indexedFile.id, durationSec: parsed.durationSec })
        setStatus(
          `${indexedFile.filepath} (${sizeMb} MB · ${(indexedFile.sample_rate / 1000).toFixed(1)} kHz · ${(indexedFile.duration_sec / 60).toFixed(1)} min) · click LTSA anywhere to jump`,
        )
      } catch (error) {
        setStatus(`Large-file load failed: ${error.message}`)
      } finally {
        setBusyMessage('')
      }
      return
    }
    try {
      setBusyMessage(`Decoding ${file.name} at native sample rate…`)
      setStatus(`Decoding ${file.name} locally for display…`)
      const decoded = await decodeAudioFile(file)
      setSourceFile(file)
      setProjectId(null)
      setProject(null)
      setActiveFileId(null)
      setSliceInfo(null)
      adoptAudio(decoded)
      setBusyMessage('')
      await runDetectors({ projectId: null, fileId: null, durationSec: decoded.durationSec, file })
    } catch (error) {
      setStatus(`Could not decode file: ${error.message}`)
    } finally {
      setBusyMessage('')
    }
  }, [adoptAudio, runDetectors, settings.sensitivity, settings.tave, settings.dfreq, sliceDuration])

  const loadDemo = useCallback(async (presetKey) => {
    const config = SPECIES_PRESETS[presetKey]
    if (!config) return
    try {
      setStatus(`Loading ${config.label} demo…`)
      if (STATIC_DEMO) {
        const [wavResp, jsonResp] = await Promise.all([
          fetch(`${BASE_URL}demo/${presetKey}.wav`),
          fetch(`${BASE_URL}demo/${presetKey}.json`),
        ])
        if (!wavResp.ok || !jsonResp.ok) throw new Error('static demo assets unavailable')
        const [wavBuf, bundle] = await Promise.all([wavResp.arrayBuffer(), jsonResp.json()])
        const parsed = parseWav(wavBuf)
        const name = bundle.filename || `${config.demo}_${config.label.replace(/\s+/g, '_')}.wav`
        setSourceFile(null)
        setProjectId(null)
        setProject(null)
        setActiveFileId(null)
        setSliceInfo(null)
        adoptAudio({ ...parsed, name, native: true })
        setSpec({ highFreq: Math.min(config.highFreq, parsed.sampleRate / 2), fftSize: config.fftSize, cmap: config.cmap })
        setView((current) => ({ ...current, highFreq: Math.min(config.highFreq, parsed.sampleRate / 2), lowFreq: config.lowFreq }))
        if (bundle.analysis) {
          setAnalysis(bundle.analysis)
          const hasBearing = (bundle.analysis.clicks_analysis?.clicks || []).some(
            (click) => click.bearing_deg != null,
          )
          setBearingMode(hasBearing ? 'tdoa' : 'amplitude')
        }
        if (bundle.forensics) {
          setForensics(hydrateForensicsPayload(bundle.forensics, 0))
        }
        if (bundle.indices) {
          setIndices({ ...bundle.indices, mode: 'static-demo' })
        }
        if (bundle.ltsa) {
          setLtsa(hydrateLtsaPayload(bundle.ltsa, 0.5, 200))
          setLtsaMessage(`Precomputed Python LTSA · ${(bundle.ltsa.total_duration_sec || parsed.durationSec).toFixed(1)} s`)
        }
        setStatus(
          `Precomputed Python demo · ${bundle.analysis?.clicks_analysis?.click_count ?? 0} clicks · `
          + `${bundle.analysis?.whistles_analysis?.whistle_count ?? 0} whistles`,
        )
        return
      }
      const response = await fetch(`/api/demo/wav?preset=${encodeURIComponent(config.demo)}`)
      if (!response.ok) throw new Error('demo endpoint unavailable')
      const blob = await response.blob()
      const name = `${config.demo}_${config.label.replace(/\s+/g, '_')}.wav`
      const file = new File([blob], name, { type: 'audio/wav' })
      const decoded = await decodeAudioFile(file)
      setSourceFile(file)
      setProjectId(null)
      setProject(null)
      setActiveFileId(null)
      setSliceInfo(null)
      adoptAudio(decoded)
      setSpec({ highFreq: Math.min(config.highFreq, decoded.sampleRate / 2), fftSize: config.fftSize, cmap: config.cmap })
      setView((current) => ({ ...current, highFreq: Math.min(config.highFreq, decoded.sampleRate / 2), lowFreq: config.lowFreq }))
      setPreset('raven')
      await runDetectors({ projectId: null, fileId: null, durationSec: decoded.durationSec, file })
    } catch (error) {
      setStatus(`Demo load failed: ${error.message}`)
    }
  }, [adoptAudio, setSpec, runDetectors])

  // --- Selections (measured by the backend) --------------------------------

  const createSelection = useCallback(async (box) => {
    if (!samples || !audio) return
    const nyquist = audio.sampleRate / 2
    const rawBegin = Math.min(box.beginTime, box.endTime)
    const rawEnd = Math.max(box.beginTime, box.endTime)
    const beginTime = Math.max(0, Math.min(audio.durationSec, rawBegin))
    const endTime = Math.max(
      Math.min(audio.durationSec, beginTime + 0.002),
      Math.min(audio.durationSec, rawEnd),
    )
    const lowFreq = Math.max(0, Math.min(nyquist, Math.min(box.lowFreq, box.highFreq)))
    const highFreq = Math.max(lowFreq, Math.min(nyquist, Math.max(box.lowFreq, box.highFreq)))
    const durationSec = Math.max(0.002, endTime - beginTime)
    const selection = newSelection({
      beginTime,
      endTime,
      lowFreq,
      highFreq,
      deltaTime: durationSec,
      deltaFreq: highFreq - lowFreq,
    })
    setSelections((current) => [...current, selection])
    setActiveSelection(selections.length)

    if (STATIC_DEMO) {
      return
    }

    let measurement = null
    try {
      if (projectId && activeFileId) {
        const offset = sliceInfo?.startSec || 0
        const response = await fetch(`/api/projects/${projectId}/measure`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            file_id: activeFileId,
            start_sec: offset + beginTime,
            end_sec: offset + endTime,
            min_hz: lowFreq,
            max_hz: highFreq,
          }),
        })
        const payload = await response.json()
        if (response.ok) measurement = payload
      } else {
        const start = Math.max(0, Math.floor(beginTime * audio.sampleRate))
        const end = Math.min(samples.length, Math.ceil(endTime * audio.sampleRate))
        const clip = samples.slice(start, end)
        const form = new FormData()
        form.append('file', encodeWavMono(clip, audio.sampleRate), 'selection.wav')
        form.append('min_hz', String(lowFreq))
        form.append('max_hz', String(highFreq))
        const response = await fetch('/api/measure/wav', { method: 'POST', body: form })
        const payload = await response.json()
        if (response.ok) measurement = payload
      }
    } catch {
      measurement = null
    }
    if (measurement) {
      setSelections((current) => current.map((item) => item.id === selection.id
        ? {
          ...item,
          peakFreq: measurement.peak_freq_hz,
          peakPower: measurement.peak_power_db,
          snr: measurement.snr_db,
        }
        : item))
    }

    if (projectId && activeFileId) {
      const offset = sliceInfo?.startSec || 0
      fetch(`/api/projects/${projectId}/annotations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          file_id: activeFileId,
          start_sec: offset + beginTime,
          end_sec: offset + endTime,
          min_hz: lowFreq,
          max_hz: highFreq,
          label: 'unlabelled',
          confidence: null,
          source: 'human',
          verified_status: 'pending',
        }),
      }).then((response) => response.ok ? response.json() : null)
        .then((payload) => {
          if (!payload?.annotation) return
          setSelections((current) => current.map((item) => item.id === selection.id
            ? { ...item, annotationId: payload.annotation.id }
            : item))
          setAnnotations((current) => [...current, payload.annotation])
        })
        .catch(() => {})
    }
  }, [samples, audio, projectId, activeFileId, sliceInfo, selections.length])

  const focusSelection = useCallback((index) => {
    setActiveSelection(index)
    const selection = selections[index]
    if (!selection) return
    setView((current) => {
      const visible = selection.beginTime >= current.startSec
        && selection.endTime <= current.startSec + current.durationSec
      if (visible) return current
      const span = Math.max(current.durationSec, (selection.endTime - selection.beginTime) * 2.5)
      return {
        ...current,
        startSec: Math.max(0, selection.beginTime - span * 0.25),
        durationSec: span,
      }
    })
  }, [selections])

  const removeSelection = useCallback((index) => {
    const selection = selections[index]
    setSelections((current) => current.filter((_, position) => position !== index))
    setActiveSelection(-1)
    if (selection?.annotationId && projectId) {
      fetch(`/api/projects/${projectId}/annotations/${selection.annotationId}`, { method: 'DELETE' }).catch(() => {})
      setAnnotations((current) => current.filter((item) => item.id !== selection.annotationId))
    }
  }, [selections, projectId])

  const relabelSelection = useCallback((index, label) => {
    setSelections((current) => current.map((item, position) => position === index
      ? { ...item, label, status: 'relabeled' }
      : item))
    const selection = selections[index]
    if (selection?.annotationId && projectId) {
      fetch(`/api/projects/${projectId}/annotations/${selection.annotationId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ label, verified_status: 'relabeled' }),
      }).catch(() => {})
    }
  }, [selections, projectId])

  const setSelectionStatus = useCallback((index, nextStatus) => {
    setSelections((current) => current.map((item, position) => position === index
      ? { ...item, status: nextStatus }
      : item))
    const selection = selections[index]
    if (selection?.annotationId && projectId) {
      fetch(`/api/projects/${projectId}/annotations/${selection.annotationId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verified_status: nextStatus,
          label: selection.label || undefined,
        }),
      }).then((response) => response.ok ? response.json() : null)
        .then((payload) => {
          if (!payload?.annotation) return
          setAnnotations((current) => current.map((item) => item.id === payload.annotation.id
            ? payload.annotation
            : item))
        })
        .catch(() => {})
    }
  }, [selections, projectId])

  const setAnnotationStatus = useCallback((annotation, nextStatus) => {
    if (!projectId) return
    fetch(`/api/projects/${projectId}/annotations/${annotation.id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ verified_status: nextStatus }),
    }).then((response) => response.ok ? response.json() : null)
      .then((payload) => {
        if (!payload?.annotation) return
        setAnnotations((current) => current.map((item) => item.id === payload.annotation.id
          ? payload.annotation
          : item))
      })
      .catch(() => {})
  }, [projectId])

  const focusAnnotation = useCallback((annotation) => {
    if (annotation.file_id) setActiveFileId(annotation.file_id)
    const span = Math.max(0.5, annotation.end_sec - annotation.start_sec)
    setView((current) => ({
      ...current,
      startSec: Math.max(0, annotation.start_sec - span * 0.5),
      durationSec: Math.max(span * 3, 1),
      lowFreq: Math.max(0, annotation.min_hz * 0.6),
      highFreq: Math.max(annotation.max_hz * 1.4, 2000),
    }))
  }, [])

  // --- Playback ------------------------------------------------------------

  const playSelection = useCallback((index) => {
    const selection = selections[index]
    if (!selection || !engineRef.current) return
    focusSelection(index)
    engineRef.current.play({
      startSec: selection.beginTime,
      endSec: selection.endTime,
      rate: playRate,
      loop: loopSelection,
      band: filterToBox ? { lowHz: selection.lowFreq, highHz: selection.highFreq } : null,
    })
    setPlaying(true)
  }, [selections, focusSelection, playRate, loopSelection, filterToBox])

  const seekTo = useCallback((timeSec) => {
    setPlayhead(timeSec)
    if (engineRef.current && audio) {
      engineRef.current.stop()
      engineRef.current.play({ startSec: timeSec, rate: playRate, loop: false })
      setPlaying(true)
    }
  }, [audio, playRate])

  const togglePlay = useCallback(() => {
    if (!audio || !engineRef.current) return
    if (playing) {
      engineRef.current.stop()
      setPlaying(false)
      return
    }
    const selection = selections[activeSelection]
    const start = playhead && playhead < audio.durationSec ? playhead : (selection?.beginTime ?? view.startSec)
    engineRef.current.play({
      startSec: start,
      endSec: selection ? selection.endTime : null,
      rate: playRate,
      loop: loopSelection && Boolean(selection),
      band: filterToBox && selection ? { lowHz: selection.lowFreq, highHz: selection.highFreq } : null,
    })
    setPlaying(true)
  }, [audio, playing, playhead, selections, activeSelection, view.startSec, playRate, loopSelection, filterToBox])

  useEffect(() => {
    const engine = engineRef.current
    if (!engine) return
    engine.onTime = (time) => {
      setPlayhead(time)
      setView((current) => {
        if (time >= current.startSec && time <= current.startSec + current.durationSec) return current
        return { ...current, startSec: Math.max(0, time - current.durationSec * 0.15) }
      })
    }
    engine.onEnded = () => setPlaying(false)
    return () => {
      engine.onTime = null
    }
  }, [])

  useEffect(() => {
    if (engineRef.current) engineRef.current.setGain(gain)
  }, [gain])

  const setGain = useCallback((value) => setGainState(value), [])

  // --- Zoom ----------------------------------------------------------------

  const zoomX = useCallback((factor) => {
    setView((current) => {
      const durationSec = Math.min(600, Math.max(0.05, current.durationSec * factor))
      const center = current.startSec + current.durationSec / 2
      return {
        ...current,
        durationSec,
        startSec: Math.max(0, center - durationSec / 2),
      }
    })
  }, [])

  const zoomY = useCallback((factor) => {
    setView((current) => {
      const highFreq = Math.min(audio ? audio.sampleRate / 2 : 250000, Math.max(200, current.highFreq * factor))
      return { ...current, highFreq }
    })
  }, [audio])

  const zoomSelection = useCallback(() => {
    const selection = selections[activeSelection]
    if (!selection) return
    const maxHz = audio ? audio.sampleRate / 2 : 250000
    setView((current) => ({
      ...current,
      startSec: Math.max(0, selection.beginTime - (selection.endTime - selection.beginTime) * 0.3),
      durationSec: Math.max(0.05, (selection.endTime - selection.beginTime) * 1.6),
      lowFreq: Math.max(0, selection.lowFreq - (selection.highFreq - selection.lowFreq) * 0.4),
      highFreq: Math.min(maxHz, selection.highFreq + (selection.highFreq - selection.lowFreq) * 0.4),
    }))
  }, [selections, activeSelection, audio])

  const zoomFull = useCallback(() => {
    if (!audio) return
    setView({ startSec: 0, durationSec: Math.min(600, audio.durationSec), lowFreq: 0, highFreq: audio.sampleRate / 2 })
  }, [audio])

  const onSpectrogramZoom = useCallback(({ factor, anchorTime, anchorFreq, zoomFreq }) => {
    const maxHz = audio ? audio.sampleRate / 2 : 250000
    setView((current) => {
      const durationSec = Math.min(600, Math.max(0.04, current.durationSec * factor))
      const ratio = (anchorTime - current.startSec) / Math.max(1e-9, current.durationSec)
      const next = {
        ...current,
        durationSec,
        startSec: Math.max(0, anchorTime - ratio * durationSec),
      }
      if (zoomFreq) {
        const span = Math.min(maxHz, Math.max(100, (current.highFreq - current.lowFreq) * factor))
        const freqRatio = (anchorFreq - current.lowFreq) / Math.max(1e-9, current.highFreq - current.lowFreq)
        next.lowFreq = Math.max(0, Math.min(maxHz - span, anchorFreq - freqRatio * span))
        next.highFreq = Math.min(maxHz, next.lowFreq + span)
      }
      return next
    })
  }, [audio])

  const logSpecies = useCallback((label) => {
    setLoggerEntries((current) => [
      ...current,
      { id: `${Date.now()}-${label}`, label, time: cursor?.timeSec ?? view.startSec },
    ])
  }, [cursor, view.startSec])

  // --- Praat forensics (Python parselmouth) -------------------------------

  const runForensics = useCallback(async () => {
    if (STATIC_DEMO) {
      setStatus(`Showing precomputed Python Praat forensics (${LOCAL_ONLY_TIP}).`)
      return
    }
    const selection = selections[activeSelection]
    const begin = selection?.beginTime ?? view.startSec
    const end = selection?.endTime ?? view.startSec + view.durationSec
    if (end - begin < 0.05) return
    setForensicsBusy(true)
    setForensicsJobId(null)
    try {
      let payload
      if (projectId && activeFileId) {
        const offset = sliceInfo?.startSec || 0
        const response = await fetch(`/api/projects/${projectId}/files/${activeFileId}/forensics`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            start_sec: offset + begin,
            duration_sec: Math.min(30, end - begin),
            taxon_id: 'universal',
          }),
        })
        payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Praat analysis failed')
        setForensicsJobId(payload.job_id)
      } else if (audio) {
        const start = Math.max(0, Math.floor(begin * audio.sampleRate))
        const stop = Math.min(samples.length, Math.ceil(end * audio.sampleRate))
        const form = new FormData()
        form.append('file', encodeWavMono(samples.slice(start, stop), audio.sampleRate), 'forensics.wav')
        form.append('taxon_id', 'universal')
        const response = await fetch('/api/analyze/forensics', { method: 'POST', body: form })
        payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Praat analysis failed')
        setForensicsJobId(payload.job_id)
      }
      const summary = payload?.praat?.summary || payload?.summary
      if (!summary) throw new Error('Praat response did not include a summary')
      const pitchTimes = payload?.praat?.contours?.pitch?.times || []
      const pitchHz = payload?.praat?.contours?.pitch?.hz || []
      setForensics({
        f0: summary.avg_pitch_hz,
        jitterPct: summary.jitter_local_pct ?? null,
        shimmerPct: summary.shimmer_local_pct ?? null,
        hnrDb: summary.avg_hnr_db,
        formants: [summary.avg_f1_hz, summary.avg_f2_hz, summary.avg_f3_hz],
        voicedFrames: summary.voiced_percentage,
        pitchTrack: pitchTimes
          .map((time, index) => ({ timeSec: begin + time, f0: pitchHz[index] }))
          .filter((point) => point.f0 != null && Number.isFinite(point.f0)),
        source: 'praat-parselmouth',
      })
      setOverlays((current) => ({ ...current, pitch: true }))
    } catch (error) {
      setStatus(`Praat analysis failed: ${error.message}`)
      setForensics(null)
    } finally {
      setForensicsBusy(false)
    }
  }, [selections, activeSelection, view, projectId, activeFileId, sliceInfo, audio, samples])

  // --- Projects ------------------------------------------------------------

  const refreshProjects = useCallback(async () => {
    if (STATIC_DEMO) {
      setProjects([])
      return
    }
    try {
      const response = await fetch('/api/projects')
      const payload = await response.json()
      setProjects(payload.projects || [])
    } catch {
      setProjects([])
    }
  }, [])

  useEffect(() => {
    if (STATIC_DEMO) {
      loadDemo('dolphin')
      return
    }
    refreshProjects()
  }, [refreshProjects]) // eslint-disable-line react-hooks/exhaustive-deps

  const loadProjectDetail = useCallback(async (id) => {
    const detail = await fetch(`/api/projects/${id}`).then((response) => response.json())
    setProjectFiles(detail.audio_files || [])
    setAnnotations(await fetch(`/api/projects/${id}/annotations`)
      .then((response) => response.json()).then((payload) => payload.annotations || []))
    return detail
  }, [])

  const openProject = useCallback(async (rootDir, name) => {
    try {
      setBusyMessage(`Indexing deployment folder ${rootDir}…`)
      setStatus('Indexing deployment…')
      const response = await fetch('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: name || rootDir.split(/[\\/]/).filter(Boolean).slice(-1)[0] || 'Deployment',
          root_dir: rootDir,
          hydrophone_sensitivity_db: settings.sensitivity,
          species_preset: 'marine_cetacean',
        }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Could not open project')
      setProjectId(payload.project.id)
      setProject(payload.project)
      setPreset('triton')
      await refreshProjects()
      setStatus(`Project ${payload.project.name} opened; indexing audio in place…`)
      for (let attempt = 0; attempt < 40; attempt += 1) {
        const detail = await loadProjectDetail(payload.project.id)
        const count = detail?.audio_files?.length || 0
        if (count > 0) {
          setStatus(`Indexed ${count} audio file${count === 1 ? '' : 's'} in ${payload.project.name} · click Build LTSA or select a file`)
          break
        }
        await new Promise((resolve) => setTimeout(resolve, 500))
      }
    } catch (error) {
      setStatus(`Project open failed: ${error.message}`)
    } finally {
      setBusyMessage('')
    }
  }, [settings.sensitivity, refreshProjects, loadProjectDetail])

  const openDemoProject = useCallback(async () => {
    setProjectId(null)
    setProject(null)
    setProjectFiles([])
    setAnnotations([])
    setActiveFileId(null)
    setSliceInfo(null)
    await loadDemo('dolphin')
  }, [loadDemo])

  const fetchSlice = useCallback(async (fileId, startSec, durationSec) => {
    if (!projectId) return
    setBusyMessage(`Streaming ${durationSec.toFixed(1)} s native-rate slice at ${startSec.toFixed(1)} s…`)
    try {
      const response = await fetch(
        `/api/projects/${projectId}/files/${fileId}/slice?start_sec=${startSec.toFixed(4)}&duration_sec=${durationSec.toFixed(4)}`,
      )
      if (!response.ok) throw new Error('Slice request failed')
      const parsed = parseWav(await response.arrayBuffer())
      const filename = projectFiles.find((file) => file.id === fileId)?.filepath || 'Slice'
      setActiveFileId(fileId)
      setSourceFile(null)
      setSliceInfo({ fileId, startSec, durationSec })
      adoptAudio({ ...parsed, name: filename, native: true }, { keepLtsa: true })
      setView((current) => ({ ...current, startSec: 0, durationSec: Math.min(durationSec, parsed.durationSec) }))
      setBusyMessage('')
      await runDetectors({ projectId, fileId, durationSec: parsed.durationSec })
    } finally {
      setBusyMessage('')
    }
  }, [projectId, projectFiles, adoptAudio, runDetectors])

  const rebuildLtsa = useCallback(async () => {
    if (STATIC_DEMO) {
      setLtsaMessage('Showing precomputed Python LTSA (GitHub Pages Static Demo)')
      return
    }
    if (projectId) {
      try {
        setLtsaBusy(true)
        setLtsaMessage('Queued deployment LTSA…')
        const response = await fetch(`/api/projects/${projectId}/ltsa`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            time_bin_sec: settings.tave,
            freq_bin_hz: settings.dfreq,
            max_freq_hz: view.highFreq,
          }),
        })
        const payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'LTSA job failed')
        const jobId = payload.job_id
        for (let attempt = 0; attempt < 600; attempt += 1) {
          const job = await fetch(`/api/projects/${projectId}/ltsa/${jobId}`).then((result) => result.json())
          if (job.status === 'completed') {
            const rows = job.ltsa_db || []
            const bins = rows.length
            const columns = rows[0]?.length || 0
            const flat = new Float32Array(bins * columns)
            rows.forEach((row, rowIndex) => {
              row.forEach((value, columnIndex) => {
                flat[columnIndex * bins + rowIndex] = value
              })
            })
            setLtsa({
              db: flat,
              columns,
              bins,
              freqs: Float32Array.from(job.freqs || []),
              times: Float32Array.from(job.times || []),
              taveSec: job.time_bin_sec ?? settings.tave,
              dfreqHz: job.freq_bin_hz ?? settings.dfreq,
              minDb: -120,
              maxDb: -20,
              totalDurationSec: job.total_duration_sec,
              fileMap: job.file_map || [],
            })
            setLtsaMessage(`LTSA ready · ${job.total_duration_sec?.toFixed(0)} s deployment`)
            break
          }
          if (job.status === 'failed') throw new Error(job.message || 'LTSA failed')
          setLtsaMessage(`LTSA ${Math.round((job.progress || 0) * 100)}% · ${job.message || ''}`)
          await new Promise((resolve) => setTimeout(resolve, 700))
        }
      } catch (error) {
        setLtsaMessage(`LTSA failed: ${error.message}`)
      } finally {
        setLtsaBusy(false)
      }
      return
    }
    if (!sourceFile) return
    setLtsaBusy(true)
    setLtsaMessage('Building single-file LTSA on the backend…')
    try {
      const form = new FormData()
      form.append('files', sourceFile)
      // Short single-file LTSAs still get enough columns to be readable.
      const quickTave = Math.min(settings.tave, Math.max(0.5, (audio?.durationSec || 1) / 20))
      form.append('time_bin_sec', String(quickTave))
      form.append('freq_bin_hz', String(settings.dfreq))
      form.append('max_freq_hz', String(Math.round(view.highFreq)))
      const response = await fetch('/api/ltsa/build', { method: 'POST', body: form })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'LTSA build failed')
      const rows = payload.ltsa_db || []
      const bins = rows.length
      const columns = rows[0]?.length || 0
      const flat = new Float32Array(bins * columns)
      rows.forEach((row, rowIndex) => {
        row.forEach((value, columnIndex) => {
          flat[columnIndex * bins + rowIndex] = value
        })
      })
      setSettings((current) => ({ ...current, tave: quickTave }))
      setLtsa({
        db: flat,
        columns,
        bins,
        freqs: Float32Array.from(payload.freqs || []),
        times: Float32Array.from(payload.times || []),
        taveSec: payload.time_bin_sec ?? quickTave,
        dfreqHz: payload.freq_bin_hz ?? settings.dfreq,
        minDb: -120,
        maxDb: -20,
        totalDurationSec: payload.total_duration_sec,
        fileMap: [],
      })
      setLtsaMessage(`LTSA ready · ${(payload.total_duration_sec || 0).toFixed(1)} s`)
    } catch (error) {
      setLtsaMessage(`LTSA failed: ${error.message}`)
    } finally {
      setLtsaBusy(false)
    }
  }, [projectId, settings.tave, settings.dfreq, view.highFreq, sourceFile])

  const pickLtsa = useCallback((timeSec) => {
    if (ltsa?.fileMap?.length && projectId) {
      const file = ltsa.fileMap.find((item) => timeSec >= item.global_start && timeSec < item.global_end)
      if (file) {
        const localStart = Math.max(0, timeSec - file.global_start)
        fetchSlice(file.file_id, localStart, Math.min(sliceDuration, file.local_end - localStart))
          .catch((error) => setStatus(`Slice failed: ${error.message}`))
        return
      }
    }
    setView((current) => ({ ...current, startSec: Math.max(0, timeSec - sliceDuration / 2), durationSec: sliceDuration }))
  }, [ltsa, projectId, fetchSlice, sliceDuration])

  const retrain = useCallback(async () => {
    if (STATIC_DEMO) {
      setStatus(`Active learning retrain requires a local Python backend (${LOCAL_ONLY_TIP}).`)
      return
    }
    if (!projectId) return
    setTrainingBusy(true)
    try {
      const response = await fetch(`/api/projects/${projectId}/active-learning/retrain`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          seed: settings.seed,
          val_ratio: 0.2,
          test_ratio: 0.2,
          backbone: settings.backbone,
          mode: settings.retrainMode,
          epochs: settings.epochs,
        }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Retrain failed')
      setTraining(payload)
      setStatus(
        `Round ${payload.round} (${payload.mode}) · macro-F1 ${payload.metrics?.macro_f1?.toFixed(3) ?? '—'}`,
      )
    } catch (error) {
      setStatus(`Retrain failed: ${error.message}`)
    } finally {
      setTrainingBusy(false)
    }
  }, [projectId, settings.seed, settings.backbone, settings.retrainMode, settings.epochs])

  // --- Video ---------------------------------------------------------------

  const attachVideo = useCallback(async (file) => {
    if (!file || !projectId) return
    const form = new FormData()
    form.append('file', file)
    form.append('video_offset_sec', String(videoOffset))
    try {
      const response = await fetch(`/api/projects/${projectId}/video`, { method: 'POST', body: form })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Video attach failed')
      setVideo({ url: `${payload.video_url}?v=${Date.now()}`, tracks: [] })
      setStatus(`Video attached with ${videoOffset.toFixed(1)} s offset.`)
    } catch (error) {
      setStatus(`Video attach failed: ${error.message}`)
    }
  }, [projectId, videoOffset])

  useEffect(() => {
    const element = videoRef.current
    if (!element || !video.url) return
    const target = Math.max(0, (cursor?.timeSec ?? playhead ?? 0) - videoOffset)
    if (Number.isFinite(target) && Math.abs(element.currentTime - target) > 0.08) {
      element.currentTime = Math.min(target, element.duration || target)
    }
  }, [cursor, playhead, video.url, videoOffset])

  // --- Keyboard ------------------------------------------------------------

  useEffect(() => {
    const handler = (event) => {
      const target = event.target
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return
      if (event.code === 'Space') {
        event.preventDefault()
        togglePlay()
      } else if (event.key === 'a' && projectId && activeSelection >= 0) {
        setSelectionStatus(activeSelection, 'accepted')
      } else if (event.key === 'r' && projectId && activeSelection >= 0) {
        setSelectionStatus(activeSelection, 'rejected')
      } else if (event.key === 'e' && projectId && activeSelection >= 0) {
        const label = window.prompt('Relabel selection', selections[activeSelection]?.label || '')
        if (label) relabelSelection(activeSelection, label)
      } else if (event.key === '?') {
        event.preventDefault()
        setHelpOpen(true)
      } else if (event.key === 'z') {
        zoomSelection()
      } else if (event.key === 'f') {
        zoomFull()
      } else if (event.key === 'ArrowRight') {
        setView((current) => ({ ...current, startSec: current.startSec + current.durationSec * 0.2 }))
      } else if (event.key === 'ArrowLeft') {
        setView((current) => ({ ...current, startSec: Math.max(0, current.startSec - current.durationSec * 0.2) }))
      } else if (event.key === 'Delete' && activeSelection >= 0) {
        removeSelection(activeSelection)
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [togglePlay, projectId, activeSelection, setSelectionStatus, selections, relabelSelection, removeSelection, zoomSelection, zoomFull])

  const activePreset = PRESETS.find((item) => item.id === preset) || PRESETS[0]

  const analysisExportUrl = useCallback((kind) => {
    if (!analysisJobId) return null
    if (analysisKind === 'dolphin') return `/api/dolphin/jobs/${analysisJobId}/${kind}`
    return `/api/project-analyses/${analysisJobId}/${kind}`
  }, [analysisJobId, analysisKind])

  const copyBibtex = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(PROJECT_BIBTEX)
      setBibtexCopied(true)
      window.setTimeout(() => setBibtexCopied(false), 2000)
    } catch {
      setStatus('Copy failed. Open docs/REFERENCES.bib instead.')
    }
  }, [])

  const resetDisplay = useCallback(() => {
    setSpec({ brightness: 0, contrast: 1, floorDb: -110, ceilingDb: -20 })
    setView((current) => ({
      ...current, lowFreq: 0, highFreq: audio ? audio.sampleRate / 2 : current.highFreq,
    }))
  }, [setSpec, audio])

  const loadSummary = useCallback(async (id = projectId) => {
    if (!id) {
      setSummary(null)
      return null
    }
    setSummaryBusy(true)
    try {
      const response = await fetch(`/api/projects/${id}/summary`)
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Summary failed')
      setSummary(payload)
      return payload
    } catch (error) {
      setSummary(null)
      setStatus(`Deployment summary failed: ${error.message}`)
      return null
    } finally {
      setSummaryBusy(false)
    }
  }, [projectId])

  useEffect(() => {
    if (projectId && projectFiles.length > 0) loadSummary(projectId)
    else setSummary(null)
  }, [projectId, projectFiles.length, loadSummary])

  const importAnnotations = useCallback(async (kind, file) => {
    if (!file) return
    const form = new FormData()
    form.append('file', file)
    const url = projectId
      ? `/api/projects/${projectId}/import/${kind}`
      : `/api/import/${kind}`
    if (projectId && activeFileId) form.append('file_id', activeFileId)
    try {
      const response = await fetch(url, { method: 'POST', body: form })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Import failed')
      const imported = payload.annotations || []
      const offset = projectId ? (sliceInfo?.startSec || 0) : 0
      const limit = audio?.durationSec ?? Infinity
      const mapped = imported
        .map((item) => {
          const begin = Math.max(0, item.start_sec - offset)
          const end = Math.min(limit, item.end_sec - offset)
          if (!(end > begin)) return null
          const lowFreq = Math.max(0, item.min_hz || 0)
          const highFreq = item.max_hz || (audio ? audio.sampleRate / 2 : 0)
          return newSelection({
            beginTime: begin,
            endTime: end,
            lowFreq,
            highFreq: Math.max(highFreq, lowFreq + 1),
            deltaTime: end - begin,
            deltaFreq: Math.max(0, highFreq - lowFreq),
            label: item.label || 'unlabelled',
            status: item.status || 'pending',
            source: 'human',
            annotationId: item.id || null,
          })
        })
        .filter(Boolean)
      if (mapped.length) {
        setSelections((current) => [...current, ...mapped])
        setActiveSelection((current) => (current < 0 ? 0 : current))
      }
      if (projectId && imported.length) {
        setAnnotations((current) => {
          const known = new Set(current.map((item) => item.id))
          return [...current, ...imported.filter((item) => item.id && !known.has(item.id))]
        })
      }
      setStatus(
        `Imported ${payload.count ?? mapped.length} ${kind === 'raven' ? 'Raven' : 'Praat'} annotations`
        + (payload.skipped ? ` · ${payload.skipped} skipped` : ''),
      )
    } catch (error) {
      setStatus(`Annotation import failed: ${error.message}`)
    }
  }, [projectId, activeFileId, sliceInfo, audio])

  const runIndices = useCallback(async () => {
    if (STATIC_DEMO) {
      setStatus(`Showing precomputed Python soundscape indices (${LOCAL_ONLY_TIP}).`)
      return
    }
    setIndicesBusy(true)
    try {
      if (projectId) {
        if (!activeFileId) throw new Error('Load a project file slice first')
        const response = await fetch(`/api/projects/${projectId}/indices`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ file_id: activeFileId, start_sec: 0, duration_sec: 60 }),
        })
        const payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Index job failed')
        setIndices({ ...payload, mode: 'project' })
      } else {
        if (!samples) throw new Error('Load audio first')
        const sr = audio.sampleRate
        const start = Math.max(0, Math.floor(view.startSec * sr))
        const clip = samples.slice(start, start + Math.min(sr * 60, samples.length - start))
        const form = new FormData()
        form.append('file', encodeWavMono(clip, sr), 'indices.wav')
        const response = await fetch('/api/indices', { method: 'POST', body: form })
        const payload = await response.json()
        if (!response.ok) throw new Error(payload.detail || 'Index job failed')
        setIndices({ ...payload, mode: 'quick' })
      }
    } catch (error) {
      setStatus(`Acoustic indices failed: ${error.message}`)
    } finally {
      setIndicesBusy(false)
    }
  }, [projectId, activeFileId, samples, audio, view.startSec])

  const wb = {
    theme, palette, preset, setPreset,
    audio, samples, view, setView, spec, setSpec, settings, setSettings,
    tile, contours, clicks,
    selectedClick,
    setSelectedClick,
    selectClick: (click) => {
      setSelectedClick(click)
      setPlayhead(click.timeSec)
      setView((current) => ({ ...current, startSec: Math.max(0, click.timeSec - current.durationSec / 2) }))
    },
    bearingMode, setBearingMode,
    selections, activeSelection, createSelection, focusSelection, removeSelection,
    relabelSelection, setSelectionStatus, selectionSummary,
    cursor, setCursor, playhead, playing, togglePlay, seekTo, playSelection,
    playRate, setPlayRate, loopSelection, setLoopSelection, gain, setGain,
    filterToBox, setFilterToBox,
    summary, summaryBusy, loadSummary, importAnnotations,
    summaryCsvUrl: projectId ? `/api/projects/${projectId}/summary.csv` : null,
    overlays, setOverlays,
    zoomX, zoomY, zoomSelection, zoomFull, onSpectrogramZoom,
    loggerEntries, logSpecies,
    projectId, project, projects, openProject, openDemoProject, projectFiles,
    annotations, setAnnotationStatus, focusAnnotation,
    training, trainingBusy, retrain,
    ltsa, ltsaBusy, ltsaMessage, rebuildLtsa, pickLtsa, sliceDuration, setSliceDuration,
    forensics, forensicsBusy, forensicsJobId, runForensics,
    analysis, analysisBusy, analysisError, analysisJobId, runDetectors,
    analysisExportUrl,
    indices, indicesBusy, runIndices,
    resetDisplay,
    thesisBundleUrl: projectId
      ? `/api/projects/${projectId}/export/bundle.zip`
      : (analysisJobId
        ? (analysisKind === 'dolphin'
          ? `/api/dolphin/jobs/${analysisJobId}/bundle.zip`
          : `/api/project-analyses/${analysisJobId}/bundle.zip`)
        : null),
    projectExportUrl: (kind) => (projectId ? `/api/projects/${projectId}/export/${kind}` : null),
    moduleEnabled, setModuleEnabled,
    video, videoRef, videoOffset, setVideoOffset, attachVideo,
    aiDetections,
    mainCanvasRef,
    openProjectDialog: () => setProjectDialog({ root: '', name: '' }),
    openDemo: loadDemo,
    loadFile,
    status,
    exportActive: (format) => {
      const canvas = mainCanvasRef.current
      if (!canvas) return
      if (format === 'svg') exportCanvasSvg(canvas, 'biosuite_figure')
      else exportCanvasPng(canvas, 'biosuite_figure', 300)
    },
  }

  return (
    <div className={`wk-root wk-theme-${theme}`} data-preset={preset}>
      <header className="wk-menubar">
        <div className="wk-brand">
          {onBackToOverview && (
            <button
              type="button"
              className="wk-tool"
              onClick={onBackToOverview}
              title="Return to Bioacoustics Suite project overview"
              style={{ marginRight: 6 }}
            >
              ← Back to Project Overview
            </button>
          )}
          <span className="wk-brand-mark" aria-hidden="true">BS</span>
          <span className="wk-brand-name">Bioacoustics Suite</span>
          <span className="wk-brand-version wk-mono">{PROJECT_VERSION}</span>
        </div>
        <nav className="wk-menus" aria-label="Workbench menu bar">
          {MENUS.map((menu) => (
            <div key={menu} className="wk-menu">
              <button
                type="button"
                className={`wk-menu-button ${openMenu === menu ? 'is-open' : ''}`}
                onClick={() => setOpenMenu((current) => current === menu ? null : menu)}
              >
                {menu}
              </button>
              {openMenu === menu && (
                <div className="wk-menu-pop" onMouseLeave={() => setOpenMenu(null)}>
                  {menu === 'File' && (
                    <>
                      <label
                        className="wk-menu-item"
                        title={STATIC_DEMO ? LOCAL_ONLY_TIP : undefined}
                        style={STATIC_DEMO ? { opacity: 0.45, pointerEvents: 'none' } : undefined}
                      >
                        Open audio file…
                        <input type="file" accept=".wav,.flac,.ogg,.mp3" hidden disabled={STATIC_DEMO}
                          onChange={(event) => { loadFile(event.target.files?.[0]); setOpenMenu(null) }} />
                      </label>
                      <button type="button" className="wk-menu-item" onClick={() => { loadDemo('dolphin'); setOpenMenu(null) }}>
                        Quick demo · 96 kHz Dolphin
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { loadDemo('avian'); setOpenMenu(null) }}>
                        Quick demo · Avian Song
                      </button>
                      <div className="wk-menu-sep" />
                      <label
                        className="wk-menu-item"
                        title={STATIC_DEMO ? LOCAL_ONLY_TIP : undefined}
                        style={STATIC_DEMO ? { opacity: 0.45, pointerEvents: 'none' } : undefined}
                      >
                        Import Annotations (Raven .txt)
                        <input type="file" accept=".txt,.tsv" hidden disabled={STATIC_DEMO}
                          onChange={(event) => { importAnnotations('raven', event.target.files?.[0]); setOpenMenu(null) }} />
                      </label>
                      <label
                        className="wk-menu-item"
                        title={STATIC_DEMO ? LOCAL_ONLY_TIP : undefined}
                        style={STATIC_DEMO ? { opacity: 0.45, pointerEvents: 'none' } : undefined}
                      >
                        Import Annotations (Praat .TextGrid)
                        <input type="file" accept=".textgrid,.TextGrid,.txt" hidden disabled={STATIC_DEMO}
                          onChange={(event) => { importAnnotations('textgrid', event.target.files?.[0]); setOpenMenu(null) }} />
                      </label>
                      <div className="wk-menu-sep" />
                      <button
                        type="button"
                        className="wk-menu-item"
                        disabled={selections.length === 0}
                        onClick={() => { exportSelectionsRavenTxt(selections); setOpenMenu(null) }}
                      >
                        Export Raven selection table (.txt)
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => wb.exportActive('png')}>
                        Export figure · 300 DPI PNG
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => wb.exportActive('svg')}>
                        Export figure · SVG
                      </button>
                      {wb.thesisBundleUrl && (
                        <a className="wk-menu-item" href={wb.thesisBundleUrl}>Export Thesis Bundle (.zip)</a>
                      )}
                    </>
                  )}
                  {menu === 'Project' && (
                    <>
                      <button
                        type="button"
                        className="wk-menu-item"
                        disabled={STATIC_DEMO}
                        title={STATIC_DEMO ? LOCAL_ONLY_TIP : undefined}
                        onClick={() => { setProjectDialog({ root: '', name: '' }); setOpenMenu(null) }}
                      >
                        Open / index deployment folder…
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { openDemoProject(); setOpenMenu(null) }}>
                        Single-file quick mode (demo)
                      </button>
                      {projectId && (
                        <>
                          <div className="wk-menu-sep" />
                          <a className="wk-menu-item" href={`/api/projects/${projectId}/export/raven`}>Export project Raven .txt</a>
                          <a className="wk-menu-item" href={`/api/projects/${projectId}/export/textgrid`}>Export project Praat .TextGrid</a>
                          <a className="wk-menu-item" href={`/api/projects/${projectId}/export/csv`}>Export project CSV</a>
                          <a className="wk-menu-item" href={`/api/projects/${projectId}/summary.csv`}>Export deployment activity CSV</a>
                          <a className="wk-menu-item" href={`/api/projects/${projectId}/export/bundle.zip`}>Export Thesis Bundle (.zip)</a>
                        </>
                      )}
                      {projects.length > 0 && <div className="wk-menu-sep" />}
                      {projects.map((item) => (
                        <button key={item.id} type="button" className="wk-menu-item"
                          onClick={() => {
                            setProjectId(item.id)
                            setProject(item)
                            setPreset('triton')
                            setOpenMenu(null)
                            loadProjectDetail(item.id)
                          }}>
                          {item.name}
                        </button>
                      ))}
                    </>
                  )}
                  {menu === 'Deployment' && (
                    <>
                      <button type="button" className="wk-menu-item" onClick={() => { rebuildLtsa(); setOpenMenu(null) }}>
                        Build deployment LTSA
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { setPreset('triton'); setOpenMenu(null) }}>
                        Open LTSA pick-and-zoom
                      </button>
                      <div className="wk-menu-sep" />
                      <span className="wk-menu-note">
                        {projectId ? `${projectFiles.length} indexed files` : 'No deployment open'}
                      </span>
                    </>
                  )}
                  {menu === 'Tools' && (
                    <>
                      <button type="button" className="wk-menu-item" onClick={() => { runForensics(); setOpenMenu(null) }}>
                        Praat forensics on selection (Python)
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { runDetectors(); setOpenMenu(null) }}>
                        Re-run Python detectors
                      </button>
                      <button
                        type="button"
                        className="wk-menu-item"
                        disabled={STATIC_DEMO}
                        title={STATIC_DEMO ? LOCAL_ONLY_TIP : undefined}
                        onClick={() => { retrain(); setOpenMenu(null) }}
                      >
                        Active learning retrain
                      </button>
                    </>
                  )}
                  {menu === 'Parameters' && (
                    <>
                      <button type="button" className="wk-menu-item" onClick={() => { setPreset('raven'); setOpenMenu(null) }}>
                        Raven analysis controls
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { setPreset('triton'); setOpenMenu(null) }}>
                        Triton tave / dfreq controls
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { setPreset('pamguard'); setOpenMenu(null) }}>
                        PAMGuard module chain
                      </button>
                    </>
                  )}
                  {menu === 'Help' && (
                    <>
                      <button type="button" className="wk-menu-item" onClick={() => { setHelpOpen(true); setOpenMenu(null) }}>
                        Keyboard shortcuts…
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { setAboutOpen(true); setOpenMenu(null) }}>
                        About &amp; Citations…
                      </button>
                      <div className="wk-menu-note">Space play · A accept · R reject · E relabel</div>
                      <div className="wk-menu-note">Mouse wheel zooms, Shift+wheel zooms frequency.</div>
                      <div className="wk-menu-note">Shift-drag on the LTSA draws a viewport.</div>
                      <div className="wk-menu-note">Detectors, LTSA, Praat and measurements run in Python.</div>
                    </>
                  )}
                </div>
              )}
            </div>
          ))}
        </nav>
        <div className="wk-menubar-right">
          <ToolButton onClick={() => setTheme((current) => current === 'light' ? 'dark' : 'light')}
            title="Toggle Classic Scientific Light / Dark Studio Pro">
            {theme === 'light' ? 'Dark Studio Pro' : 'Classic Light'}
          </ToolButton>
          <ToolButton onClick={() => wb.exportActive('png')} title="Export the active canvas at 300 DPI">Export Thesis Figure</ToolButton>
        </div>
      </header>

      <div className="wk-presetbar">
        <div className="wk-presets">
          {PRESETS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`wk-preset ${preset === item.id ? 'is-active' : ''}`}
              onClick={() => setPreset(item.id)}
              title={item.hint}
            >
              {item.label}
            </button>
          ))}
        </div>
        <div className="wk-preset-meta wk-mono">
          {STATIC_DEMO ? (
            <span
              className="wk-protocol"
              title="Precomputed Python outputs bundled for GitHub Pages"
              style={{ whiteSpace: 'nowrap' }}
            >
              <span className="wk-led is-ok" /> GitHub Pages Static Demo (Precomputed Python Outputs) · Download Windows .exe or run biosuite serve for full live Python/PyTorch analysis
            </span>
          ) : (
            <>
              <span>{activePreset.hint}</span>
              <span className="wk-protocol">
                <span className="wk-led is-ok" /> Python DSP · native sample rate
              </span>
            </>
          )}
        </div>
      </div>

      <div className="wk-toolbar">
        <label
          className="wk-tool"
          title={STATIC_DEMO ? LOCAL_ONLY_TIP : 'Open a local WAV/FLAC recording'}
          style={STATIC_DEMO ? { opacity: 0.45, cursor: 'not-allowed' } : undefined}
        >
          Open audio
          <input type="file" accept=".wav,.flac,.ogg,.mp3" hidden disabled={STATIC_DEMO}
            onChange={(event) => loadFile(event.target.files?.[0])} />
        </label>
        <ToolButton onClick={() => loadDemo('dolphin')}>96 kHz Dolphin</ToolButton>
        <ToolButton onClick={() => loadDemo('avian')}>Avian Song</ToolButton>
        {selections.length > 0 && (
          <ToolButton onClick={() => exportSelectionsRavenTxt(selections)} title="Export current selections as Raven Pro .txt">
            Export Raven .txt
          </ToolButton>
        )}
        <span className="wk-sep" />
        <Field label="Freq max">
          <NumberField value={Math.round(view.highFreq)} min={200}
            onChange={(value) => setView((current) => ({ ...current, highFreq: value }))} suffix="Hz" width={84} />
        </Field>
        <Field label="Freq min">
          <NumberField value={Math.round(view.lowFreq)} min={0}
            onChange={(value) => setView((current) => ({ ...current, lowFreq: value }))} suffix="Hz" width={84} />
        </Field>
        <Slider label="dB floor" value={spec.floorDb} min={-160} max={-40} step={5}
          onChange={(value) => setSpec({ floorDb: value })} display={`${spec.floorDb}`} />
        <Slider label="dB ceiling" value={spec.ceilingDb} min={-80} max={10} step={2}
          onChange={(value) => setSpec({ ceilingDb: value })} display={`${spec.ceilingDb}`} />
        <span className="wk-grow" />
        <ToolButton
          onClick={() => runDetectors()}
          disabled={analysisBusy || STATIC_DEMO}
          title={STATIC_DEMO ? LOCAL_ONLY_TIP : 'Re-run Python DSP detectors on current recording'}
        >
          {analysisBusy ? 'Detectors running…' : 'Re-run Python detectors'}
        </ToolButton>
        {projectId && <span className="wk-badge wk-badge-deploy">Deployment</span>}
        {!projectId && !STATIC_DEMO && <span className="wk-badge">Single-file quick mode</span>}
        {STATIC_DEMO && <span className="wk-badge">Static Demo</span>}
        <span className="wk-mono wk-status-line">{status}</span>
      </div>

      <main className="wk-main" aria-label="Acoustic analysis workspace">
        {(busyMessage || analysisBusy || ltsaBusy || forensicsBusy || indicesBusy) && (
          <div className="wk-loading-bar" role="status" aria-live="polite">
            <span className="wk-spinner" aria-hidden="true" />
            <span>
              {busyMessage
                || (ltsaBusy && (ltsaMessage || 'Building deployment LTSA…'))
                || (analysisBusy && 'Running Python DSP detectors…')
                || (forensicsBusy && 'Running Praat voice physics…')
                || (indicesBusy && 'Computing acoustic indices…')}
            </span>
          </div>
        )}
        {preset === 'raven' && <RavenWorkspace wb={wb} />}
        {preset === 'triton' && <TritonWorkspace wb={wb} />}
        {preset === 'pamguard' && <PamguardWorkspace wb={wb} />}
        {preset === 'ai' && <AiForensicsWorkspace wb={wb} />}
        {preset === 'full' && <FullStudioWorkspace wb={wb} />}
      </main>

      <footer className="wk-statusbar wk-mono">
        <span>{audio ? `${audio.name} · ${(audio.sampleRate / 1000).toFixed(3)} kHz · ${audio.channels.length} ch` : 'No recording loaded'}</span>
        <span className="wk-grow" />
        <span>{cursor ? `t=${cursor.timeSec.toFixed(3)} s · f=${formatFrequency(cursor.freqHz)}` : 't=— · f=—'}</span>
        <span>{selections.length} selections · {clicks.length} clicks</span>
        <span>{analysis ? 'detectors: Python' : 'detectors: idle'}</span>
        <span>{theme === 'light' ? 'Classic Scientific Light' : 'Dark Studio Pro'}</span>
      </footer>

      {helpOpen && (
        <div className="wk-modal-backdrop" onClick={() => setHelpOpen(false)}>
          <div className="wk-modal wk-shortcuts" onClick={(event) => event.stopPropagation()}>
            <div className="wk-panel-head">
              <span className="wk-panel-title">Keyboard shortcuts</span>
              <button type="button" className="wk-tool" onClick={() => setHelpOpen(false)}>Close</button>
            </div>
            <table className="wk-shortcut-table">
              <tbody>
                {[
                  ['Space', 'Play / stop the current view or selection'],
                  ['A', 'Accept the active APLOSE selection'],
                  ['R', 'Reject the active APLOSE selection'],
                  ['E', 'Relabel the active selection'],
                  ['Z', 'Zoom to the active selection'],
                  ['F', 'Zoom to the full file'],
                  ['← / →', 'Pan back / forward by 20% of the view'],
                  ['?', 'Open this shortcut list'],
                  ['Wheel', 'Zoom time; Shift+wheel zooms frequency'],
                  ['Shift+drag', 'Draw an LTSA viewport'],
                ].map(([key, description]) => (
                  <tr key={key}><td><kbd>{key}</kbd></td><td>{description}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {aboutOpen && (
        <div className="wk-modal-backdrop" onClick={() => setAboutOpen(false)}>
          <div className="wk-modal wk-about" onClick={(event) => event.stopPropagation()}>
            <div className="wk-panel-head">
              <span className="wk-panel-title">About &amp; Citations · Bioacoustics Suite {PROJECT_VERSION}</span>
              <button type="button" className="wk-tool" onClick={() => setAboutOpen(false)}>Close</button>
            </div>
            <div className="wk-inspector-body">
              <p className="wk-note">
                Marine and ultrasonic passive acoustic monitoring workbench by{' '}
                <strong>{PROJECT_AUTHOR}</strong> (<code>Alphalite07</code>,{' '}
                <a href={PROJECT_ORCID} target="_blank" rel="noreferrer">ORCID</a>,{' '}
                <a href={PROJECT_DOI_URL} target="_blank" rel="noreferrer">DOI: {PROJECT_DOI}</a>).
                Released under the {PROJECT_LICENSE} license. Academic references below are
                verified; the full library lives in <code>docs/REFERENCES.bib</code> and the
                citation metadata in <code>CITATION.cff</code>.
              </p>
              <div className="wk-label">Key scientific references</div>
              <ul className="wk-about-refs">
                {KEY_REFERENCES.map((reference) => (
                  <li key={reference.id}>{reference.text}</li>
                ))}
              </ul>
              <div className="wk-modal-actions">
                <a className="wk-tool" href="https://github.com/Alphalite07/Bioacoustics-Suite"
                  target="_blank" rel="noreferrer">Repository</a>
                <a className="wk-tool" href="https://github.com/Alphalite07/Bioacoustics-Suite/blob/main/docs/METHODS.md"
                  target="_blank" rel="noreferrer">Methods</a>
                <ToolButton variant="primary" onClick={copyBibtex}>
                  {bibtexCopied ? 'Copied ✓' : 'Copy BibTeX'}
                </ToolButton>
              </div>
            </div>
          </div>
        </div>
      )}

      {largeFileNotice && (
        <div className="wk-modal-backdrop" onClick={() => setLargeFileNotice(null)}>
          <div className="wk-modal" onClick={(event) => event.stopPropagation()}>
            <div className="wk-panel-head">
              <span className="wk-panel-title">Large recording detected ({largeFileNotice.sizeMb} MB)</span>
              <button type="button" className="wk-tool" onClick={() => setLargeFileNotice(null)}>Close</button>
            </div>
            <div className="wk-inspector-body">
              <p className="wk-note">
                <code>{largeFileNotice.name}</code> ({largeFileNotice.sizeMb} MB) exceeds the 150 MB
                in-browser decoding limit. Open its folder as a <strong>Local Deployment</strong> instead:
                the Python backend indexes it in place with zero file copy, builds a constant-memory LTSA,
                and streams native-rate slices instantly.
              </p>
              <div className="wk-modal-actions">
                <ToolButton onClick={() => setLargeFileNotice(null)}>Cancel</ToolButton>
                <ToolButton
                  variant="primary"
                  onClick={() => {
                    setLargeFileNotice(null)
                    setProjectDialog({ root: '', name: largeFileNotice.name.replace(/\.[^.]+$/, '') })
                  }}
                >
                  Open Deployment Folder…
                </ToolButton>
              </div>
            </div>
          </div>
        </div>
      )}

      {projectDialog && (
        <div className="wk-modal-backdrop" onClick={() => setProjectDialog(null)}>
          <div className="wk-modal" onClick={(event) => event.stopPropagation()}>
            <div className="wk-panel-head"><span className="wk-panel-title">Open local deployment</span></div>
            <div className="wk-inspector-body">
              <p className="wk-note">
                Indexes WAV/FLAC files in place. No audio is copied; SQLite stores paths,
                hashes and native sample rates. Slices are streamed from the backend.
              </p>
              <Field label="Folder path">
                <input className="wk-input" value={projectDialog.root} placeholder="D:\\PAM\\cruise_2026"
                  onChange={(event) => setProjectDialog((current) => ({ ...current, root: event.target.value }))} />
              </Field>
              <Field label="Project name">
                <input className="wk-input" value={projectDialog.name} placeholder="North Sea deployment"
                  onChange={(event) => setProjectDialog((current) => ({ ...current, name: event.target.value }))} />
              </Field>
              <div className="wk-modal-actions">
                <ToolButton onClick={() => setProjectDialog(null)}>Cancel</ToolButton>
                <ToolButton variant="primary" disabled={!projectDialog.root.trim()}
                  onClick={() => {
                    openProject(projectDialog.root.trim(), projectDialog.name.trim())
                    setProjectDialog(null)
                  }}>
                  Index in place
                </ToolButton>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
