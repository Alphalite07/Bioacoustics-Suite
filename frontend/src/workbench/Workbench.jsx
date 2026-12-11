import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  buildLtsa as buildLtsaLocally,
  computeSpectrogram,
  detectClicks,
  extractContours,
  formatFrequency,
  monoFrom,
  parseWav,
  spectrumAt,
} from './dsp'
import { PlaybackEngine, decodeAudioFile, exportCanvasPng, exportCanvasSvg } from './engine'
import { paletteFor } from './Plots'
import { praatForensics } from './praat'
import {
  AiForensicsWorkspace,
  FullStudioWorkspace,
  PamguardWorkspace,
  RavenWorkspace,
  TritonWorkspace,
} from './workspaces'
import { Field, NumberField, Slider, ToolButton } from './panels'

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
  porpoise: { label: 'Porpoise 500 kHz', demo: 'cetacean', highFreq: 250000, lowFreq: 0, fftSize: 512, cmap: 'grayscale' },
  sperm: { label: 'Sperm Whale', demo: 'cetacean', highFreq: 20000, lowFreq: 0, fftSize: 2048, cmap: 'grayscale' },
}

const MENUS = ['File', 'Project', 'Deployment', 'Tools', 'Parameters', 'Help']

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
    ...values,
  }
}

function deriveMeasurements(tile, samples, sampleRate, box) {
  const lowFreq = Math.max(0, box.lowFreq)
  const highFreq = Math.max(lowFreq + 1, box.highFreq)
  const durationSec = Math.max(0.002, box.endTime - box.beginTime)
  const midTime = (box.beginTime + box.endTime) / 2
  const spectrum = spectrumAt(samples, sampleRate, midTime, { fftSize: 2048, maxFreq: highFreq * 1.2 })
  let peakFreq = (lowFreq + highFreq) / 2
  let peakPower = -120
  let noise = -120
  if (spectrum) {
    let best = -Infinity
    let noiseAcc = 0
    let noiseCount = 0
    spectrum.freqs.forEach((freq, index) => {
      const power = spectrum.power[index]
      if (freq >= lowFreq && freq <= highFreq) {
        if (power > best) {
          best = power
          peakFreq = freq
        }
      } else if (power > -200) {
        noiseAcc += power
        noiseCount += 1
      }
    })
    peakPower = best === -Infinity ? -120 : best
    noise = noiseCount ? noiseAcc / noiseCount : -120
  }
  const deltaFreq = highFreq - lowFreq
  return {
    beginTime: box.beginTime,
    endTime: box.endTime,
    lowFreq,
    highFreq,
    deltaTime: durationSec,
    deltaFreq,
    peakFreq,
    peakPower,
    snr: Math.max(0, peakPower - noise),
    ...(tile ? {} : {}),
  }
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

export default function Workbench() {
  const [theme, setTheme] = useState(loadStoredTheme)
  const [preset, setPreset] = useState('raven')
  const [openMenu, setOpenMenu] = useState(null)
  const [audio, setAudio] = useState(null)
  const [channelMode, setChannelMode] = useState('mix')
  const [view, setView] = useState({ startSec: 0, durationSec: 8, lowFreq: 0, highFreq: 48000 })
  const [spec, setSpecState] = useState({
    fftSize: 1024, window: 'hann', overlap: 75, cmap: 'grayscale',
    brightness: 0, contrast: 0, floorDb: -110, ceilingDb: -20, calibration: 165,
  })
  const [settings, setSettingsState] = useState({
    thresholdSigma: 6, minIciMs: 1.5, tave: 5, dfreq: 200,
    whistleMinHz: 2000, whistleMaxHz: 30000, gplNu: 2.5,
    minPitch: 80, maxPitch: 1800, backbone: 'resnet18', seed: 42,
    sensitivity: 165, highpassHz: 500,
  })
  const [selections, setSelections] = useState([])
  const [activeSelection, setActiveSelection] = useState(-1)
  const [cursor, setCursor] = useState(null)
  const [playhead, setPlayhead] = useState(null)
  const [playing, setPlaying] = useState(false)
  const [playRate, setPlayRate] = useState(1)
  const [loopSelection, setLoopSelection] = useState(false)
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
  const [annotations, setAnnotations] = useState([])
  const [training, setTraining] = useState(null)
  const [trainingBusy, setTrainingBusy] = useState(false)
  const [ltsa, setLtsa] = useState(null)
  const [ltsaBusy, setLtsaBusy] = useState(false)
  const [ltsaMessage, setLtsaMessage] = useState('')
  const [sliceDuration, setSliceDuration] = useState(8)
  const [forensics, setForensics] = useState(null)
  const [moduleEnabled, setModuleEnabled] = useState({})
  const [status, setStatus] = useState('')
  const [video, setVideo] = useState({ url: null, tracks: [] })
  const [videoOffset, setVideoOffset] = useState(0)
  const [projectDialog, setProjectDialog] = useState(null)
  const engineRef = useRef(null)
  const videoRef = useRef(null)
  const mainCanvasRef = useRef(null)

  const palette = paletteFor(theme)
  const samples = useMemo(
    () => (audio ? monoFrom(audio.channels, channelMode) : null),
    [audio, channelMode],
  )

  const analysisSamples = useMemo(() => {
    if (!samples) return null
    const limit = Math.min(samples.length, Math.round((audio?.sampleRate || 1) * 90))
    return samples.subarray(0, limit)
  }, [samples, audio])

  const tile = useMemo(() => {
    if (!analysisSamples) return null
    return computeSpectrogram(analysisSamples, audio.sampleRate, {
      fftSize: spec.fftSize,
      windowName: spec.window,
      overlapPct: spec.overlap,
      startSec: view.startSec,
      durationSec: view.durationSec,
      maxFreq: view.highFreq,
      maxFrames: 1400,
    })
  }, [analysisSamples, audio, spec.fftSize, spec.window, spec.overlap, view.startSec, view.durationSec, view.highFreq])

  const contours = useMemo(() => {
    if (!tile || !overlays.whistles) return []
    return extractContours(tile, {
      minHz: settings.whistleMinHz,
      maxHz: Math.min(settings.whistleMaxHz, view.highFreq),
    })
  }, [tile, overlays.whistles, settings.whistleMinHz, settings.whistleMaxHz, view.highFreq])

  const clicks = useMemo(() => {
    if (!analysisSamples) return []
    return detectClicks(analysisSamples, audio.sampleRate, {
      thresholdSigma: settings.thresholdSigma,
      minIciSec: settings.minIciMs / 1000,
    })
  }, [analysisSamples, audio, settings.thresholdSigma, settings.minIciMs])

  // Stereo clicks get a TDOA bearing from the inter-channel delay.
  const bearingClicks = useMemo(() => {
    if (!audio || audio.channels.length < 2) return clicks
    const left = audio.channels[0]
    const right = audio.channels[1]
    const spacing = 0.5
    const speed = 1500
    return clicks.map((click) => {
      const center = Math.floor(click.timeSec * audio.sampleRate)
      let bestLag = 0
      let best = -Infinity
      for (let lag = -60; lag <= 60; lag += 1) {
        let sum = 0
        for (let i = -40; i < 40; i += 1) {
          const a = left[center + i] || 0
          const b = right[center + i + lag] || 0
          sum += a * b
        }
        if (sum > best) {
          best = sum
          bestLag = lag
        }
      }
      const delay = bestLag / audio.sampleRate
      const ratio = Math.max(-1, Math.min(1, (delay * speed) / spacing))
      return { ...click, bearingDeg: Math.acos(ratio) * (180 / Math.PI), delaySec: delay }
    })
  }, [clicks, audio])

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

  // Apply the theme to the document root so the legacy CSS tokens still work.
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
    if (!audio && palette) return
  }, [audio, palette])

  useEffect(() => {
    if (!engineRef.current) engineRef.current = new PlaybackEngine()
    return () => engineRef.current?.stop()
  }, [])

  const adoptAudio = useCallback((decoded) => {
    setAudio(decoded)
    setSelections([])
    setActiveSelection(-1)
    setCursor(null)
    setPlayhead(0)
    setSelectedClick(null)
    setForensics(null)
    setLtsa(null)
    setBearingMode(decoded.channels.length > 1 ? 'tdoa' : 'amplitude')
    setView({
      startSec: 0,
      durationSec: Math.min(8, Math.max(0.5, decoded.durationSec)),
      lowFreq: 0,
      highFreq: Math.min(decoded.sampleRate / 2, 96000),
    })
    engineRef.current?.load(decoded.channels, decoded.sampleRate)
    setStatus(`${decoded.name} · ${(decoded.sampleRate / 1000).toFixed(3)} kHz native · ${decoded.durationSec.toFixed(2)} s`)
  }, [])

  const loadFile = useCallback(async (file) => {
    if (!file) return
    try {
      setStatus(`Decoding ${file.name}…`)
      const decoded = await decodeAudioFile(file)
      adoptAudio(decoded)
    } catch (error) {
      setStatus(`Could not decode file: ${error.message}`)
    }
  }, [adoptAudio])

  const loadDemo = useCallback(async (presetKey) => {
    const config = SPECIES_PRESETS[presetKey]
    if (!config) return
    try {
      setStatus(`Loading ${config.label} demo…`)
      const response = await fetch(`/api/demo/wav?preset=${encodeURIComponent(config.demo)}`)
      if (!response.ok) throw new Error('demo endpoint unavailable')
      const blob = await response.blob()
      const name = `${config.demo}_${config.label.replace(/\s+/g, '_')}.wav`
      const file = new File([blob], name, { type: 'audio/wav' })
      const decoded = await decodeAudioFile(file)
      adoptAudio(decoded)
      setSpec({ highFreq: Math.min(config.highFreq, decoded.sampleRate / 2), fftSize: config.fftSize, cmap: config.cmap })
      setView((current) => ({ ...current, highFreq: Math.min(config.highFreq, decoded.sampleRate / 2), lowFreq: config.lowFreq }))
      setPreset('raven')
    } catch (error) {
      setStatus(`Demo load failed: ${error.message}`)
    }
  }, [adoptAudio, setSpec])

  const createSelection = useCallback((box) => {
    if (!samples || !audio) return
    const measured = deriveMeasurements(tile, samples, audio.sampleRate, box)
    const selection = newSelection(measured)
    setSelections((current) => [...current, selection])
    setActiveSelection((current) => (current < 0 ? selections.length : selections.length))
    setActiveSelection(selections.length)
    if (projectId && activeFileId) {
      fetch(`/api/projects/${projectId}/annotations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          file_id: activeFileId,
          start_sec: selection.beginTime,
          end_sec: selection.endTime,
          min_hz: selection.lowFreq,
          max_hz: selection.highFreq,
          label: selection.label || 'unlabelled',
          confidence: selection.confidence,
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
  }, [samples, audio, tile, projectId, activeFileId, selections.length])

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

  const playSelection = useCallback((index) => {
    const selection = selections[index]
    if (!selection || !engineRef.current) return
    focusSelection(index)
    engineRef.current.play({
      startSec: selection.beginTime,
      endSec: selection.endTime,
      rate: playRate,
      loop: loopSelection,
    })
    setPlaying(true)
  }, [selections, focusSelection, playRate, loopSelection])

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
    })
    setPlaying(true)
  }, [audio, playing, playhead, selections, activeSelection, view.startSec, playRate, loopSelection])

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

  const updateSelection = useCallback((selection) => {
    setSelections((current) => current.map((item) => (item.id === selection.id ? selection : item)))
  }, [])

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
    setView((current) => ({
      ...current,
      startSec: Math.max(0, selection.beginTime - (selection.endTime - selection.beginTime) * 0.3),
      durationSec: Math.max(0.05, (selection.endTime - selection.beginTime) * 1.6),
      lowFreq: Math.max(0, selection.lowFreq - (selection.highFreq - selection.lowFreq) * 0.4),
      highFreq: selection.highFreq + (selection.highFreq - selection.lowFreq) * 0.4,
    }))
  }, [selections, activeSelection])

  const zoomFull = useCallback(() => {
    if (!audio) return
    setView({ startSec: 0, durationSec: Math.min(600, audio.durationSec), lowFreq: 0, highFreq: audio.sampleRate / 2 })
  }, [audio])

  const onSpectrogramZoom = useCallback(({ factor, anchorTime, anchorFreq, zoomFreq }) => {
    setView((current) => {
      const durationSec = Math.min(600, Math.max(0.04, current.durationSec * factor))
      const ratio = (anchorTime - current.startSec) / Math.max(1e-9, current.durationSec)
      const next = {
        ...current,
        durationSec,
        startSec: Math.max(0, anchorTime - ratio * durationSec),
      }
      if (zoomFreq) {
        const span = (current.highFreq - current.lowFreq) * factor
        const freqRatio = (anchorFreq - current.lowFreq) / Math.max(1e-9, current.highFreq - current.lowFreq)
        next.lowFreq = Math.max(0, anchorFreq - freqRatio * span)
        next.highFreq = next.lowFreq + span
      }
      return next
    })
  }, [])

  const logSpecies = useCallback((label) => {
    setLoggerEntries((current) => [
      ...current,
      { id: `${Date.now()}-${label}`, label, time: cursor?.timeSec ?? view.startSec },
    ])
  }, [cursor, view.startSec])

  const runForensics = useCallback(() => {
    if (!samples || !audio) return
    const selection = selections[activeSelection]
    const begin = selection?.beginTime ?? view.startSec
    const end = selection?.endTime ?? view.startSec + view.durationSec
    const result = praatForensics(samples, audio.sampleRate, begin, end, {
      minPitch: settings.minPitch,
      maxPitch: settings.maxPitch,
    })
    setForensics(result)
    if (result) setOverlays((current) => ({ ...current, pitch: true }))
  }, [samples, audio, selections, activeSelection, view, settings.minPitch, settings.maxPitch])

  useEffect(() => {
    if (preset === 'ai') runForensics()
  }, [preset, activeSelection, runForensics])

  // --- Projects -------------------------------------------------------------

  const refreshProjects = useCallback(async () => {
    try {
      const response = await fetch('/api/projects')
      const payload = await response.json()
      setProjects(payload.projects || [])
    } catch {
      setProjects([])
    }
  }, [])

  useEffect(() => {
    refreshProjects()
  }, [refreshProjects])

  const openProject = useCallback(async (rootDir, name) => {
    try {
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
      await refreshProjects()
      setStatus(`Project ${payload.project.name} opened; indexing audio in place.`)
      setPreset('triton')
      setTimeout(async () => {
        const detail = await fetch(`/api/projects/${payload.project.id}`).then((result) => result.json())
        setProjectFiles(detail.audio_files || [])
        setAnnotations(await fetch(`/api/projects/${payload.project.id}/annotations`)
          .then((result) => result.json()).then((data) => data.annotations || []))
      }, 1500)
    } catch (error) {
      setStatus(`Project open failed: ${error.message}`)
    }
  }, [settings.sensitivity, refreshProjects])

  const openDemoProject = useCallback(async () => {
    setProjectId(null)
    setProject(null)
    setProjectFiles([])
    setAnnotations([])
    await loadDemo('dolphin')
  }, [loadDemo])

  const fetchSlice = useCallback(async (fileId, startSec, durationSec) => {
    if (!projectId) return
    const response = await fetch(
      `/api/projects/${projectId}/files/${fileId}/slice?start_sec=${startSec.toFixed(4)}&duration_sec=${durationSec.toFixed(4)}`,
    )
    if (!response.ok) throw new Error('Slice request failed')
    const buffer = await response.arrayBuffer()
    const parsed = parseWav(buffer)
    adoptAudio({ ...parsed, name: projectFiles.find((file) => file.id === fileId)?.filepath || 'Slice', native: true })
    setActiveFileId(fileId)
    setView((current) => ({ ...current, startSec: 0, durationSec: Math.min(durationSec, parsed.durationSec) }))
  }, [projectId, projectFiles, adoptAudio])

  const rebuildLtsa = useCallback(async () => {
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
        // Poll progress so the workbench stays responsive; WebSocket progress is available too.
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
              taveSec: job.time_bin_sec,
              dfreqHz: job.freq_bin_hz,
              minDb: Math.min(...flat.slice(0, 5000)) || -120,
              maxDb: Math.max(...flat.slice(0, 5000)) || -20,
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
    if (!samples || !audio) return
    setLtsaBusy(true)
    setLtsaMessage('Building single-file LTSA…')
    try {
      const result = await new Promise((resolve) => setTimeout(() => resolve(buildLtsaLocally(samples, audio.sampleRate, {
        taveSec: settings.tave,
        dfreqHz: settings.dfreq,
        maxFreq: view.highFreq,
      })), 20))
      setLtsa(result)
      setLtsaMessage(result ? 'LTSA ready' : 'Not enough audio for an LTSA')
    } finally {
      setLtsaBusy(false)
    }
  }, [projectId, settings.tave, settings.dfreq, view.highFreq, samples, audio])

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
    if (!projectId) return
    setTrainingBusy(true)
    try {
      const response = await fetch(`/api/projects/${projectId}/active-learning/retrain`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          seed: settings.seed,
          val_ratio: 0.15,
          test_ratio: 0.15,
          backbone: settings.backbone,
        }),
      })
      const payload = await response.json()
      if (!response.ok) throw new Error(payload.detail || 'Retrain failed')
      setTraining(payload)
      setAnnotations(payload.history ? annotations : annotations)
      setStatus(`Round ${payload.round} trained · macro-F1 ${payload.metrics?.macro_f1?.toFixed(3) ?? '—'}`)
    } catch (error) {
      setStatus(`Retrain failed: ${error.message}`)
    } finally {
      setTrainingBusy(false)
    }
  }, [projectId, settings.seed, settings.backbone, annotations])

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

  // Seek the synced video whenever the playhead or cursor moves.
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
  }, [togglePlay, projectId, activeSelection, setSelectionStatus, selections, relabelSelection, removeSelection])

  const activePreset = PRESETS.find((item) => item.id === preset) || PRESETS[0]

  const wb = {
    theme, palette, preset, setPreset,
    audio, samples, view, setView, spec, setSpec, settings, setSettings,
    tile, contours, clicks: bearingClicks, selectedClick, setSelectedClick: setSelectedClick,
    selectClick: (click) => {
      setSelectedClick(click)
      setPlayhead(click.timeSec)
      setView((current) => ({ ...current, startSec: Math.max(0, click.timeSec - current.durationSec / 2) }))
    },
    bearingMode, setBearingMode,
    selections, activeSelection, createSelection, focusSelection, removeSelection,
    relabelSelection, setSelectionStatus, updateSelection, selectionSummary,
    cursor, setCursor, playhead, playing, togglePlay, seekTo, playSelection,
    playRate, setPlayRate, loopSelection, setLoopSelection, gain, setGain,
    overlays, setOverlays,
    zoomX, zoomY, zoomSelection, zoomFull, onSpectrogramZoom,
    loggerEntries, logSpecies,
    projectId, project, projects, openProject, openDemoProject, projectFiles,
    annotations, setAnnotationStatus, focusAnnotation,
    training: training || (trainingBusy ? { metrics: null, history: [] } : null),
    trainingBusy, retrain,
    ltsa, ltsaBusy, ltsaMessage, rebuildLtsa, pickLtsa, sliceDuration, setSliceDuration,
    forensics, runForensics,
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
          <span className="wk-brand-mark">BS</span>
          <span className="wk-brand-name">Bioacoustics Suite</span>
          <span className="wk-brand-version wk-mono">v3.0</span>
        </div>
        <nav className="wk-menus">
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
                      <label className="wk-menu-item">
                        Open audio file…
                        <input type="file" accept=".wav,.flac,.ogg,.mp3" hidden
                          onChange={(event) => { loadFile(event.target.files?.[0]); setOpenMenu(null) }} />
                      </label>
                      <button type="button" className="wk-menu-item" onClick={() => { loadDemo('dolphin'); setOpenMenu(null) }}>
                        Quick demo · 96 kHz Dolphin
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { loadDemo('avian'); setOpenMenu(null) }}>
                        Quick demo · Avian Song
                      </button>
                      <div className="wk-menu-sep" />
                      <button type="button" className="wk-menu-item" onClick={() => wb.exportActive('png')}>
                        Export figure · 300 DPI PNG
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => wb.exportActive('svg')}>
                        Export figure · SVG
                      </button>
                    </>
                  )}
                  {menu === 'Project' && (
                    <>
                      <button type="button" className="wk-menu-item" onClick={() => { setProjectDialog({ root: '', name: '' }); setOpenMenu(null) }}>
                        Open / index deployment folder…
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { openDemoProject(); setOpenMenu(null) }}>
                        Single-file quick mode (demo)
                      </button>
                      {projects.length > 0 && <div className="wk-menu-sep" />}
                      {projects.map((item) => (
                        <button key={item.id} type="button" className="wk-menu-item"
                          onClick={() => { setProjectId(item.id); setProject(item); setPreset('triton'); setOpenMenu(null) }}>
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
                        Praat forensics on selection
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { retrain(); setOpenMenu(null) }}>
                        Active learning retrain
                      </button>
                      <button type="button" className="wk-menu-item" onClick={() => { setPreset('pamguard'); setOpenMenu(null) }}>
                        PAMGuard click detector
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
                      <div className="wk-menu-note">Space play · A accept · R reject · E relabel</div>
                      <div className="wk-menu-note">Mouse wheel zooms, Shift+wheel zooms frequency.</div>
                      <div className="wk-menu-note">Shift-drag on the LTSA draws a viewport.</div>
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
          <span>{activePreset.hint}</span>
          {protocolLabel()}
        </div>
      </div>

      <div className="wk-toolbar">
        <label className="wk-tool">
          Open audio
          <input type="file" accept=".wav,.flac,.ogg,.mp3" hidden
            onChange={(event) => loadFile(event.target.files?.[0])} />
        </label>
        <ToolButton onClick={() => loadDemo('dolphin')}>96 kHz Dolphin</ToolButton>
        <ToolButton onClick={() => loadDemo('avian')}>Avian Song</ToolButton>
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
        {projectId && <span className="wk-badge wk-badge-deploy">Deployment</span>}
        {!projectId && <span className="wk-badge">Single-file quick mode</span>}
        <span className="wk-mono wk-status-line">{status}</span>
      </div>

      <main className="wk-main">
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
        <span>{selections.length} selections · {bearingClicks.length} clicks</span>
        <span>{theme === 'light' ? 'Classic Scientific Light' : 'Dark Studio Pro'}</span>
      </footer>

      {projectDialog && (
        <div className="wk-modal-backdrop" onClick={() => setProjectDialog(null)}>
          <div className="wk-modal" onClick={(event) => event.stopPropagation()}>
            <div className="wk-panel-head"><span className="wk-panel-title">Open local deployment</span></div>
            <div className="wk-inspector-body">
              <p className="wk-note">
                Indexes WAV/FLAC files in place. No audio is uploaded or copied; the SQLite project
                stores paths, hashes and sample rates.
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

function protocolLabel() {
  return (
    <span className="wk-protocol">
      <span className="wk-led is-ok" /> offline-capable · native sample rate
    </span>
  )
}
