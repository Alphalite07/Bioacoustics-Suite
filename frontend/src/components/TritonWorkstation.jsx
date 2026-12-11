import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AudioLines, ChevronDown, ChevronLeft, ChevronRight, ChevronUp, Pause, Play, Radio, Wrench } from 'lucide-react'
import PlotlyChart from './PlotlyChart'
import LtsaTab from '../tabs/LtsaTab'

const DeploymentLtsa = React.lazy(() => import('./DeploymentLtsa'))

const PLOT_ITEMS = [
  ['ltsa', 'LTSA'],
  ['spectrogram', 'Spectrogram'],
  ['spectra', 'Spectra (PSD)'],
  ['timeseries', 'Timeseries'],
]
const PLOTLY_COLORSCALES = {
  gray: 'Greys',
  viridis: 'Viridis',
  inferno: 'Hot',
  magma: 'Hot',
  plasma: 'Portland',
  coolwarm: 'RdBu',
}

const inputClass = 'input-field w-full'
const labelClass = 'mb-1 block text-[10px] font-medium uppercase tracking-wide text-zinc-500'

function errorText(response, fallback) {
  return response.json().then((body) => {
    if (!response.ok) throw new Error(body.detail || fallback)
    return body
  })
}

function downloadText(name, text, type = 'text/csv') {
  const url = URL.createObjectURL(new Blob([text], { type }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = name
  anchor.click()
  URL.revokeObjectURL(url)
}

export default function TritonWorkstation({
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onNavigate = null,
  cmap = 'viridis',
  onSendToDolphin = null,
  onSendToAplose = null,
  onFileChange = null,
  workspaceMode = 'quick',
  projectId = null,
  projectRevision = 0,
}) {
  const [audioFiles, setAudioFiles] = useState(sharedFile ? [sharedFile] : [])
  const [visiblePlots, setVisiblePlots] = useState({ ltsa: true, spectrogram: true, spectra: true, timeseries: true })
  const [ltsa, setLtsa] = useState(cachedData || null)
  const [zoom, setZoom] = useState(null)
  const [plotStart, setPlotStart] = useState(0)
  const [plotLengthHours, setPlotLengthHours] = useState(1)
  const [freqMin, setFreqMin] = useState(0)
  const [freqMax, setFreqMax] = useState('')
  const [logFrequency, setLogFrequency] = useState(false)
  const [brightness, setBrightness] = useState(0)
  const [contrast, setContrast] = useState(1)
  const [timeBin, setTimeBin] = useState(5)
  const [freqBin, setFreqBin] = useState(200)
  const [nfft, setNfft] = useState(2048)
  const [overlap, setOverlap] = useState(75)
  const [windowName, setWindowName] = useState('hann')
  const [filterEnabled, setFilterEnabled] = useState(false)
  const [filterLow, setFilterLow] = useState(5000)
  const [filterHigh, setFilterHigh] = useState(20000)
  const [subtractMean, setSubtractMean] = useState(false)
  const [calibrationEnabled, setCalibrationEnabled] = useState(false)
  const [tfFile, setTfFile] = useState(null)
  const [speed, setSpeed] = useState(1)
  const [gain, setGain] = useState(1)
  const [cursor, setCursor] = useState(null)
  const [pickRange, setPickRange] = useState(null)
  const [loggerEvents, setLoggerEvents] = useState([])
  const [soundscape, setSoundscape] = useState(null)
  const [clickResult, setClickResult] = useState(null)
  const [thresholdSigma, setThresholdSigma] = useState(6)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [messages, setMessages] = useState([])
  const [consoleOpen, setConsoleOpen] = useState(true)
  const [drawerOpen, setDrawerOpen] = useState(true)
  const [toolsOpen, setToolsOpen] = useState(false)
  const [legacyOpen, setLegacyOpen] = useState(false)
  const [deploymentOpen, setDeploymentOpen] = useState(false)
  const [sequenceFolder, setSequenceFolder] = useState('')
  const [toolOutput, setToolOutput] = useState('')
  const [loggerLabel, setLoggerLabel] = useState('Unclassified')
  const [effortActive, setEffortActive] = useState(false)
  const [effortStart, setEffortStart] = useState(null)
  const [isPlaying, setIsPlaying] = useState(false)
  const audioRef = useRef(null)

  const log = useCallback((message) => {
    setMessages((items) => [...items.slice(-99), `${new Date().toLocaleTimeString()}  ${message}`])
  }, [])

  useEffect(() => {
    if (sharedFile) {
      setAudioFiles((current) => current.length > 1 && current[0] === sharedFile ? current : [sharedFile])
    }
  }, [sharedFile])

  useEffect(() => {
    if (sharedFile) log(`Loaded ${sharedFile.name} (${(sharedFile.size / 1024 / 1024).toFixed(2)} MiB).`)
  }, [sharedFile, log])

  useEffect(() => {
    if (cachedData) setLtsa(cachedData)
  }, [cachedData])

  const activeFile = audioFiles[0] || sharedFile

  const refreshLogger = useCallback(async () => {
    try {
      const response = await fetch('/api/ltsa/logger')
      const data = await errorText(response, 'Could not load Logger events.')
      setLoggerEvents(data.events || [])
    } catch (requestError) {
      setError(requestError.message)
    }
  }, [])

  useEffect(() => {
    refreshLogger()
  }, [refreshLogger])

  useEffect(() => {
    const player = audioRef.current
    if (player) {
      player.playbackRate = Number(speed)
      player.volume = Math.min(1, Math.max(0, Number(gain)))
    }
  }, [speed, gain, zoom])

  useEffect(() => {
    if (filterEnabled) log(`Display filter enabled: ${filterLow}–${filterHigh} Hz.`)
  }, [filterEnabled, filterLow, filterHigh, log])

  useEffect(() => {
    if (calibrationEnabled) log(tfFile ? `Transfer function selected: ${tfFile.name}.` : 'Calibration enabled; select a .tf transfer function.')
  }, [calibrationEnabled, tfFile, log])

  const buildLtsa = useCallback(async (files = audioFiles) => {
    if (!files.length) {
      setError('Choose an audio file or deployment recording first.')
      return
    }
    setBusy('Building LTSA')
    setError('')
    try {
      const form = new FormData()
      form.append('time_bin_sec', String(timeBin))
      form.append('freq_bin_hz', String(freqBin))
      for (const file of files) form.append('files', file)
      const response = await fetch('/api/ltsa/build', { method: 'POST', body: form })
      const result = await errorText(response, 'LTSA build failed.')
      setLtsa(result)
      setZoom(null)
      setPlotStart(0)
      onCacheUpdate?.(result)
      log(`LTSA built from ${result.num_files} recording(s), ${result.total_duration_sec}s.`)
    } catch (requestError) {
      setError(requestError.message)
      log(`LTSA build failed: ${requestError.message}`)
    } finally {
      setBusy('')
    }
  }, [audioFiles, timeBin, freqBin, onCacheUpdate, log])

  const runZoom = useCallback(async (start, end) => {
    if (!ltsa?.job_id || ltsa.from_npz) {
      setError('Build an LTSA from source audio to drill into high-resolution panes.')
      return
    }
    const startSec = Math.max(0, Number(start))
    const endSec = Math.max(startSec + 0.05, Number(end))
    setBusy('Loading high-resolution segment')
    setError('')
    try {
      const response = await fetch(`/api/ltsa/jobs/${ltsa.job_id}/zoom`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_sec: startSec,
          end_sec: endSec,
          n_fft: Number(nfft),
          hop_ratio: Math.max(0.01, 1 - Number(overlap) / 100),
          window: windowName,
          min_freq_hz: Number(freqMin) || null,
          max_freq_hz: Number(freqMax) || null,
          filter_low_hz: filterEnabled ? Number(filterLow) || null : null,
          filter_high_hz: filterEnabled ? Number(filterHigh) || null : null,
          subtract_spectral_mean: subtractMean,
        }),
      })
      const result = await errorText(response, 'Could not load the selected audio segment.')
      setZoom(result)
      setPlotStart(startSec)
      setPickRange({ start: startSec, end: endSec, low: Number(freqMin) || 0, high: Number(freqMax) || null })
      log(`Loaded ${result.start_sec}–${result.end_sec}s at ${result.sample_rate} Hz.`)
    } catch (requestError) {
      setError(requestError.message)
      log(`Segment load failed: ${requestError.message}`)
    } finally {
      setBusy('')
    }
  }, [ltsa, nfft, overlap, windowName, freqMin, freqMax, filterEnabled, filterLow, filterHigh, subtractMean, log])

  const selectLtsaWindow = useCallback((event) => {
    const x = event?.range?.x
    const y = event?.range?.y
    if (!x || x.length < 2) return
    const start = Math.min(Number(x[0]), Number(x[1]))
    const end = Math.max(Number(x[0]), Number(x[1]))
    const low = y?.length > 1 ? Math.min(Number(y[0]), Number(y[1])) : Number(freqMin) || 0
    const high = y?.length > 1 ? Math.max(Number(y[0]), Number(y[1])) : (Number(freqMax) || null)
    setPickRange({ start, end, low, high })
    runZoom(start, end)
  }, [freqMin, freqMax, runZoom])

  const clickLtsa = useCallback((event) => {
    const point = event?.points?.[0]
    if (!point || point.x == null) return
    const half = Math.max(0.25, Number(timeBin) / 2)
    runZoom(Math.max(0, Number(point.x) - half), Number(point.x) + half)
  }, [timeBin, runZoom])

  const handleHover = useCallback((event) => {
    const point = event?.points?.[0]
    if (point) setCursor({ time: point.x, frequency: point.y, level: point.z ?? point.y })
  }, [])

  const handleSpectrumHover = useCallback((event) => {
    const point = event?.points?.[0]
    if (point) setCursor({ time: zoom?.start_sec, frequency: point.x, level: point.y })
  }, [zoom])

  const handleWaveformHover = useCallback((event) => {
    const point = event?.points?.[0]
    if (point) setCursor({ time: point.x, frequency: null, level: point.y })
  }, [])

  const addLoggerEvent = useCallback(async (category = 'Biological', label = loggerLabel, range = null) => {
    const start = range?.start ?? pickRange?.start ?? zoom?.start_sec ?? 0
    const end = range?.end ?? pickRange?.end ?? zoom?.end_sec ?? Math.max(start + 1, 1)
    try {
      const response = await fetch('/api/ltsa/logger', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_sec: start,
          end_sec: end,
          category,
          species_or_source: label,
          call_type: category === 'Effort' ? label : 'Acoustic pick',
          notes: cursor ? `Cursor ${cursor.time}s, ${cursor.frequency}Hz, ${cursor.level}dB` : '',
          deployment: ltsa?.job_id || activeFile?.name || 'default_deployment',
          min_hz: pickRange?.low ?? null,
          max_hz: pickRange?.high ?? null,
          received_level_db: cursor?.level ?? null,
        }),
      })
      await errorText(response, 'Could not log the selected event.')
      await refreshLogger()
      log(`${category} logged for ${Number(start).toFixed(2)}–${Number(end).toFixed(2)}s.`)
    } catch (requestError) {
      setError(requestError.message)
    }
  }, [pickRange, zoom, loggerLabel, cursor, ltsa, activeFile, refreshLogger, log])

  const runSoundscape = useCallback(async () => {
    if (!activeFile) {
      setError('Choose an audio recording before running Soundscape Metrics.')
      return
    }
    setBusy('Computing soundscape metrics')
    try {
      const form = new FormData()
      form.append('file', activeFile)
      if (calibrationEnabled && tfFile) form.append('tf_file', tfFile)
      const response = await fetch('/api/remoras/soundscape', { method: 'POST', body: form })
      const result = await errorText(response, 'Soundscape analysis failed.')
      setSoundscape(result)
      log(`Soundscape metrics computed${result.calibrated ? ' with TF calibration' : ''}.`)
    } catch (requestError) {
      setError(requestError.message)
      log(`Soundscape analysis failed: ${requestError.message}`)
    } finally {
      setBusy('')
    }
  }, [activeFile, calibrationEnabled, tfFile, log])

  const runClickDetector = useCallback(async () => {
    if (!activeFile) {
      setError('Choose an audio recording before running the detector.')
      return
    }
    setBusy('Detecting clicks')
    try {
      const form = new FormData()
      form.append('file', activeFile)
      form.append('low_hz', String(filterEnabled ? filterLow : 5000))
      form.append('high_hz', String(filterEnabled ? filterHigh : 20000))
      form.append('threshold_sigma', String(thresholdSigma))
      const response = await fetch('/api/triton/detect-clicks', { method: 'POST', body: form })
      const result = await errorText(response, 'Click detection failed.')
      setClickResult(result)
      log(`Click detector found ${result.detections.length} events.`)
    } catch (requestError) {
      setError(requestError.message)
      log(`Click detection failed: ${requestError.message}`)
    } finally {
      setBusy('')
    }
  }, [activeFile, filterEnabled, filterLow, filterHigh, thresholdSigma, log])

  const runTool = useCallback(async (endpoint, file, extra = {}) => {
    if (!file) {
      setError('Choose an input recording first.')
      return
    }
    setBusy('Running tool')
    try {
      const form = new FormData()
      form.append('file', file)
      Object.entries(extra).forEach(([key, value]) => form.append(key, String(value)))
      const response = await fetch(endpoint, { method: 'POST', body: form })
      if (!response.ok) await errorText(response, 'Tool failed.')
      const blob = await response.blob()
      const ext = response.headers.get('content-disposition')?.match(/filename="?([^";]+)"?/)?.[1] ||
        (endpoint.endsWith('audio2flac') ? 'converted.flac' : endpoint.endsWith('flac2audio') ? 'converted.wav' : 'decimated.wav')
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = ext
      anchor.click()
      URL.revokeObjectURL(url)
      setToolOutput(`Downloaded ${ext} (${blob.size.toLocaleString()} bytes).`)
      log(`Tool output ready: ${ext}.`)
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setBusy('')
    }
  }, [log])

  const exportSelection = useCallback(async (destination) => {
    if (!ltsa?.job_id || !zoom) return
    try {
      const response = await fetch(`/api/ltsa/jobs/${ltsa.job_id}/slice-wav`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ start_sec: zoom.start_sec, end_sec: zoom.end_sec, n_fft: nfft }),
      })
      if (!response.ok) {
        await errorText(response, 'Could not export the selected audio segment.')
        return
      }
      const file = new File([await response.blob()], 'triton-selection.wav', { type: 'audio/wav' })
      if (destination === 'dolphin') onSendToDolphin?.(file)
      else onSendToAplose?.({ file, campaign: 'default_campaign' })
      log(`Sent ${zoom.start_sec}–${zoom.end_sec}s selection to ${destination === 'dolphin' ? 'PAMGuard' : 'APLOSE'}.`)
    } catch (requestError) {
      setError(requestError.message)
    }
  }, [ltsa, zoom, nfft, onSendToDolphin, onSendToAplose, log])

  const sequenceDeployment = useCallback(async () => {
    if (!sequenceFolder.trim()) {
      setError('Enter the deployment folder path as visible to the Bioacoustics Suite server.')
      return
    }
    try {
      const params = new URLSearchParams({ folder_path: sequenceFolder, gap_pad: 'true' })
      const response = await fetch(`/api/triton/deployment/sequence?${params}`, { method: 'POST' })
      const result = await errorText(response, 'Deployment sequencing failed.')
      setToolOutput(JSON.stringify(result.files, null, 2))
      log(`Sequenced ${result.files.length} timestamped deployment files.`)
    } catch (requestError) {
      setError(requestError.message)
    }
  }, [sequenceFolder, log])

  const step = useCallback((direction, multiplier = 1) => {
    const duration = Math.max(0.25, Number(zoom?.end_sec - zoom?.start_sec) || Number(timeBin))
    const start = Math.max(0, (Number(zoom?.start_sec) || 0) + direction * duration * multiplier)
    runZoom(start, start + duration)
  }, [zoom, timeBin, runZoom])

  useEffect(() => {
    const onKeyDown = (event) => {
      const target = event.target
      if (target?.matches?.('input, textarea, select, [contenteditable="true"]')) return
      if (event.key === 'ArrowLeft') {
        event.preventDefault()
        step(-1)
      } else if (event.key === 'ArrowRight') {
        event.preventDefault()
        step(1)
      } else if (event.key === ' ') {
        event.preventDefault()
        const player = audioRef.current
        if (player?.paused) player.play().catch((playError) => setError(playError.message))
        else player?.pause()
      } else if (event.key.toLowerCase() === 'l') {
        event.preventDefault()
        addLoggerEvent()
      } else if (event.key === '+' || event.key === '=') {
        const start = Number(zoom?.start_sec) || 0
        const end = Number(zoom?.end_sec) || start + 5
        runZoom(start, start + (end - start) / 2)
      } else if (event.key === '-') {
        const start = Number(zoom?.start_sec) || 0
        const end = Number(zoom?.end_sec) || start + 5
        runZoom(start, start + (end - start) * 2)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [step, addLoggerEvent, runZoom, zoom])

  const ltsaMatrix = useMemo(() => {
    if (!ltsa?.ltsa_db) return []
    return ltsa.ltsa_db.map((row) => row.map((value) => {
      const center = -90
      return (Number(value) - center) * Number(contrast) + center + Number(brightness)
    }))
  }, [ltsa, brightness, contrast])

  const filteredSpec = useMemo(() => {
    if (!zoom?.spectrogram) return null
    const indexes = zoom.spectrogram.freqs.map((frequency, index) => ({ frequency, index }))
      .filter(({ frequency }) => (!logFrequency || frequency > 0) &&
        frequency >= (Number(freqMin) || 0) &&
        (!Number(freqMax) || frequency <= Number(freqMax)))
    return {
      freqs: indexes.map(({ frequency }) => frequency),
      z: indexes.map(({ index }) => zoom.spectrogram.z[index]),
    }
  }, [zoom, logFrequency, freqMin, freqMax])

  const commonTimeRange = zoom ? [zoom.start_sec, zoom.end_sec] : undefined
  const soundscapeBands = soundscape?.bands?.filter((item) => item.level_db != null) || []

  return (
    <section className="space-y-3">
      <header className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-200 bg-white px-3 py-2 dark:border-zinc-700 dark:bg-zinc-900">
        <div className="flex items-center gap-2 text-xs">
          <AudioLines className="h-4 w-4 text-cyan-700" />
          <strong>Triton Workstation</strong>
          <span className="text-zinc-500">{activeFile?.name || 'No audio loaded'}</span>
          {ltsa && <span className="font-mono text-zinc-400">{ltsa.sample_rate} Hz · {ltsa.num_files} file(s)</span>}
        </div>
        <div className="flex flex-wrap items-center gap-1">
          <label className="btn-secondary !py-1">
            Open audio
            <input type="file" multiple accept=".wav,.flac,.ogg,.xwav" className="hidden"
              onChange={(event) => {
                const files = Array.from(event.target.files || [])
                setAudioFiles(files)
                if (files[0]) onFileChange?.(files[0])
                if (files[0]) log(`Loaded ${files.length} recording(s), starting with ${files[0].name}.`)
                const xwav = files.find((file) => /\.xwav$/i.test(file.name))
                if (xwav) {
                  const form = new FormData()
                  form.append('file', xwav)
                  fetch('/api/triton/xwav/header', { method: 'POST', body: form })
                    .then((response) => errorText(response, 'Could not read XWAV header.'))
                    .then((header) => log(`XWAV header: ${header.sample_rate} Hz, ${header.channels} channel(s), ${header.frames} frames.`))
                    .catch((requestError) => setError(requestError.message))
                }
              }} />
          </label>
          <button type="button" className="btn-primary !py-1" onClick={() => buildLtsa()}>
            {busy === 'Building LTSA' ? 'Building…' : 'Make LTSA'}
          </button>
          <button type="button" className="btn-secondary !py-1" onClick={() => setToolsOpen((value) => !value)}>
            <Wrench className="h-3 w-3" /> Tools
          </button>
          <button type="button" className="btn-secondary !py-1" onClick={() => setDrawerOpen((value) => !value)}>
            Remoras
          </button>
          {workspaceMode === 'deployment' && <button type="button" className="btn-secondary !py-1" onClick={() => setDeploymentOpen((value) => !value)}>
            {deploymentOpen ? 'Hide project LTSA' : 'Project LTSA'}
          </button>}
          <button type="button" className="btn-secondary !py-1" onClick={() => setConsoleOpen((value) => !value)}>
            Console
          </button>
        </div>
      </header>

      {toolsOpen && (
        <div className="panel grid gap-3 p-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <button className="btn-secondary" type="button" onClick={() => buildLtsa()}>Build LTSA from selected audio</button>
          <button className="btn-secondary" type="button" onClick={() => runTool('/api/triton/audio2flac', activeFile)}>Audio → FLAC</button>
          <button className="btn-secondary" type="button" onClick={() => runTool('/api/triton/flac2audio', activeFile)}>FLAC → WAV</button>
          <div className="flex gap-2">
            <input className={inputClass} aria-label="Decimation sample rate" type="number" min="1" defaultValue="24000" id="triton-decimation-rate" />
            <button className="btn-secondary" type="button" onClick={() => runTool('/api/triton/decimate', activeFile, {
              target_sr: document.getElementById('triton-decimation-rate')?.value || 24000,
            })}>Decimate</button>
          </div>
          <div className="flex gap-2 sm:col-span-2">
            <input className={inputClass} aria-label="Deployment folder" placeholder="Server-visible deployment folder" value={sequenceFolder}
              onChange={(event) => setSequenceFolder(event.target.value)} />
            <button className="btn-secondary" type="button" onClick={sequenceDeployment}>Sequence</button>
          </div>
          {toolOutput && <pre className="max-h-40 overflow-auto rounded bg-zinc-50 p-2 text-[10px] dark:bg-zinc-950 sm:col-span-4">{toolOutput}</pre>}
        </div>
      )}

      {error && <div role="alert" className="rounded border border-red-300 bg-red-50 px-3 py-2 text-xs text-red-800">{error}</div>}

      <div className={`grid min-h-[65vh] gap-3 ${drawerOpen ? 'xl:grid-cols-[230px_minmax(0,1fr)_300px]' : 'lg:grid-cols-[230px_minmax(0,1fr)]'}`}>
        <aside className="panel max-h-[78vh] space-y-4 overflow-auto p-3 text-xs">
          <section>
            <h3 className="label-caps mb-2">Plot Options</h3>
            <div className="grid grid-cols-2 gap-2">
              {PLOT_ITEMS.map(([id, label]) => (
                <label key={id} className="flex items-center gap-2">
                  <input type="checkbox" checked={visiblePlots[id]} onChange={(event) => setVisiblePlots((current) => ({ ...current, [id]: event.target.checked }))} />
                  {label}
                </label>
              ))}
            </div>
          </section>

          <section className="space-y-2 border-t border-zinc-100 pt-3">
            <h3 className="label-caps">LTSA Controls</h3>
            <div className="grid grid-cols-2 gap-2">
              <label><span className={labelClass}>Start (sec)</span><input className={inputClass} type="number" min="0" value={plotStart} onChange={(event) => setPlotStart(Number(event.target.value))} /></label>
              <label><span className={labelClass}>Length (hr)</span><input className={inputClass} type="number" min="0.001" step="0.1" value={plotLengthHours} onChange={(event) => setPlotLengthHours(Number(event.target.value))} /></label>
              <label><span className={labelClass}>Freq min (Hz)</span><input className={inputClass} type="number" min="0" value={freqMin} onChange={(event) => setFreqMin(Number(event.target.value))} /></label>
              <label><span className={labelClass}>Freq max (Hz)</span><input className={inputClass} type="number" min="0" value={freqMax} onChange={(event) => setFreqMax(event.target.value)} /></label>
            </div>
            <label className="flex items-center gap-2"><input type="checkbox" checked={logFrequency} onChange={(event) => setLogFrequency(event.target.checked)} /> Log frequency axis</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={calibrationEnabled} onChange={(event) => setCalibrationEnabled(event.target.checked)} /> Apply `.tf` calibration</label>
            <label className="block"><span className={labelClass}>Transfer function</span><input className="block w-full text-[10px]" type="file" accept=".tf" onChange={(event) => setTfFile(event.target.files?.[0] || null)} /></label>
            <label className="block"><span className={labelClass}>Brightness</span><input className="w-full" type="range" min="-30" max="30" value={brightness} onChange={(event) => setBrightness(Number(event.target.value))} /></label>
            <label className="block"><span className={labelClass}>Contrast</span><input className="w-full" type="range" min="0.5" max="2.5" step="0.1" value={contrast} onChange={(event) => setContrast(Number(event.target.value))} /></label>
            <label className="block"><span className={labelClass}>LTSA time/freq bins</span>
              <div className="flex gap-1"><input className={inputClass} type="number" min="0.5" value={timeBin} onChange={(event) => setTimeBin(Number(event.target.value))} /><input className={inputClass} type="number" min="20" value={freqBin} onChange={(event) => setFreqBin(Number(event.target.value))} /></div>
            </label>
            <div className="flex justify-between">
              <button type="button" title="Step back 10 windows" className="btn-secondary !px-2" onClick={() => step(-1, 10)}><ChevronLeft className="h-3 w-3" /><ChevronLeft className="-ml-2 h-3 w-3" /></button>
              <button type="button" title="Step back" className="btn-secondary !px-2" onClick={() => step(-1)}><ChevronLeft className="h-3 w-3" /></button>
              <button type="button" title="Step forward" className="btn-secondary !px-2" onClick={() => step(1)}><ChevronRight className="h-3 w-3" /></button>
              <button type="button" title="Step forward 10 windows" className="btn-secondary !px-2" onClick={() => step(1, 10)}><ChevronRight className="h-3 w-3" /><ChevronRight className="-ml-2 h-3 w-3" /></button>
            </div>
          </section>

          <section className="space-y-2 border-t border-zinc-100 pt-3">
            <h3 className="label-caps">Spectrogram & Audio</h3>
            <label className="block"><span className={labelClass}>FFT length / overlap %</span>
              <div className="flex gap-1">
                <select className={inputClass} value={nfft} onChange={(event) => setNfft(Number(event.target.value))}>{[512, 1024, 2048, 4096, 8192].map((n) => <option key={n}>{n}</option>)}</select>
                <select className={inputClass} value={overlap} onChange={(event) => setOverlap(Number(event.target.value))}>{[0, 25, 50, 75, 90].map((v) => <option key={v} value={v}>{v}%</option>)}</select>
              </div>
            </label>
            <label className="block"><span className={labelClass}>Window function</span>
              <select className={inputClass} value={windowName} onChange={(event) => setWindowName(event.target.value)}>
                {['hann', 'hamming', 'blackman', 'rect'].map((name) => <option key={name}>{name}</option>)}
              </select>
            </label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={filterEnabled} onChange={(event) => setFilterEnabled(event.target.checked)} /> Display bandpass</label>
            <div className="grid grid-cols-2 gap-2">
              <label><span className={labelClass}>Low (Hz)</span><input className={inputClass} type="number" min="0" value={filterLow} onChange={(event) => setFilterLow(Number(event.target.value))} /></label>
              <label><span className={labelClass}>High (Hz)</span><input className={inputClass} type="number" min="0" value={filterHigh} onChange={(event) => setFilterHigh(Number(event.target.value))} /></label>
            </div>
            <label className="flex items-center gap-2"><input type="checkbox" checked={subtractMean} onChange={(event) => setSubtractMean(event.target.checked)} /> Spectral mean subtraction</label>
            <label className="block"><span className={labelClass}>Playback speed</span><input className="w-full" type="range" min="0.25" max="4" step="0.25" value={speed} onChange={(event) => setSpeed(Number(event.target.value))} /></label>
            <label className="block"><span className={labelClass}>Playback gain</span><input className="w-full" type="range" min="0" max="1" step="0.05" value={gain} onChange={(event) => setGain(Number(event.target.value))} /></label>
          </section>
        </aside>

        <main className="min-w-0 space-y-3">
          {deploymentOpen && <Suspense fallback={<div className="panel p-4 text-xs">Loading project LTSA…</div>}>
            <DeploymentLtsa projectId={projectId} projectRevision={projectRevision} cmap={cmap}
              onSendToDolphin={onSendToDolphin} onSendToAplose={onSendToAplose} />
          </Suspense>}
          <div className="panel flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-[11px] font-mono">
            <span>Time {cursor?.time == null ? '—' : `${Number(cursor.time).toFixed(3)} s`}</span>
            <span>Freq {cursor?.frequency == null ? '—' : `${Number(cursor.frequency).toFixed(1)} Hz`}</span>
            <span>Level {cursor?.level == null ? '—' : `${Number(cursor.level).toFixed(2)} dB`}</span>
            <span>Δt {pickRange ? `${Math.max(0, pickRange.end - pickRange.start).toFixed(3)} s` : '—'}</span>
            <span>Δf {pickRange?.high != null ? `${Math.max(0, pickRange.high - pickRange.low).toFixed(1)} Hz` : '—'}</span>
            <button type="button" className="btn-primary !py-1" onClick={() => addLoggerEvent()}>Log Pick</button>
          </div>

          {visiblePlots.ltsa && (
            <div className="panel p-2">
              {ltsa ? <PlotlyChart
                className="h-64 w-full"
                data={[{ type: 'heatmap', x: ltsa.times, y: ltsa.freqs, z: ltsaMatrix, colorscale: PLOTLY_COLORSCALES[cmap] || 'Viridis',
                  zmin: (Math.min(...(ltsa.percentiles?.p05 || [-120])) + 90) * contrast - 90 + brightness,
                  zmax: (Math.max(...(ltsa.percentiles?.p95 || [0])) + 90) * contrast - 90 + brightness,
                  colorbar: { title: 'dB' } }]}
                layout={{ title: { text: 'LTSA · drag a time/frequency region to zoom', font: { size: 12 } },
                  xaxis: { title: 'Deployment time (s)', range: [plotStart, Math.min(ltsa.total_duration_sec, plotStart + Math.max(0.001, plotLengthHours) * 3600)] },
                  yaxis: { title: 'Frequency (Hz)', type: logFrequency ? 'log' : 'linear', range: logFrequency ? undefined : [Number(freqMin) || 0, Number(freqMax) || ltsa.nyquist_hz] },
                  dragmode: 'select' }}
                onSelected={selectLtsaWindow} onClick={clickLtsa} onHover={handleHover}
              /> : <div className="flex h-52 items-center justify-center text-xs text-zinc-500">Build an LTSA to load the synchronized plots.</div>}
            </div>
          )}

          {zoom && visiblePlots.spectrogram && (
            <div className="panel p-2">
              <PlotlyChart className="h-56 w-full"
                data={[{ type: 'heatmap', x: zoom.spectrogram.times, y: filteredSpec?.freqs || zoom.spectrogram.freqs,
                  z: filteredSpec?.z || zoom.spectrogram.z, colorscale: PLOTLY_COLORSCALES[cmap] || 'Viridis', colorbar: { title: 'dB' } }]}
                layout={{ title: { text: `Spectrogram · ${zoom.start_sec}–${zoom.end_sec}s`, font: { size: 12 } },
                  xaxis: { title: 'Time (s)', range: commonTimeRange },
                  yaxis: { title: 'Frequency (Hz)', type: logFrequency ? 'log' : 'linear' }, dragmode: 'select' }}
                onSelected={selectLtsaWindow} onHover={handleHover}
              />
            </div>
          )}

          {zoom && visiblePlots.spectra && (
            <div className="panel p-2">
              <PlotlyChart className="h-44 w-full"
                data={[{ type: 'scatter', mode: 'lines', name: 'Welch PSD', x: zoom.spectrum.freqs, y: zoom.spectrum.psd_db, line: { color: '#0891b2' } }]}
                layout={{ title: { text: 'Averaged PSD slice', font: { size: 12 } }, xaxis: { title: 'Frequency (Hz)', type: logFrequency ? 'log' : 'linear' }, yaxis: { title: 'dB re unit²/Hz' } }}
                onHover={handleSpectrumHover}
              />
            </div>
          )}

          {zoom && visiblePlots.timeseries && (
            <div className="panel p-2">
              <PlotlyChart className="h-36 w-full"
                data={[{ type: 'scatter', mode: 'lines', x: zoom.timeseries.times, y: zoom.timeseries.values, line: { color: '#0f766e', width: 1 } }]}
                layout={{ title: { text: 'Waveform', font: { size: 12 } }, xaxis: { title: 'Time (s)', range: commonTimeRange }, yaxis: { title: 'Amplitude' } }}
                onHover={handleWaveformHover}
              />
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" className="btn-secondary !py-1" onClick={() => {
                  const player = audioRef.current
                  if (player?.paused) player.play().catch((playError) => setError(playError.message))
                  else player?.pause()
                }}>{isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />} Play/Pause</button>
                <span className="text-[10px] text-zinc-500">{speed}× · gain {Math.round(gain * 100)}%</span>
                <audio ref={audioRef} src={zoom.audio_b64} controls className="h-8 min-w-48 flex-1"
                  onPlay={() => setIsPlaying(true)} onPause={() => setIsPlaying(false)} onEnded={() => setIsPlaying(false)} />
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            {busy && <span role="status" className="text-xs text-cyan-700">{busy}…</span>}
            <button type="button" className="btn-secondary" onClick={() => setLegacyOpen((value) => !value)}>
              {legacyOpen ? 'Hide classic LTSA tools' : 'Classic LTSA tools'} <ChevronDown className={`h-3 w-3 ${legacyOpen ? 'rotate-180' : ''}`} />
            </button>
            {zoom && onSendToDolphin && <button type="button" className="btn-secondary" onClick={() => exportSelection('dolphin')}>Open selection in PAMGuard</button>}
            {zoom && onSendToAplose && <button type="button" className="btn-secondary" onClick={() => exportSelection('aplose')}>Annotate in APLOSE</button>}
          </div>
          {legacyOpen && <LtsaTab cmap={cmap} sharedFile={activeFile} cachedData={cachedData} onCacheUpdate={onCacheUpdate}
            onSendToDolphin={onSendToDolphin} onSendToAplose={onSendToAplose} />}
        </main>

        {drawerOpen && (
          <aside className="panel max-h-[78vh] space-y-4 overflow-auto p-3 text-xs">
            <div className="flex items-center justify-between"><h2 className="label-caps">Remora drawer</h2><button type="button" aria-label="Hide Remoras" onClick={() => setDrawerOpen(false)}><ChevronRight className="h-4 w-4" /></button></div>
            <section className="space-y-2 border-b border-zinc-100 pb-3">
              <h3 className="font-semibold">Logger</h3>
              <div className="flex gap-1">
                <input className={inputClass} value={loggerLabel} onChange={(event) => setLoggerLabel(event.target.value)} aria-label="Species or event label" />
                <button type="button" className="btn-primary !px-2" onClick={() => addLoggerEvent()}>Log</button>
              </div>
              <div className="flex gap-1">
                <button type="button" className="btn-secondary !px-2" onClick={() => {
                  const at = Number(cursor?.time ?? zoom?.start_sec ?? 0)
                  setEffortStart(at)
                  setEffortActive(true)
                  addLoggerEvent('Effort', 'Effort Start', { start: at, end: at })
                }}>Effort start</button>
                <button type="button" className="btn-secondary !px-2" disabled={!effortActive} onClick={() => {
                  const at = Number(cursor?.time ?? zoom?.end_sec ?? effortStart ?? 0)
                  setEffortActive(false)
                  addLoggerEvent('Effort', 'Effort Stop', { start: effortStart ?? at, end: at })
                }}>Effort stop</button>
              </div>
              <div className="flex gap-1">
                <a className="btn-secondary !px-2" href="/api/ltsa/logger/export">CSV</a>
                <a className="btn-secondary !px-2" href="/api/ltsa/logger/export/raven">Raven</a>
              </div>
              <div className="max-h-40 overflow-auto">
                {loggerEvents.map((event) => <div key={event.id} className="border-t border-zinc-100 py-1">
                  <div className="font-mono text-[10px]">{event.start_sec}–{event.end_sec}s · {event.category}</div>
                  <div>{event.species_or_source} {event.call_type && `· ${event.call_type}`}</div>
                </div>)}
              </div>
            </section>

            <section className="space-y-2 border-b border-zinc-100 pb-3">
              <div className="flex items-center justify-between"><h3 className="font-semibold">Soundscape Metrics</h3><button type="button" className="btn-secondary !px-2" onClick={runSoundscape}>Run</button></div>
              {soundscape && <>
                <div className="font-mono text-[10px]">Broadband {soundscape.broadband_db.toFixed(2)} dB · L5 {soundscape.percentiles.L5.toFixed(2)} · L50 {soundscape.percentiles.L50.toFixed(2)} · L95 {soundscape.percentiles.L95.toFixed(2)}</div>
                <PlotlyChart className="h-40 w-full"
                  data={[{ type: 'bar', x: soundscapeBands.map((band) => `${band.low_hz}-${band.high_hz}`), y: soundscapeBands.map((band) => band.level_db), marker: { color: '#0891b2' } }]}
                  layout={{ margin: { l: 38, r: 5, t: 8, b: 45 }, xaxis: { title: 'Decidecade band (Hz)', tickangle: -45 }, yaxis: { title: 'dB' } }} />
                <button type="button" className="btn-secondary !py-1" onClick={() => downloadText('soundscape_decidecade.csv',
                  `low_hz,high_hz,level_db\n${soundscapeBands.map((band) => `${band.low_hz},${band.high_hz},${band.level_db}`).join('\n')}\n`)}>Export CSV</button>
              </>}
            </section>

            <section className="space-y-2 border-b border-zinc-100 pb-3">
              <div className="flex items-center justify-between"><h3 className="font-semibold">Click & Echo-Sounder Detector</h3><Radio className="h-3.5 w-3.5 text-cyan-700" /></div>
              <label className="block"><span className={labelClass}>Threshold σ</span><input className={inputClass} type="number" min="0.5" step="0.5" value={thresholdSigma} onChange={(event) => setThresholdSigma(Number(event.target.value))} /></label>
              <button type="button" className="btn-secondary" onClick={runClickDetector}>Detect clicks</button>
              {clickResult && <>
                <div className="font-mono text-[10px]">{clickResult.detections.length} detections · {clickResult.click_density_per_sec.toFixed(2)} clicks/s · median ICI {clickResult.ici_sec.length ? (1000 * clickResult.ici_sec.reduce((a, b) => a + b, 0) / clickResult.ici_sec.length).toFixed(2) : '—'} ms</div>
                <PlotlyChart className="h-32 w-full" data={[{ type: 'scatter', mode: 'markers', x: clickResult.detections.map((event) => event.time_sec), y: clickResult.detections.map((event) => event.received_level_db), marker: { color: '#dc2626', size: 7 } }]}
                  layout={{ margin: { l: 35, r: 5, t: 5, b: 28 }, xaxis: { title: 'Time (s)' }, yaxis: { title: 'dBFS' } }} />
              </>}
            </section>

            <section className="space-y-1">
              <h3 className="font-semibold">Workspaces</h3>
              {[['lab', 'AI Lab / Active Learning'], ['aplose', 'APLOSE Review'], ['forensics', 'Praat Forensics'], ['sentinel', 'Sentinel Video Sync']].map(([id, label]) => (
                <button key={id} type="button" className="block w-full rounded px-2 py-1 text-left hover:bg-zinc-100 dark:hover:bg-zinc-800"
                  onClick={() => onNavigate?.(id)}>{label}</button>
              ))}
            </section>
          </aside>
        )}
      </div>

      <footer className="panel overflow-hidden">
        <button type="button" className="flex w-full items-center justify-between px-3 py-2 text-left text-xs font-medium"
          onClick={() => setConsoleOpen((value) => !value)}>
          <span>Message / Console · {messages.length} messages</span>
          {consoleOpen ? <ChevronDown className="h-3 w-3" /> : <ChevronUp className="h-3 w-3" />}
        </button>
        {consoleOpen && <div className="max-h-32 space-y-0.5 overflow-auto border-t border-zinc-100 bg-zinc-50 px-3 py-2 font-mono text-[10px] text-zinc-600 dark:bg-zinc-950">
          {messages.length ? messages.map((message, index) => <div key={`${index}-${message}`}>{message}</div>) : <div>Ready. Open recordings, build an LTSA, and select a time-frequency region to inspect.</div>}
        </div>}
      </footer>
    </section>
  )
}
