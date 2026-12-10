import React, { useCallback, useEffect, useMemo, useState } from 'react'
import { ArrowRight, BookmarkPlus, Download, FolderOpen, Loader2, Search, SlidersHorizontal, Trash2, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

const PLOTLY_COLORSCALES = {
  gray: 'Greys',
  viridis: 'Viridis',
  inferno: 'Hot',
  magma: 'Hot',
  plasma: 'Portland',
  coolwarm: 'RdBu',
}

export default function LtsaTab({
  cmap = 'viridis',
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onSendToDolphin = null,
  onSendToAplose = null,
}) {
  const [files, setFiles] = useState(sharedFile ? [sharedFile] : [])
  const [folderPath, setFolderPath] = useState('')
  const [recursive, setRecursive] = useState(false)
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [timeBinSec, setTimeBinSec] = useState(5.0)
  const [freqBinHz, setFreqBinHz] = useState(200)
  const [maxFreqHz, setMaxFreqHz] = useState('')
  const [calOffsetDb, setCalOffsetDb] = useState(0)
  const [logFreq, setLogFreq] = useState(false)
  const [zMin, setZMin] = useState('')
  const [zMax, setZMax] = useState('')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [ltsa, setLtsa] = useState(cachedData || null)

  useEffect(() => {
    if (sharedFile && files.length === 0) {
      setFiles([sharedFile])
    }
  }, [sharedFile, files.length])

  useEffect(() => {
    if (cachedData) {
      setLtsa(cachedData)
      const defaultEnd = Math.min(10, Math.max(0.5, cachedData.total_duration_sec || 10))
      setZoomStart(0)
      setZoomEnd(Number(defaultEnd.toFixed(2)))
    }
  }, [cachedData])

  const [zoomStart, setZoomStart] = useState(0)
  const [zoomEnd, setZoomEnd] = useState(10)
  const [zoomNfft, setZoomNfft] = useState(2048)
  const [zoomLoading, setZoomLoading] = useState(false)
  const [zoomData, setZoomData] = useState(null)

  // Triton Logger Remora state
  const [loggerEvents, setLoggerEvents] = useState([])
  const [logCategory, setLogCategory] = useState('Biological')
  const [logSpecies, setLogSpecies] = useState('Odontocete')
  const [logCallType, setLogCallType] = useState('Clicks + Whistles')
  const [logNotes, setLogNotes] = useState('')

  const colorscale = PLOTLY_COLORSCALES[cmap] || 'Viridis'

  const refreshLogger = useCallback(() => {
    fetch('/api/ltsa/logger')
      .then((r) => r.json())
      .then((d) => setLoggerEvents(d.events || []))
      .catch(() => {})
  }, [])

  useEffect(() => {
    refreshLogger()
  }, [refreshLogger])

  const handleBuild = async (e) => {
    e?.preventDefault()
    const targetFiles = files.length ? files : sharedFile ? [sharedFile] : []
    if (!targetFiles.length && !folderPath.trim()) return
    setLoading(true)
    setError('')
    setZoomData(null)
    try {
      const form = new FormData()
      form.append('time_bin_sec', String(timeBinSec))
      form.append('freq_bin_hz', String(freqBinHz))
      form.append('calibration_offset_db', String(calOffsetDb))
      if (maxFreqHz) form.append('max_freq_hz', String(maxFreqHz))

      if (targetFiles.length) {
        for (const f of targetFiles) {
          form.append('files', f)
        }
      } else {
        form.append('folder_path', folderPath.trim())
        form.append('recursive', String(recursive))
      }

      const res = await fetch('/api/ltsa/build', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'LTSA build failed')
      setLtsa(json)
      onCacheUpdate?.(json)
      const defaultEnd = Math.min(10, Math.max(0.5, json.total_duration_sec || 10))
      setZoomStart(0)
      setZoomEnd(Number(defaultEnd.toFixed(2)))
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleLoadNpz = async (npzFile) => {
    if (!npzFile) return
    setLoading(true)
    setError('')
    setZoomData(null)
    try {
      const form = new FormData()
      form.append('file', npzFile)
      const res = await fetch('/api/ltsa/load-npz', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Failed to load .ltsa.npz')
      setLtsa(json)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const runZoom = useCallback(
    async (sSec, eSec) => {
      if (!ltsa?.job_id || ltsa?.from_npz) return
      setZoomLoading(true)
      setError('')
      try {
        const res = await fetch(`/api/ltsa/jobs/${ltsa.job_id}/zoom`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            start_sec: Number(sSec),
            end_sec: Number(eSec),
            n_fft: Number(zoomNfft),
            max_freq_hz: maxFreqHz ? Number(maxFreqHz) : null,
          }),
        })
        const json = await res.json()
        if (!res.ok) throw new Error(json.detail || 'Zoom-to-raw failed')
        setZoomData(json)
      } catch (err) {
        setError(err.message)
      } finally {
        setZoomLoading(false)
      }
    },
    [ltsa?.job_id, ltsa?.from_npz, zoomNfft, maxFreqHz],
  )

  const handleSendSlice = async (dest) => {
    if (!ltsa?.job_id || !zoomData) return
    try {
      const res = await fetch(`/api/ltsa/jobs/${ltsa.job_id}/slice-wav`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_sec: zoomData.start_sec,
          end_sec: zoomData.end_sec,
          n_fft: Number(zoomNfft),
        }),
      })
      if (!res.ok) throw new Error('Failed to extract WAV slice')
      const blob = await res.blob()
      const sliceFile = new File(
        [blob],
        `ltsa_${zoomData.start_sec}_${zoomData.end_sec}s.wav`,
        { type: 'audio/wav' },
      )
      if (dest === 'dolphin' && onSendToDolphin) onSendToDolphin(sliceFile)
      if (dest === 'aplose' && onSendToAplose) onSendToAplose({ file: sliceFile, campaign: 'default_campaign' })
    } catch (err) {
      setError(err.message)
    }
  }

  const handleAddLoggerEvent = async (e) => {
    e?.preventDefault()
    if (!logSpecies.trim()) return
    try {
      const res = await fetch('/api/ltsa/logger', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          start_sec: Number(zoomStart),
          end_sec: Number(zoomEnd),
          category: logCategory,
          species_or_source: logSpecies,
          call_type: logCallType,
          notes: logNotes,
          deployment: ltsa?.job_id || 'default_deployment',
        }),
      })
      if (res.ok) {
        setLogNotes('')
        refreshLogger()
      }
    } catch {
      // ignore
    }
  }

  const handleDeleteLogger = async (id) => {
    await fetch(`/api/ltsa/logger/${id}`, { method: 'DELETE' })
    refreshLogger()
  }

  const handleHeatmapClick = useCallback(
    (evt) => {
      const pt = evt?.points?.[0]
      if (!pt || pt.x == null || !ltsa || ltsa.from_npz) return
      const center = Number(pt.x)
      const half = Math.max(1.0, Math.min(10.0, Number(timeBinSec)))
      const s = Math.max(0, center - half)
      const e = Math.min(ltsa.total_duration_sec, center + half)
      setZoomStart(Number(s.toFixed(2)))
      setZoomEnd(Number(Math.max(s + 0.1, e).toFixed(2)))
      runZoom(s, Math.max(s + 0.1, e))
    },
    [ltsa, timeBinSec, runZoom],
  )

  const handleHeatmapSelect = useCallback(
    (evt) => {
      const range = evt?.range?.x
      if (!range || range.length < 2 || !ltsa || ltsa.from_npz) return
      const s = Math.max(0, Math.min(range[0], range[1]))
      const e = Math.min(ltsa.total_duration_sec, Math.max(range[0], range[1]))
      if (e - s < 0.05) return
      setZoomStart(Number(s.toFixed(2)))
      setZoomEnd(Number(e.toFixed(2)))
      runZoom(s, e)
    },
    [ltsa, runZoom],
  )

  const ltsaHeatmapData = useMemo(() => {
    if (!ltsa) return []
    const trace = {
      type: 'heatmap',
      x: ltsa.times,
      y: ltsa.freqs,
      z: ltsa.ltsa_db,
      colorscale,
      colorbar: { title: 'dB', thickness: 12 },
    }
    if (zMin !== '') trace.zmin = Number(zMin)
    if (zMax !== '') trace.zmax = Number(zMax)
    return [trace]
  }, [ltsa, colorscale, zMin, zMax])

  const ltsaHeatmapLayout = useMemo(() => {
    const boundaries = ltsa?.file_boundaries || []
    const shapes = boundaries.slice(1).map((b) => ({
      type: 'line',
      xref: 'x',
      yref: 'paper',
      x0: b.global_start,
      x1: b.global_start,
      y0: 0,
      y1: 1,
      line: { color: '#f59e0b', width: 1.5, dash: 'dash' },
    }))
    const annotations = boundaries.slice(0, 12).map((b) => ({
      x: (b.global_start + b.global_end) / 2,
      y: 1.04,
      xref: 'x',
      yref: 'paper',
      text: b.filename,
      showarrow: false,
      font: { size: 9, color: '#52525b' },
    }))
    return {
      title: {
        text: ltsa?.from_npz
          ? `Loaded LTSA Archive (${ltsa.filename})`
          : 'Triton Long-Term Spectral Average (Click or Drag Box to Zoom-to-Raw)',
        font: { size: 12 },
      },
      xaxis: { title: 'Deployment Time (s)' },
      yaxis: { title: logFreq ? 'Frequency (Log Hz)' : 'Frequency (Hz)', type: logFreq ? 'log' : 'linear' },
      dragmode: ltsa?.from_npz ? 'zoom' : 'select',
      shapes,
      annotations,
    }
  }, [ltsa, logFreq])

  const ltsaChartConfig = useMemo(() => ({ modeBarButtonsToRemove: ['lasso2d'] }), [])

  return (
    <div className="space-y-5">
      <form onSubmit={handleBuild} className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              Triton LTSA &amp; Logger Remora
            </h2>
            <p className="text-xs text-zinc-500">
              Stream multi-file hydrophone deployments, view file boundaries, percentiles, and diel actograms, log timed encounters, and Zoom-to-Raw.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => setShowAdvanced((v) => !v)} className="btn-secondary">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {showAdvanced ? 'Hide Controls' : 'Resolution & Contrast'}
            </button>
            <label className="btn-secondary">
              <Upload className="h-3.5 w-3.5" />
              <span>Open .ltsa.npz</span>
              <input type="file" accept=".npz" className="hidden" onChange={(e) => handleLoadNpz(e.target.files?.[0])} />
            </label>
            <label className="btn-secondary">
              <Upload className="h-3.5 w-3.5" />
              <span>{files.length ? `${files.length} file(s)` : 'Select Audio Files'}</span>
              <input
                type="file"
                multiple
                accept=".wav,.flac,.ogg"
                className="hidden"
                onChange={(e) => {
                  const picked = Array.from(e.target.files || [])
                  setFiles(picked)
                  if (picked.length) setFolderPath('')
                  setError('')
                }}
              />
            </label>
            <button type="submit" disabled={(!files.length && !sharedFile && !folderPath.trim()) || loading} className="btn-primary">
              {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {loading ? 'Streaming...' : 'Build LTSA'}
            </button>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-12 items-center text-xs">
          <div className="sm:col-span-7 flex items-center gap-2">
            <FolderOpen className="h-3.5 w-3.5 shrink-0 text-zinc-400" />
            <input
              type="text"
              placeholder="Or scan local hydrophone folder (e.g. X:\hydrophone_deployment)"
              value={folderPath}
              onChange={(e) => {
                setFolderPath(e.target.value)
                if (e.target.value.trim()) setFiles([])
              }}
              className="input-field w-full font-mono"
            />
          </div>
          <label className="sm:col-span-3 flex items-center gap-2 text-zinc-600 cursor-pointer">
            <input type="checkbox" checked={recursive} onChange={(e) => setRecursive(e.target.checked)} className="accent-zinc-900" />
            <span>Include subfolders</span>
          </label>
          <label className="sm:col-span-2 flex items-center gap-2 text-zinc-600 cursor-pointer">
            <input type="checkbox" checked={logFreq} onChange={(e) => setLogFreq(e.target.checked)} className="accent-zinc-900" />
            <span>Log Freq Axis</span>
          </label>
        </div>

        {showAdvanced && (
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs border-t border-zinc-100 pt-3">
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Time Bin (s)</span>
              <input type="number" step="0.5" min="0.5" value={timeBinSec} onChange={(e) => setTimeBinSec(Number(e.target.value))} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Freq Bin (Hz)</span>
              <input type="number" step="25" min="20" value={freqBinHz} onChange={(e) => setFreqBinHz(Number(e.target.value))} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Max Freq (Hz)</span>
              <input type="number" placeholder="Nyquist" value={maxFreqHz} onChange={(e) => setMaxFreqHz(e.target.value)} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Cal Offset (dB)</span>
              <input type="number" step="1" value={calOffsetDb} onChange={(e) => setCalOffsetDb(Number(e.target.value))} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Contrast Min (dB)</span>
              <input type="number" placeholder="Auto" value={zMin} onChange={(e) => setZMin(e.target.value)} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Contrast Max (dB)</span>
              <input type="number" placeholder="Auto" value={zMax} onChange={(e) => setZMax(e.target.value)} className="input-field w-full font-mono" />
            </label>
          </div>
        )}
      </form>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {ltsa && (
        <div className="space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="grid flex-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {[
                ['Total Duration', `${ltsa.total_duration_sec} s`],
                ['Sample Rate / Nyq', `${(ltsa.sample_rate / 1000).toFixed(1)} / ${(ltsa.nyquist_hz / 1000).toFixed(1)} kHz`],
                ['Files Streamed', `${ltsa.num_files}`],
                ['LTSA Grid', `${ltsa.num_freq_bins} f × ${ltsa.num_time_bins} t`],
              ].map(([k, v]) => (
                <div key={k} className="panel p-3.5">
                  <div className="label-caps">{k}</div>
                  <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">{v}</div>
                </div>
              ))}
            </div>
            <a href={`/api/ltsa/jobs/${ltsa.job_id}/npz`} className="btn-primary">
              <Download className="h-3.5 w-3.5" /> Download .ltsa.npz
            </a>
          </div>

          <div className="panel p-4">
            <PlotlyChart
              className="h-80 w-full"
              data={ltsaHeatmapData}
              layout={ltsaHeatmapLayout}
              config={ltsaChartConfig}
              onClick={handleHeatmapClick}
              onSelected={handleHeatmapSelect}
            />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <div className="panel p-4">
              <PlotlyChart
                className="h-72 w-full"
                data={[
                  { type: 'scatter', mode: 'lines', name: '95th pct', x: ltsa.percentiles.freqs, y: ltsa.percentiles.p95, line: { color: '#dc2626', width: 1.5, dash: 'dot' } },
                  { type: 'scatter', mode: 'lines', name: '75th pct', x: ltsa.percentiles.freqs, y: ltsa.percentiles.p75, line: { color: '#ea580c', width: 1.2 } },
                  { type: 'scatter', mode: 'lines', name: '50th (Median)', x: ltsa.percentiles.freqs, y: ltsa.percentiles.p50, line: { color: '#18181b', width: 2 } },
                  { type: 'scatter', mode: 'lines', name: '25th pct', x: ltsa.percentiles.freqs, y: ltsa.percentiles.p25, line: { color: '#2563eb', width: 1.2 } },
                  { type: 'scatter', mode: 'lines', name: '5th (Noise Floor)', x: ltsa.percentiles.freqs, y: ltsa.percentiles.p05, line: { color: '#64748b', width: 1.5, dash: 'dot' } },
                ]}
                layout={{
                  title: { text: 'Soundscape Remora: Spectral Percentiles', font: { size: 12 } },
                  xaxis: { title: 'Frequency (Hz)' },
                  yaxis: { title: 'PSD (dB)' },
                  legend: { orientation: 'h', y: 1.15 },
                }}
              />
            </div>

            <div className="panel p-4">
              <PlotlyChart
                className="h-72 w-full"
                data={[
                  { type: 'scatter', mode: 'lines', name: 'Vessel (<1 kHz)', x: ltsa.band_levels.times, y: ltsa.band_levels.vessel_low_db, line: { color: '#d97706', width: 1.5 } },
                  { type: 'scatter', mode: 'lines', name: 'Whistle (2–20 kHz)', x: ltsa.band_levels.times, y: ltsa.band_levels.whistle_mid_db, line: { color: '#2563eb', width: 1.5 } },
                  { type: 'scatter', mode: 'lines', name: 'Click (>20 kHz)', x: ltsa.band_levels.times, y: ltsa.band_levels.click_high_db, line: { color: '#059669', width: 1.5 } },
                ]}
                layout={{
                  title: { text: 'Multi-Band Soundscape SPL Time Series', font: { size: 12 } },
                  xaxis: { title: 'Deployment Time (s)' },
                  yaxis: { title: 'Mean Band PSD (dB)' },
                  legend: { orientation: 'h', y: 1.15 },
                }}
              />
            </div>
          </div>

          {ltsa.actogram && ltsa.actogram.dates.length > 0 && (
            <div className="panel p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between text-xs">
                <span className="font-semibold text-zinc-900">Diel &amp; Lunar Deployment Actogram</span>
                <span className="font-mono text-[11px] text-zinc-500">
                  Daytime: {ltsa.actogram.daytime_total} · Nighttime: {ltsa.actogram.nighttime_total} · Lunar Illum: {(ltsa.actogram.mean_lunar_illumination * 100).toFixed(0)}%
                </span>
              </div>
              <PlotlyChart
                className="h-52 w-full"
                data={[{ type: 'heatmap', x: ltsa.actogram.hours, y: ltsa.actogram.dates, z: ltsa.actogram.matrix, colorscale: 'YlGnBu' }]}
                layout={{ xaxis: { title: 'Hour of Day (UTC)', dtick: 2 }, yaxis: { title: 'Date' } }}
              />
            </div>
          )}

          {!ltsa.from_npz && (
            <div className="panel p-4 space-y-4">
              <div className="flex flex-wrap items-end justify-between gap-3 border-b border-zinc-100 pb-3">
                <div>
                  <h3 className="text-xs font-semibold text-zinc-900">
                    Zoom-to-Raw High-Res STFT Inspector (max 30 s slice)
                  </h3>
                  <p className="text-[11px] text-zinc-500">
                    Click any time bin or drag a box on the LTSA above, then send the raw slice directly to PAMGuard Workbench or APLOSE Studio.
                  </p>
                </div>
                <div className="flex flex-wrap items-end gap-2 text-xs">
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-zinc-500">Start (s)</span>
                    <input type="number" step="0.1" min="0" value={zoomStart} onChange={(e) => setZoomStart(Number(e.target.value))} className="input-field w-24 font-mono" />
                  </label>
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-zinc-500">End (s)</span>
                    <input type="number" step="0.1" min="0.1" value={zoomEnd} onChange={(e) => setZoomEnd(Number(e.target.value))} className="input-field w-24 font-mono" />
                  </label>
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-zinc-500">N_FFT</span>
                    <select value={zoomNfft} onChange={(e) => setZoomNfft(Number(e.target.value))} className="input-field font-mono">
                      {[512, 1024, 2048, 4096].map((n) => (
                        <option key={n} value={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                  <button type="button" onClick={() => runZoom(zoomStart, zoomEnd)} disabled={zoomLoading} className="btn-primary">
                    {zoomLoading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                    Zoom-to-Raw
                  </button>
                </div>
              </div>

              {zoomData && (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div className="flex flex-wrap items-center gap-6">
                      <div>
                        <div className="label-caps mb-1">Raw Slice ({zoomData.start_sec}s – {zoomData.end_sec}s)</div>
                        <audio controls src={zoomData.audio_b64} className="h-8" />
                      </div>
                      <div>
                        <div className="label-caps mb-1">0.2x Time-Expanded</div>
                        <audio controls src={zoomData.expanded_audio_b64} className="h-8" />
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {onSendToDolphin && (
                        <button type="button" onClick={() => handleSendSlice('dolphin')} className="btn-secondary">
                          <ArrowRight className="h-3.5 w-3.5" /> Open in PAMGuard Workbench
                        </button>
                      )}
                      {onSendToAplose && (
                        <button type="button" onClick={() => handleSendSlice('aplose')} className="btn-primary">
                          <ArrowRight className="h-3.5 w-3.5" /> Annotate in APLOSE
                        </button>
                      )}
                    </div>
                  </div>

                  <PlotlyChart
                    className="h-72 w-full"
                    data={[{ type: 'heatmap', x: zoomData.spectrogram.times, y: zoomData.spectrogram.freqs, z: zoomData.spectrogram.z, colorscale }]}
                    layout={{
                      title: { text: `High-Res Raw Slice (${zoomData.start_sec}s – ${zoomData.end_sec}s · ${zoomData.sample_rate} Hz)`, font: { size: 12 } },
                      xaxis: { title: 'Time (s)' },
                      yaxis: { title: 'Frequency (Hz)' },
                    }}
                  />
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Triton Logger Remora (always accessible) */}
      <div className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
          <div>
            <span className="text-xs font-semibold text-zinc-900">Triton Logger Remora ({loggerEvents.length} events)</span>
            <p className="text-[11px] text-zinc-500">Log biological encounters, vessel transits, or effort boundaries using the active zoom window.</p>
          </div>
          <a href="/api/ltsa/logger/export" className="btn-secondary">
            <Download className="h-3.5 w-3.5" /> Export Logger CSV
          </a>
        </div>

        <form onSubmit={handleAddLoggerEvent} className="grid gap-2 sm:grid-cols-6 text-xs">
          <select value={logCategory} onChange={(e) => setLogCategory(e.target.value)} className="input-field">
            <option value="Biological">Biological</option>
            <option value="Vessel">Vessel / Anthrophony</option>
            <option value="Airgun">Seismic / Airgun</option>
            <option value="Effort">Effort Start/End</option>
          </select>
          <input type="text" value={logSpecies} onChange={(e) => setLogSpecies(e.target.value)} placeholder="Species / Source" className="input-field" />
          <input type="text" value={logCallType} onChange={(e) => setLogCallType(e.target.value)} placeholder="Call type (e.g. Buzz)" className="input-field" />
          <input type="text" value={logNotes} onChange={(e) => setLogNotes(e.target.value)} placeholder="Notes (optional)" className="input-field sm:col-span-2" />
          <button type="submit" className="btn-primary">
            <BookmarkPlus className="h-3.5 w-3.5" /> Log ({zoomStart}–{zoomEnd}s)
          </button>
        </form>

        {loggerEvents.length > 0 && (
          <div className="overflow-x-auto max-h-48">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-200 text-zinc-500">
                <tr><th className="py-1.5 pr-3">Window (s)</th><th className="py-1.5 pr-3">Category</th><th className="py-1.5 pr-3">Species / Source</th><th className="py-1.5 pr-3">Call Type</th><th className="py-1.5 pr-3">Notes</th><th className="py-1.5 text-right">Del</th></tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 font-mono">
                {loggerEvents.map((ev) => (
                  <tr key={ev.id}>
                    <td className="py-1.5 pr-3 text-zinc-700">{ev.start_sec}–{ev.end_sec}</td>
                    <td className="py-1.5 pr-3 font-sans">{ev.category}</td>
                    <td className="py-1.5 pr-3 font-sans font-medium text-zinc-900">{ev.species_or_source}</td>
                    <td className="py-1.5 pr-3 font-sans text-zinc-600">{ev.call_type}</td>
                    <td className="py-1.5 pr-3 font-sans text-zinc-500">{ev.notes}</td>
                    <td className="py-1.5 text-right">
                      <button type="button" onClick={() => handleDeleteLogger(ev.id)} className="text-zinc-400 hover:text-red-600 cursor-pointer">
                        <Trash2 className="h-3.5 w-3.5 inline" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
