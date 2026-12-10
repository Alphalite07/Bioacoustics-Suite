import React, { useEffect, useState } from 'react'
import { ArrowRight, Download, Loader2, SlidersHorizontal, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

const PRESETS = [
  {
    id: 'odontocete',
    label: 'Dolphin Clicks & Whistles',
    desc: 'Broadband clicks (>5 kHz) + signature whistles (2–30 kHz)',
    apply: (s) => {
      s.setClickHp(5000)
      s.setMinIci(2.0)
      s.setSigma(6.0)
      s.setBuzzMs(12.0)
      s.setWFmin(2000)
      s.setWFmax(30000)
      s.setDetectBaleen(false)
      s.setTimeExp(0.2)
    },
  },
  {
    id: 'buzz',
    label: 'Feeding Buzz Hunt',
    desc: 'High sensitivity for rapid terminal echolocation buzzes (<=12 ms)',
    apply: (s) => {
      s.setClickHp(10000)
      s.setMinIci(1.5)
      s.setSigma(5.0)
      s.setBuzzMs(12.0)
      s.setDetectBaleen(false)
      s.setTimeExp(0.1)
    },
  },
  {
    id: 'baleen',
    label: 'Baleen Whale & GPL Detector',
    desc: 'Low-frequency mysticete moans + PAMGuard Generalised Power Law (GPL) detector',
    apply: (s) => {
      s.setDetectBaleen(true)
      s.setDetectGpl(true)
      s.setBaleenFmin(15)
      s.setBaleenFmax(600)
      s.setWFmin(150)
      s.setWFmax(4000)
      s.setTimeExp(1.0)
    },
  },
]

export default function DolphinTab({
  handoffFile = null,
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onFileChange = null,
  onSendToAplose = null,
}) {
  const [file, setFile] = useState(sharedFile || null)
  const [activePreset, setActivePreset] = useState('odontocete')
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [clickHp, setClickHp] = useState(5000)
  const [minIci, setMinIci] = useState(2.0)
  const [sigma, setSigma] = useState(6.0)
  const [buzzMs, setBuzzMs] = useState(12.0)
  const [wFmin, setWFmin] = useState(2000)
  const [wFmax, setWFmax] = useState(30000)
  const [snrPct, setSnrPct] = useState(82)
  const [timeExp, setTimeExp] = useState(0.2)

  // Calibration, Baleen, GPL, DTW & TDOA
  const [calibrateSpl, setCalibrateSpl] = useState(false)
  const [sensitivityDbv, setSensitivityDbv] = useState(-165)
  const [preampGainDb, setPreampGainDb] = useState(0)
  const [detectBaleen, setDetectBaleen] = useState(true)
  const [detectGpl, setDetectGpl] = useState(true)
  const [gplNu, setGplNu] = useState(2.5)
  const [baleenFmin, setBaleenFmin] = useState(15)
  const [baleenFmax, setBaleenFmax] = useState(600)
  const [clusterWhistles, setClusterWhistles] = useState(true)
  const [micSpacingM, setMicSpacingM] = useState(0.5)

  const [loading, setLoading] = useState(false)
  const [sendingAplose, setSendingAplose] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(cachedData || null)
  const [selectedClickIdx, setSelectedClickIdx] = useState(0)

  useEffect(() => {
    if (cachedData) {
      setData(cachedData)
      setSelectedClickIdx(0)
    }
  }, [cachedData])

  const runAnalysis = async (targetFile) => {
    const f = targetFile || file
    if (!f) return
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', f)
      form.append('click_highpass_hz', String(clickHp))
      form.append('min_ici_ms', String(minIci))
      form.append('threshold_sigma', String(sigma))
      form.append('buzz_threshold_ms', String(buzzMs))
      form.append('whistle_fmin_hz', String(wFmin))
      form.append('whistle_fmax_hz', String(wFmax))
      form.append('snr_percentile', String(snrPct))
      form.append('time_expansion', String(timeExp))
      form.append('calibrate_spl', String(calibrateSpl))
      form.append('sensitivity_dbv', String(sensitivityDbv))
      form.append('preamp_gain_db', String(preampGainDb))
      form.append('detect_baleen', String(detectBaleen))
      form.append('detect_gpl', String(detectGpl))
      form.append('gpl_nu', String(gplNu))
      form.append('baleen_fmin_hz', String(baleenFmin))
      form.append('baleen_fmax_hz', String(baleenFmax))
      form.append('cluster_whistles', String(clusterWhistles))
      form.append('mic_spacing_m', String(micSpacingM))

      const res = await fetch('/api/analyze/dolphin', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'PAMGuard DSP analysis failed')
      setData(json)
      onCacheUpdate?.(json)
      setSelectedClickIdx(0)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (handoffFile) {
      setFile(handoffFile)
      setData(null)
      runAnalysis(handoffFile)
    }
  }, [handoffFile])

  useEffect(() => {
    if (sharedFile) setFile(sharedFile)
  }, [sharedFile])

  const handleRun = (e) => {
    e?.preventDefault()
    runAnalysis(file)
  }

  const handleSendToAplose = async () => {
    if (!data?.job_id || !file || !onSendToAplose) return
    setSendingAplose(true)
    try {
      await fetch('/api/aplose/campaigns/default_campaign/import-detections', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_kind: 'dolphin',
          job_id: data.job_id,
          dataset: 'pamguard_workbench',
        }),
      })
      onSendToAplose({ file, campaign: 'default_campaign' })
    } catch (err) {
      setError(err.message)
    } finally {
      setSendingAplose(false)
    }
  }

  const clicks = data?.clicks_analysis
  const whistles = data?.whistles_analysis
  const baleen = data?.baleen_analysis
  const gpl = data?.gpl_analysis
  const octaves = data?.third_octave_bands || []
  const sc = data?.soundscape
  const tdoa = data?.tdoa
  const cal = data?.calibrated_spl
  const activeClick = clicks?.clicks?.[selectedClickIdx]
  const bearingClicks = (clicks?.clicks || []).filter((c) => c.bearing_deg !== null && c.bearing_deg !== undefined)

  const presetSetters = {
    setClickHp,
    setMinIci,
    setSigma,
    setBuzzMs,
    setWFmin,
    setWFmax,
    setDetectBaleen,
    setDetectGpl,
    setBaleenFmin,
    setBaleenFmax,
    setTimeExp,
  }

  return (
    <div className="space-y-5">
      <form onSubmit={handleRun} className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              PAMGuard Cetacean &amp; Soundscape Workbench
            </h2>
            <p className="text-xs text-zinc-500">
              TKEO Click Detector &amp; Pulse Inspector, Bearing-Time Display (BTD), GPL Baleen Detector, DTW Whistle Clustering, and 1/3-Octave SPL.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => setShowAdvanced((v) => !v)} className="btn-secondary">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {showAdvanced ? 'Hide Advanced' : 'Advanced DSP'}
            </button>
            <label className="btn-secondary">
              <Upload className="h-3.5 w-3.5" />
              <span>{file ? file.name : 'Select Hydrophone Audio'}</span>
              <input
                type="file"
                accept=".wav,.flac,.ogg,.mp3,.mp4"
                className="hidden"
                onChange={(e) => {
                  const picked = e.target.files?.[0] || null
                  setFile(picked)
                  if (picked) onFileChange?.(picked)
                  setData(null)
                  setError('')
                }}
              />
            </label>
            <button type="submit" disabled={!file || loading} className="btn-primary">
              {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {loading ? 'Processing...' : 'Analyze Hydrophone'}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="label-caps mr-1">Quick Presets:</span>
          {PRESETS.map((p) => (
            <button
              key={p.id}
              type="button"
              title={p.desc}
              onClick={() => {
                setActivePreset(p.id)
                p.apply(presetSetters)
              }}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer ${
                activePreset === p.id
                  ? 'border-zinc-900 bg-zinc-900 text-white'
                  : 'border-zinc-300 bg-zinc-50 text-zinc-700 hover:bg-white'
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        {showAdvanced && (
          <div className="space-y-3 border-t border-zinc-100 pt-3">
            <div className="grid gap-3 sm:grid-cols-4 lg:grid-cols-8 text-xs">
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Click HP (Hz)</span>
                <input type="number" value={clickHp} onChange={(e) => setClickHp(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Min ICI (ms)</span>
                <input type="number" step="0.5" value={minIci} onChange={(e) => setMinIci(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">TKEO Sigma</span>
                <input type="number" step="0.5" value={sigma} onChange={(e) => setSigma(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Buzz &le; (ms)</span>
                <input type="number" step="1" value={buzzMs} onChange={(e) => setBuzzMs(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Whistle Min Hz</span>
                <input type="number" value={wFmin} onChange={(e) => setWFmin(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Whistle Max Hz</span>
                <input type="number" value={wFmax} onChange={(e) => setWFmax(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">GPL Power nu</span>
                <input type="number" step="0.5" min="1" max="5" value={gplNu} onChange={(e) => setGplNu(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Time-Expand</span>
                <select value={timeExp} onChange={(e) => setTimeExp(Number(e.target.value))} className="input-field w-full font-mono">
                  <option value={1.0}>1.0x</option>
                  <option value={0.5}>0.5x</option>
                  <option value={0.2}>0.2x (5x slow)</option>
                  <option value={0.1}>0.1x (10x slow)</option>
                </select>
              </label>
            </div>

            <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs panel-muted p-3">
              <label className="flex items-center gap-2 text-zinc-700 cursor-pointer">
                <input type="checkbox" checked={calibrateSpl} onChange={(e) => setCalibrateSpl(e.target.checked)} className="accent-zinc-900" />
                <span>Calibrated SPL (uPa)</span>
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Sens (dB re 1V/uPa)</span>
                <input type="number" value={sensitivityDbv} disabled={!calibrateSpl} onChange={(e) => setSensitivityDbv(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="flex items-center gap-2 text-zinc-700 cursor-pointer">
                <input type="checkbox" checked={detectBaleen} onChange={(e) => setDetectBaleen(e.target.checked)} className="accent-zinc-900" />
                <span>Baleen Detector</span>
              </label>
              <label className="flex items-center gap-2 text-zinc-700 cursor-pointer">
                <input type="checkbox" checked={detectGpl} onChange={(e) => setDetectGpl(e.target.checked)} className="accent-zinc-900" />
                <span>GPL Detector</span>
              </label>
              <label className="flex items-center gap-2 text-zinc-700 cursor-pointer">
                <input type="checkbox" checked={clusterWhistles} onChange={(e) => setClusterWhistles(e.target.checked)} className="accent-zinc-900" />
                <span>DTW Clustering</span>
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Array Spacing (m)</span>
                <input type="number" step="0.1" value={micSpacingM} onChange={(e) => setMicSpacingM(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
            </div>
          </div>
        )}
      </form>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {data && (
        <div className="space-y-5">
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              ['Sample Rate / Nyq', `${(data.sample_rate / 1000).toFixed(1)} / ${(data.nyquist_hz / 1000).toFixed(1)} kHz`],
              ['Clicks / Buzzes', `${clicks.click_count} (${clicks.buzz_count} buzz)`],
              ['Mean / Min ICI', clicks.mean_ici_ms !== null ? `${clicks.mean_ici_ms} / ${clicks.min_ici_ms} ms` : '—'],
              ['Whistles / DTW', `${whistles.whistle_count} (${whistles.num_clusters ?? 0} types)`],
              ['GPL / Baleen', `${gpl?.event_count ?? 0} GPL · ${baleen?.moan_count ?? 0} moans`],
              cal
                ? ['Calibrated SPL', `${cal.spl_rms_db} dB rms`]
                : tdoa?.stereo_available
                  ? ['TDOA Bearing', `${tdoa.bearing_deg} deg (${tdoa.tdoa_ms} ms)`]
                  : ['NDSI / ACI / BI', `${sc.ndsi} / ${sc.aci} / ${sc.bioacoustic_index}`],
            ].map(([k, v]) => (
              <div key={k} className="panel p-3.5">
                <div className="label-caps">{k}</div>
                <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">{v}</div>
              </div>
            ))}
          </div>

          <div className="panel p-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-6">
              <div>
                <div className="label-caps mb-1">Native Speed (1.0x)</div>
                <audio controls src={data.native_audio_b64} className="h-8" />
              </div>
              <div>
                <div className="label-caps mb-1">Time-Expanded ({data.time_expansion_factor}x)</div>
                <audio controls src={data.expanded_audio_b64} className="h-8" />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <a href={`/api/dolphin/jobs/${data.job_id}/clicks.csv`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> Clicks CSV</a>
              <a href={`/api/dolphin/jobs/${data.job_id}/whistles.csv`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> Whistles CSV</a>
              <a href={`/api/dolphin/jobs/${data.job_id}/raven`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> Raven (.txt)</a>
              <a href={`/api/dolphin/jobs/${data.job_id}/textgrid`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> TextGrid</a>
              {onSendToAplose && (
                <button type="button" onClick={handleSendToAplose} disabled={sendingAplose} className="btn-primary">
                  {sendingAplose ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ArrowRight className="h-3.5 w-3.5" />}
                  Verify in APLOSE
                </button>
              )}
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <div className="panel p-4">
              <PlotlyChart
                className="h-64 w-full"
                onClick={(evt) => {
                  const pt = evt?.points?.[0]
                  if (pt && pt.curveNumber === 1) setSelectedClickIdx(pt.pointIndex)
                }}
                data={[
                  { type: 'scatter', mode: 'lines', name: 'HP Waveform', x: clicks.waveform_preview.times, y: clicks.waveform_preview.amplitudes, line: { color: '#71717a', width: 1 } },
                  {
                    type: 'scatter',
                    mode: 'markers',
                    name: 'Clicks (click to inspect)',
                    x: clicks.clicks.map((c) => c.time_sec),
                    y: clicks.clicks.map((c) => c.amplitude),
                    marker: { size: 7, color: clicks.clicks.map((c) => (c.type === 'buzz_or_burst' ? '#dc2626' : '#1d4ed8')) },
                    text: clicks.clicks.map((c) => `#${c.id} · ${c.peak_freq_khz} kHz · ${c.type}`),
                  },
                ]}
                layout={{
                  title: { text: `Click Waveform (HP ${clicks.highpass_hz} Hz · Click marker to inspect)`, font: { size: 12 } },
                  xaxis: { title: 'Time (s)' },
                  yaxis: { title: 'Amplitude' },
                  legend: { orientation: 'h', y: 1.12 },
                }}
              />
            </div>

            <div className="panel p-4">
              <PlotlyChart
                className="h-64 w-full"
                data={[
                  { type: 'scatter', mode: 'lines+markers', name: 'ICI (ms)', x: clicks.clicks.slice(1).map((c) => c.time_sec), y: clicks.icis_ms, line: { color: '#18181b', width: 1.5 }, marker: { size: 5, color: '#6d28d9' } },
                ]}
                layout={{
                  title: { text: 'Inter-Click Interval (ICI) Dynamics', font: { size: 12 } },
                  xaxis: { title: 'Time (s)' },
                  yaxis: { title: 'ICI (ms)' },
                  shapes: [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: buzzMs, y1: buzzMs, line: { color: '#dc2626', width: 1, dash: 'dot' } }],
                }}
              />
            </div>

            <div className="panel p-4">
              <PlotlyChart
                className="h-72 w-full"
                data={[
                  { type: 'heatmap', x: whistles.spectrogram.times, y: whistles.spectrogram.freqs, z: whistles.spectrogram.z, colorscale: 'Greys' },
                  { type: 'scatter', mode: 'lines', name: 'Whistle F0 Ridge', x: whistles.contour.times, y: whistles.contour.hz, line: { color: '#1d4ed8', width: 2 }, connectgaps: false },
                ]}
                layout={{
                  title: { text: `Signature Whistle Contour (${whistles.fmin_hz}–${whistles.fmax_hz} Hz)`, font: { size: 12 } },
                  xaxis: { title: 'Time (s)' },
                  yaxis: { title: 'Frequency (Hz)' },
                }}
              />
            </div>

            <div className="panel p-4">
              <PlotlyChart
                className="h-72 w-full"
                data={[
                  {
                    type: 'bar',
                    x: octaves.map((b) => `${b.center_hz}`),
                    y: octaves.map((b) => b.spl_db),
                    marker: { color: '#18181b' },
                  },
                ]}
                layout={{
                  title: { text: `PAMGuard 1/3-Octave Soundscape Bands (${cal ? 'dB re 1 uPa' : 'dBFS'})`, font: { size: 12 } },
                  xaxis: { title: 'Center Frequency (Hz)' },
                  yaxis: { title: 'Band Level (dB)' },
                }}
              />
            </div>
          </div>

          {/* PAMGuard Single-Click Waveform & Spectrum Inspector + Bearing-Time Display */}
          {activeClick && activeClick.waveform_snippet?.length > 0 && (
            <div className="panel p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
                <span className="text-xs font-semibold text-zinc-900">
                  PAMGuard Click Inspector — Click #{activeClick.id} @ {activeClick.time_sec}s ({activeClick.peak_freq_khz} kHz · {activeClick.type})
                </span>
                <div className="flex items-center gap-2 text-xs">
                  <button type="button" onClick={() => setSelectedClickIdx((i) => Math.max(0, i - 1))} className="btn-secondary px-2 py-0.5 text-[11px]">Prev</button>
                  <span className="font-mono text-[11px]">{selectedClickIdx + 1}/{clicks.clicks.length}</span>
                  <button type="button" onClick={() => setSelectedClickIdx((i) => Math.min(clicks.clicks.length - 1, i + 1))} className="btn-secondary px-2 py-0.5 text-[11px]">Next</button>
                </div>
              </div>
              <div className="grid gap-4 lg:grid-cols-3">
                <PlotlyChart
                  className="h-48 w-full"
                  data={[{ type: 'scatter', mode: 'lines', y: activeClick.waveform_snippet, line: { color: '#1d4ed8', width: 1.5 } }]}
                  layout={{ title: { text: 'Pulse Waveform (±1.2 ms)', font: { size: 11 } }, xaxis: { title: 'Sample' }, yaxis: { title: 'Amp' }, margin: { l: 40, r: 12, t: 28, b: 30 } }}
                />
                <PlotlyChart
                  className="h-48 w-full"
                  data={[{ type: 'scatter', mode: 'lines', x: activeClick.spectrum_khz, y: activeClick.spectrum_db, line: { color: '#18181b', width: 1.5 } }]}
                  layout={{ title: { text: 'Pulse Power Spectrum', font: { size: 11 } }, xaxis: { title: 'Freq (kHz)' }, yaxis: { title: 'Rel dB' }, margin: { l: 40, r: 12, t: 28, b: 30 } }}
                />
                <PlotlyChart
                  className="h-48 w-full"
                  data={[
                    bearingClicks.length > 0
                      ? { type: 'scatter', mode: 'markers', x: bearingClicks.map((c) => c.time_sec), y: bearingClicks.map((c) => c.bearing_deg), marker: { size: 6, color: '#059669' } }
                      : { type: 'histogram', x: clicks.clicks.map((c) => c.peak_freq_khz), marker: { color: '#52525b' } },
                  ]}
                  layout={
                    bearingClicks.length > 0
                      ? { title: { text: 'Bearing-Time Display (BTD)', font: { size: 11 } }, xaxis: { title: 'Time (s)' }, yaxis: { title: 'Bearing (deg)', range: [-95, 95] }, margin: { l: 44, r: 12, t: 28, b: 30 } }
                      : { title: { text: 'Click Peak Freq Histogram (Mono)', font: { size: 11 } }, xaxis: { title: 'kHz' }, yaxis: { title: 'Count' }, margin: { l: 40, r: 12, t: 28, b: 30 } }
                  }
                />
              </div>
            </div>
          )}

          {/* PAMGuard Generalised Power Law (GPL) + Baleen Detector */}
          {(gpl || baleen) && (
            <div className="grid gap-5 lg:grid-cols-2">
              {gpl && (
                <div className="panel p-4 space-y-2">
                  <div className="text-xs font-semibold text-zinc-900">
                    PAMGuard Generalised Power Law (GPL) Detector ({gpl.event_count} events · {gpl.fmin_hz}–{gpl.fmax_hz} Hz)
                  </div>
                  <PlotlyChart
                    className="h-48 w-full"
                    data={[{ type: 'scatter', mode: 'lines', x: gpl.gpl_curve.times, y: gpl.gpl_curve.db, line: { color: '#0f766e', width: 1.5 } }]}
                    layout={{ xaxis: { title: 'Time (s)' }, yaxis: { title: 'Whitened GPL (dB)' }, margin: { l: 44, r: 12, t: 12, b: 32 } }}
                  />
                </div>
              )}
              {baleen && (
                <div className="panel p-4 space-y-2">
                  <div className="text-xs font-semibold text-zinc-900">
                    Low-Frequency Baleen / Pinniped Moans ({baleen.moan_count}) · {baleen.fmin_hz}–{baleen.fmax_hz} Hz
                  </div>
                  {baleen.moans.length === 0 ? (
                    <p className="text-xs text-zinc-500">No low-frequency moans or 20 Hz pulses exceeded SNR threshold.</p>
                  ) : (
                    <div className="overflow-x-auto max-h-48">
                      <table className="w-full text-left text-xs">
                        <thead className="border-b border-zinc-200 text-zinc-500">
                          <tr><th className="py-1 pr-2">ID</th><th className="py-1 pr-2">Time (s)</th><th className="py-1 pr-2">Peak Hz</th><th className="py-1 pr-2">SNR</th><th className="py-1">Type</th></tr>
                        </thead>
                        <tbody className="divide-y divide-zinc-100 font-mono">
                          {baleen.moans.map((m) => (
                            <tr key={m.id}><td className="py-1 pr-2">#{m.id}</td><td className="py-1 pr-2">{m.start_sec}–{m.end_sec}</td><td className="py-1 pr-2">{m.peak_freq_hz}</td><td className="py-1 pr-2">{m.snr_db}</td><td className="py-1 font-sans text-teal-700">{m.call_type}</td></tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <div className="panel p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
              <span className="text-xs font-semibold text-zinc-900">
                Extracted Signature Whistles ({whistles.whistles.length}) · {whistles.num_clusters ?? 0} DTW Contour Cluster(s)
              </span>
              <span className="font-mono text-[11px] text-zinc-500">
                Ht={sc.temporal_entropy} · Hf={sc.spectral_entropy} · NDSI={sc.ndsi} · ADI={sc.adi} · AEI={sc.aei}
              </span>
            </div>
            {whistles.whistles.length === 0 ? (
              <p className="text-xs text-zinc-500">No tonal whistle contours exceeded SNR percentile threshold.</p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-zinc-200 text-zinc-500">
                    <tr>
                      <th className="py-2 pr-3 font-medium">ID</th>
                      <th className="py-2 pr-3 font-medium">DTW Cluster</th>
                      <th className="py-2 pr-3 font-medium">Time (s)</th>
                      <th className="py-2 pr-3 font-medium">Dur (ms)</th>
                      <th className="py-2 pr-3 font-medium">Start → End (Hz)</th>
                      <th className="py-2 pr-3 font-medium">Range</th>
                      <th className="py-2 pr-3 font-medium">Inflections</th>
                      <th className="py-2 font-medium">Contour Shape</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                    {whistles.whistles.map((w) => (
                      <tr key={w.id} className="hover:bg-zinc-50">
                        <td className="py-2 pr-3 text-zinc-900">#{w.id}</td>
                        <td className="py-2 pr-3"><span className="rounded bg-zinc-100 px-1.5 py-0.5 text-[10px] font-semibold text-zinc-800">C{w.cluster_id ?? 1}</span></td>
                        <td className="py-2 pr-3 text-zinc-600">{w.start_sec}–{w.end_sec}</td>
                        <td className="py-2 pr-3 text-zinc-600">{w.duration_ms}</td>
                        <td className="py-2 pr-3 text-zinc-900">{w.start_freq_hz} → {w.end_freq_hz}</td>
                        <td className="py-2 pr-3 text-zinc-600">{w.freq_range_hz} Hz</td>
                        <td className="py-2 pr-3 text-zinc-600">{w.inflections}</td>
                        <td className="py-2 font-sans font-medium text-blue-700">{w.sweep_shape}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
