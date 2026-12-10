import React, { useEffect, useState } from 'react'
import { ArrowRight, Download, Loader2, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'
import Galaxy3D from '../components/Galaxy3D'

export default function AnalyzerTab({
  cmap,
  taxonId,
  taxonProfile,
  modelReady,
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onFileChange = null,
  onSendToAplose = null,
}) {
  const [file, setFile] = useState(sharedFile || null)
  const [silenceThresh, setSilenceThresh] = useState(25)
  const [minLength, setMinLength] = useState(0.15)
  const [minConf, setMinConf] = useState(0)
  const [fmaxOverride, setFmaxOverride] = useState('')
  const [reduceNoise, setReduceNoise] = useState(true)
  const [imageMode, setImageMode] = useState('auto')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(cachedData || null)
  const [selectedSegIdx, setSelectedSegIdx] = useState(0)
  const [pca, setPca] = useState(cachedData?.pca || null)

  useEffect(() => {
    if (sharedFile) setFile(sharedFile)
  }, [sharedFile])

  useEffect(() => {
    if (cachedData) {
      setResult(cachedData)
      setPca(cachedData.pca || null)
      setSelectedSegIdx(0)
    }
  }, [cachedData])

  useEffect(() => {
    if (!taxonProfile) return
    setSilenceThresh(taxonProfile.silence_thresh_db ?? 25)
    setMinLength(taxonProfile.min_length_sec ?? 0.15)
  }, [taxonProfile?.id])

  const handleAnalyze = async (e) => {
    e?.preventDefault()
    if (!file) return
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('taxon_id', taxonId)
      form.append('silence_thresh', String(silenceThresh))
      form.append('min_length', String(minLength))
      form.append('min_conf', String(minConf))
      form.append('reduce_noise', String(reduceNoise))
      if (fmaxOverride) form.append('fmax', String(fmaxOverride))
      form.append('cmap', cmap)
      form.append('image_mode', imageMode)

      const res = await fetch('/api/analyze/media', { method: 'POST', body: form })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Analysis failed')
      setResult(data)
      onCacheUpdate?.(data)
      setSelectedSegIdx(0)
      setPca(data.pca)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const seg = result?.segments?.[selectedSegIdx]
    if (!seg?.features) return
    fetch('/api/pca', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        taxon_id: taxonId,
        target_features: seg.features,
        label: `SEG ${String(seg.id).padStart(3, '0')} (${seg.pred_label.toUpperCase()})`,
      }),
    })
      .then((r) => r.json())
      .then((d) => setPca(d))
      .catch(() => {})
  }, [selectedSegIdx, result, taxonId])

  const selectedSeg = result?.segments?.[selectedSegIdx]

  return (
    <div className="space-y-5">
      {!modelReady && (
        <div className="rounded-md border border-zinc-300 bg-white px-4 py-2.5 text-xs text-zinc-700">
          {taxonProfile?.id ? (
            <>
              Active profile: <span className="font-mono">{taxonId}</span>. Upload reference samples and train a classifier under <strong>Models &amp; Data</strong> for supervised predictions (zero-shot matching activates automatically once baselines are uploaded).
            </>
          ) : (
            <>Upload samples and train a classifier under <strong>Models &amp; Data</strong> to enable classification.</>
          )}
        </div>
      )}

      <form onSubmit={handleAnalyze} className="panel p-5">
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <div className="label-caps mb-2">
              Input Media · {taxonProfile?.name || taxonId}
            </div>
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50 px-4 py-6 text-center transition-colors hover:border-zinc-500">
              <Upload className="mb-2 h-4 w-4 text-zinc-500" />
              <span className="text-xs font-medium text-zinc-800">
                {file ? file.name : 'Select .wav, .mp3, .flac, .mp4, .mov, .avi, .png, .jpg'}
              </span>
              <span className="mt-1 font-mono text-[11px] text-zinc-500">
                {file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : 'Click to browse local file'}
              </span>
              <input
                type="file"
                accept=".wav,.mp3,.ogg,.flac,.mp4,.mov,.avi,.mkv,.png,.jpg,.jpeg,.webp"
                className="hidden"
                onChange={(e) => {
                  const picked = e.target.files?.[0] || null
                  setFile(picked)
                  if (picked && !picked.name.match(/\.(png|jpg|jpeg|webp)$/i)) onFileChange?.(picked)
                  setResult(null)
                  setError('')
                }}
              />
            </label>
            <div className="mt-2 flex items-center justify-between text-[11px] text-zinc-500">
              <span>Image classifier mode:</span>
              <select value={imageMode} onChange={(e) => setImageMode(e.target.value)} className="rounded border border-zinc-300 bg-white px-2 py-0.5 text-[11px] text-zinc-800">
                <option value="auto">Auto (Spectrogram / Photo)</option>
                <option value="visual">Dolphin / Wildlife Photo ID</option>
                <option value="acoustic">Acoustic Spectrogram</option>
              </select>
            </div>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:col-span-7">
            <div>
              <div className="mb-1.5 flex justify-between text-xs">
                <span className="text-zinc-600">Silence Threshold</span>
                <span className="font-mono tabular-nums text-zinc-900">{silenceThresh} dB</span>
              </div>
              <input
                type="range"
                min="10"
                max="55"
                value={silenceThresh}
                onChange={(e) => setSilenceThresh(Number(e.target.value))}
                className="w-full accent-zinc-900"
              />
            </div>

            <div>
              <div className="mb-1.5 flex justify-between text-xs">
                <span className="text-zinc-600">Min Call / Syllable Length</span>
                <span className="font-mono tabular-nums text-zinc-900">{minLength.toFixed(2)} s</span>
              </div>
              <input
                type="range"
                min="0.03"
                max="1.5"
                step="0.01"
                value={minLength}
                onChange={(e) => setMinLength(Number(e.target.value))}
                className="w-full accent-zinc-900"
              />
            </div>

            <div>
              <div className="mb-1.5 flex justify-between text-xs">
                <span className="text-zinc-600">Min Match Confidence</span>
                <span className="font-mono tabular-nums text-zinc-900">{minConf}%</span>
              </div>
              <input
                type="range"
                min="0"
                max="100"
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value))}
                className="w-full accent-zinc-900"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Max Freq (Hz)</span>
                <input
                  type="number"
                  placeholder={String(taxonProfile?.fmax ?? 16000)}
                  value={fmaxOverride}
                  onChange={(e) => setFmaxOverride(e.target.value)}
                  className="input-field w-full font-mono"
                />
              </label>
              <label className="panel-muted flex items-center justify-between px-2.5 py-1.5 text-[11px] text-zinc-700 cursor-pointer self-end">
                <span>Denoise</span>
                <input
                  type="checkbox"
                  checked={reduceNoise}
                  onChange={(e) => setReduceNoise(e.target.checked)}
                  className="h-3.5 w-3.5 accent-zinc-900"
                />
              </label>
            </div>

            <div className="sm:col-span-2 flex justify-end pt-1">
              <button type="submit" disabled={!file || loading} className="btn-primary">
                {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                {loading ? 'Analyzing...' : 'Run Analysis'}
              </button>
            </div>
          </div>
        </div>
      </form>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {result?.kind === 'image' && (
        <div className="space-y-5">
          <div className="grid gap-5 lg:grid-cols-12">
            <div className="panel p-4 lg:col-span-4 space-y-3">
              <div className="label-caps">Input Spectrogram</div>
              <img src={result.image_b64} alt="Target" className="w-full rounded border border-zinc-200" />
              {result.analysis.match_image_b64 && (
                <div className="panel-muted p-3">
                  <div className="mb-2 text-[11px] text-zinc-600">
                    Nearest Baseline: <strong className="text-zinc-900">{result.analysis.match_name}</strong> ({result.analysis.match_label} · {result.analysis.match_conf}%)
                  </div>
                  <img src={result.analysis.match_image_b64} alt="Match" className="h-28 w-full rounded border border-zinc-200 bg-white object-contain" />
                </div>
              )}
            </div>

            <div className="panel p-4 lg:col-span-8">
              <div className="mb-3 flex items-baseline justify-between border-b border-zinc-100 pb-2.5">
                <span className="text-sm font-semibold text-zinc-900">
                  Predicted Class: {result.analysis.pred_label.toUpperCase()}
                </span>
                <span className="font-mono text-xs tabular-nums text-zinc-600">
                  {result.analysis.pred_conf}% · {result.analysis.inference_mode}
                </span>
              </div>
              {Object.keys(result.analysis.prob_dict || {}).length > 0 ? (
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'bar',
                      orientation: 'h',
                      x: Object.values(result.analysis.prob_dict),
                      y: Object.keys(result.analysis.prob_dict).map((k) => k.toUpperCase()),
                      marker: { color: '#18181b' },
                    },
                  ]}
                  layout={{ xaxis: { title: 'Confidence (%)', range: [0, 100] } }}
                />
              ) : (
                <div className="py-12 text-center text-xs text-zinc-500">
                  No classes configured yet. Create classes and upload samples in <strong>Models &amp; Data</strong>.
                </div>
              )}
            </div>
          </div>
          <Galaxy3D pca={pca} />
        </div>
      )}

      {result && result.kind !== 'image' && (
        <div className="space-y-5">
          <div className="grid gap-3 sm:grid-cols-5">
            <div className="panel p-3.5">
              <div className="label-caps">Length / Nyquist</div>
              <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-900">
                {result.duration}s · {(result.nyquist_hz / 1000).toFixed(1)} kHz
              </div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Segments</div>
              <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-900">{result.segment_count}</div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Call Rate</div>
              <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-900">{result.call_rate_hz} /s</div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Mean ICI</div>
              <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-900">
                {result.mean_ici_sec !== null ? `${result.mean_ici_sec} s` : '—'}
              </div>
            </div>
            <div className="panel flex flex-wrap items-center gap-1.5 p-3">
              <a href={`/api/media/jobs/${result.job_id}/csv`} className="btn-secondary flex-1">
                <Download className="h-3.5 w-3.5" /> CSV
              </a>
              <a href={`/api/media/jobs/${result.job_id}/textgrid`} className="btn-secondary flex-1" title="Praat TextGrid">
                <Download className="h-3.5 w-3.5" /> TextGrid
              </a>
              <a href={`/api/media/jobs/${result.job_id}/zip`} className="btn-primary flex-1">
                <Download className="h-3.5 w-3.5" /> ZIP
              </a>
              {onSendToAplose && file && (
                <button
                  type="button"
                  onClick={async () => {
                    await fetch('/api/aplose/campaigns/default_campaign/import-detections', {
                      method: 'POST',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ source_kind: 'media', job_id: result.job_id, dataset: 'slicer' }),
                    })
                    onSendToAplose({ file, campaign: 'default_campaign' })
                  }}
                  className="btn-secondary w-full mt-1"
                >
                  <ArrowRight className="h-3.5 w-3.5" /> Verify in APLOSE
                </button>
              )}
            </div>
          </div>

          <div className="panel p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-2.5">
              <span className="text-xs font-semibold text-zinc-900">Acoustic Timeline ({result.taxon})</span>
              <audio controls src={result.clean_audio_b64} className="h-8 max-w-sm" />
            </div>
            <img src={result.timeline_image_b64} alt="Master Timeline" className="w-full rounded border border-zinc-200" />
            <PlotlyChart
              className="h-44 w-full"
              data={[
                {
                  type: 'scatter',
                  mode: 'lines',
                  x: result.waveform.times,
                  y: result.waveform.amplitudes,
                  line: { color: '#1d4ed8', width: 1 },
                },
              ]}
              layout={{
                margin: { l: 48, r: 16, t: 16, b: 36 },
                xaxis: { title: 'Time (s)' },
                yaxis: { title: 'Amplitude' },
              }}
            />
          </div>

          {result.segments.length === 0 ? (
            <div className="panel p-6 text-center text-xs text-zinc-600">
              No segments matched the current thresholds.
            </div>
          ) : (
            <div className="grid gap-5 lg:grid-cols-12">
              <div className="panel p-3 lg:col-span-5 max-h-[540px] overflow-y-auto divide-y divide-zinc-100">
                <div className="label-caps px-2 pb-2">Segments ({result.segments.length})</div>
                {result.segments.map((seg, idx) => {
                  const active = idx === selectedSegIdx
                  return (
                    <button
                      key={seg.id}
                      type="button"
                      onClick={() => setSelectedSegIdx(idx)}
                      className={`w-full px-2.5 py-2.5 text-left transition-colors cursor-pointer ${
                        active ? 'bg-zinc-100' : 'hover:bg-zinc-50'
                      }`}
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono tabular-nums text-zinc-500">
                          #{String(seg.id).padStart(3, '0')} · {seg.start_sec}–{seg.end_sec}s
                        </span>
                        <span className="font-mono font-semibold text-zinc-900">
                          {seg.pred_label.toUpperCase()} ({seg.pred_conf}%)
                        </span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-zinc-500">
                        Match: {seg.match_label} · {seg.match_name} ({seg.match_conf}%)
                      </div>
                    </button>
                  )
                })}
              </div>

              {selectedSeg && (
                <div className="panel p-4 lg:col-span-7 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2.5">
                    <div>
                      <div className="text-xs font-semibold text-zinc-900">
                        Segment #{String(selectedSeg.id).padStart(3, '0')}
                      </div>
                      <div className="font-mono text-[11px] tabular-nums text-zinc-500">
                        {selectedSeg.start_sec}s → {selectedSeg.end_sec}s ({selectedSeg.duration}s)
                      </div>
                    </div>
                    <audio controls src={selectedSeg.audio_b64} className="h-8" />
                  </div>

                  <div className="grid gap-4 sm:grid-cols-2">
                    <div className="panel-muted p-2.5">
                      <div className="mb-1.5 text-[11px] font-medium text-zinc-500">Segment Spectrogram</div>
                      <img src={selectedSeg.spectrogram_b64} alt="Segment" className="h-40 w-full rounded border border-zinc-200 bg-white object-contain" />
                    </div>
                    <div className="panel-muted p-2.5">
                      <div className="mb-1.5 text-[11px] font-medium text-zinc-500">
                        Baseline: {selectedSeg.match_name} ({selectedSeg.match_conf}%)
                      </div>
                      {selectedSeg.match_image_b64 ? (
                        <img src={selectedSeg.match_image_b64} alt="Baseline" className="h-40 w-full rounded border border-zinc-200 bg-white object-contain" />
                      ) : (
                        <div className="flex h-40 items-center justify-center text-xs text-zinc-400">
                          No baseline image
                        </div>
                      )}
                    </div>
                  </div>

                  {selectedSeg.praat && (
                    <div className="grid grid-cols-3 gap-2 sm:grid-cols-6">
                      {[
                        ['F0 Avg', `${selectedSeg.praat.avg_pitch_hz} Hz`],
                        ['Voiced', `${selectedSeg.praat.voiced_percentage}%`],
                        ['HNR', `${selectedSeg.praat.avg_hnr_db} dB`],
                        ['Peak dB', `${selectedSeg.praat.peak_intensity_db}`],
                        ['Avg F1', `${selectedSeg.praat.avg_f1_hz} Hz`],
                        ['Tonality', selectedSeg.praat.hnr_classification],
                      ].map(([k, v]) => (
                        <div key={k} className="panel-muted px-2.5 py-2">
                          <div className="text-[10px] uppercase text-zinc-500">{k}</div>
                          <div className="font-mono text-[11px] font-semibold tabular-nums text-zinc-900">{v}</div>
                        </div>
                      ))}
                    </div>
                  )}

                  {Object.keys(selectedSeg.prob_dict || {}).length > 0 ? (
                    <PlotlyChart
                      className="h-52 w-full"
                      data={[
                        {
                          type: 'bar',
                          orientation: 'h',
                          x: Object.values(selectedSeg.prob_dict),
                          y: Object.keys(selectedSeg.prob_dict).map((k) => k.toUpperCase()),
                          marker: { color: '#18181b' },
                        },
                      ]}
                      layout={{
                        title: { text: `Class Probabilities (${selectedSeg.pred_label.toUpperCase()})`, font: { size: 12 } },
                        xaxis: { title: 'Confidence (%)', range: [0, 100] },
                      }}
                    />
                  ) : (
                    <div className="panel-muted p-4 text-center text-xs text-zinc-500">
                      No classes configured yet. Segmentation, audio playback, and Praat metrics are active; add classes in <strong>Models &amp; Data</strong> to classify segments.
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          <Galaxy3D pca={pca} />
        </div>
      )}
    </div>
  )
}
