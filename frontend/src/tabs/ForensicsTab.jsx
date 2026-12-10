import React, { useEffect, useState } from 'react'
import { Download, Loader2, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function ForensicsTab({
  cmap,
  taxonId,
  taxonProfile,
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onFileChange = null,
}) {
  const [file, setFile] = useState(sharedFile || null)
  const [fmaxOverride, setFmaxOverride] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(cachedData || null)

  useEffect(() => {
    if (sharedFile) setFile(sharedFile)
  }, [sharedFile])

  useEffect(() => {
    if (cachedData) setData(cachedData)
  }, [cachedData])

  const runForensics = async (selectedFile) => {
    const f = selectedFile || file
    if (!f) return
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', f)
      form.append('taxon_id', taxonId)
      if (fmaxOverride) form.append('fmax', String(fmaxOverride))
      form.append('cmap', cmap)
      const res = await fetch('/api/analyze/forensics', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Forensics failed')
      setData(json)
      onCacheUpdate?.(json)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const praat = data?.praat || (data?.kind === 'npz' ? data : null)
  const ps = praat?.summary

  return (
    <div className="space-y-5">
      <div className="panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-zinc-900">
            Acoustic &amp; Praat Forensics · {taxonProfile?.name || taxonId}
          </h2>
          <p className="text-xs text-zinc-500">
            Waveform, Mel-spectrogram, MFCCs, Spectral Bandwidth &amp; Flatness, Pitch (F0), HNR, Intensity, and Formants (F1–F3). Accepts audio, video, or <code className="font-mono">*_omni.npz</code>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <label className="flex items-center gap-1.5 rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-600">
            <span>Max Hz</span>
            <input
              type="number"
              placeholder={String(taxonProfile?.fmax ?? 16000)}
              value={fmaxOverride}
              onChange={(e) => setFmaxOverride(e.target.value)}
              className="w-16 bg-transparent font-mono text-zinc-900 focus:outline-none"
            />
          </label>
          <label className="btn-secondary">
            <Upload className="h-3.5 w-3.5" />
            <span>{file ? file.name : 'Select Audio / Video / .npz'}</span>
            <input
              type="file"
              accept=".wav,.mp3,.ogg,.flac,.mp4,.mov,.avi,.npz"
              className="hidden"
              onChange={(e) => {
                const picked = e.target.files?.[0] || null
                setFile(picked)
                if (picked) {
                  onFileChange?.(picked)
                  runForensics(picked)
                }
              }}
            />
          </label>
          <button type="button" onClick={() => runForensics()} disabled={!file || loading} className="btn-primary">
            {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            Compute
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {data && (
        <div className="space-y-5">
          {ps && (
            <div className="panel p-4 flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="label-caps">Praat Acoustic Assessment ({taxonId})</div>
                <div className="mt-1 text-xs font-semibold text-zinc-900">
                  {ps.hnr_classification} — <span className="font-normal text-zinc-600">{ps.hnr_insight}</span>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <a href={`/api/forensics/jobs/${data.job_id}/report`} className="btn-secondary">
                  <Download className="h-3.5 w-3.5" /> Report (.txt)
                </a>
                <a href={`/api/forensics/jobs/${data.job_id}/textgrid`} className="btn-secondary">
                  <Download className="h-3.5 w-3.5" /> Praat (.TextGrid)
                </a>
                <a href={`/api/forensics/jobs/${data.job_id}/npz`} className="btn-primary">
                  <Download className="h-3.5 w-3.5" /> Omni Matrix (.npz)
                </a>
              </div>
            </div>
          )}

          {data.metrics && (
            <div className="grid gap-3 sm:grid-cols-4 lg:grid-cols-8">
              {[
                ['Duration', `${data.metrics.duration_sec} s`],
                ['Sample Rate', `${data.metrics.sample_rate} Hz`],
                ['Band', `${data.metrics.fmin_hz}–${data.metrics.fmax_hz}`],
                ['RMS Level', `${data.metrics.rms_db} dB`],
                ['Dom Freq', `${data.metrics.dominant_freq_hz} Hz`],
                ['Centroid', `${data.metrics.mean_centroid_hz} Hz`],
                ['Bandwidth', `${data.metrics.mean_bandwidth_hz} Hz`],
                ['Flatness', data.metrics.mean_flatness],
              ].map(([label, val]) => (
                <div key={label} className="panel p-3">
                  <div className="label-caps">{label}</div>
                  <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">{val}</div>
                </div>
              ))}
            </div>
          )}

          {ps && (
            <div className="grid gap-3 sm:grid-cols-4 lg:grid-cols-8">
              {[
                ['Avg Pitch (F0)', `${ps.avg_pitch_hz} Hz`],
                ['Peak Pitch (F0)', `${ps.peak_pitch_hz} Hz`],
                ['Voiced Frames', `${ps.voiced_percentage}%`],
                ['Peak Intensity', `${ps.peak_intensity_db} dB`],
                ['Harmonicity (HNR)', `${ps.avg_hnr_db} dB`],
                ['Avg Formant F1', `${ps.avg_f1_hz} Hz`],
                ['Jitter / Shimmer', `${ps.jitter_local_pct ?? 0}% / ${ps.shimmer_local_pct ?? 0}%`],
                ['LTAS Slope', `${ps.ltas_slope_db ?? 0} dB`],
              ].map(([label, val]) => (
                <div key={label} className="panel p-3">
                  <div className="label-caps">{label}</div>
                  <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">{val}</div>
                </div>
              ))}
            </div>
          )}

          {praat?.contours && (
            <div className="grid gap-5 lg:grid-cols-2">
              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      name: 'Pitch F0 (Hz)',
                      x: praat.contours.pitch.times,
                      y: praat.contours.pitch.hz,
                      line: { color: '#1d4ed8', width: 1.5 },
                      marker: { size: 3 },
                      connectgaps: false,
                    },
                  ]}
                  layout={{
                    title: { text: 'Praat Pitch Contour (F0)', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'Frequency (Hz)' },
                  }}
                />
              </div>

              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'F1',
                      x: praat.contours.formants.times,
                      y: praat.contours.formants.f1,
                      line: { color: '#18181b', width: 1.5 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'F2',
                      x: praat.contours.formants.times,
                      y: praat.contours.formants.f2,
                      line: { color: '#1d4ed8', width: 1.2 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'F3',
                      x: praat.contours.formants.times,
                      y: praat.contours.formants.f3,
                      line: { color: '#0f766e', width: 1.2 },
                    },
                  ]}
                  layout={{
                    title: { text: 'Vocal Tract Formants (F1 / F2 / F3)', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'Frequency (Hz)' },
                    legend: { orientation: 'h', y: 1.12 },
                  }}
                />
              </div>

              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Intensity (dB)',
                      x: praat.contours.intensity.times,
                      y: praat.contours.intensity.db,
                      line: { color: '#b45309', width: 1.5 },
                    },
                  ]}
                  layout={{
                    title: { text: 'Praat Intensity (Loudness dB)', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'dB' },
                  }}
                />
              </div>

              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'HNR (dB)',
                      x: praat.contours.hnr.times,
                      y: praat.contours.hnr.db,
                      line: { color: '#6d28d9', width: 1.5 },
                      connectgaps: false,
                    },
                  ]}
                  layout={{
                    title: { text: 'Harmonics-to-Noise Ratio (HNR)', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'HNR (dB)' },
                  }}
                />
              </div>
            </div>
          )}

          {data.waveform && (
            <div className="grid gap-5 lg:grid-cols-2">
              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      x: data.waveform.times,
                      y: data.waveform.amplitudes,
                      line: { color: '#1d4ed8', width: 1 },
                    },
                  ]}
                  layout={{
                    title: { text: 'Waveform', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'Amplitude' },
                  }}
                />
              </div>

              <div className="panel p-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      x: data.spectral_centroid.times,
                      y: data.spectral_centroid.hz,
                      line: { color: '#b45309', width: 1.5 },
                    },
                  ]}
                  layout={{
                    title: { text: 'Spectral Centroid', font: { size: 12 } },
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
                      type: 'heatmap',
                      x: data.mel_spectrogram.times,
                      y: data.mel_spectrogram.freqs,
                      z: data.mel_spectrogram.z,
                      colorscale: 'Greys',
                    },
                  ]}
                  layout={{
                    title: { text: 'Mel-Spectrogram', font: { size: 12 } },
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
                      type: 'heatmap',
                      x: data.mfcc.times,
                      y: data.mfcc.coeffs,
                      z: data.mfcc.z,
                      colorscale: 'RdBu',
                    },
                  ]}
                  layout={{
                    title: { text: 'MFCCs (1–13)', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                  }}
                />
              </div>
            </div>
          )}

          {data.composite_image_b64 && (
            <div className="panel p-4">
              <div className="label-caps mb-2">Composite Sheet</div>
              <img src={data.composite_image_b64} alt="Forensic Composite" className="w-full rounded border border-zinc-200" />
            </div>
          )}

          {data.report && (
            <div className="panel p-4">
              <div className="label-caps mb-2">Bioacoustic Analysis Report</div>
              <pre className="overflow-x-auto rounded border border-zinc-200 bg-zinc-50 p-3 font-mono text-[11px] leading-relaxed text-zinc-800">
                {data.report}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
