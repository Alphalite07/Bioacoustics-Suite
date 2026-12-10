import React, { useState } from 'react'
import { Download, Loader2, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function BatchTab({ taxonId, taxonProfile }) {
  const [mode, setMode] = useState('upload')
  const [files, setFiles] = useState([])
  const [folderPath, setFolderPath] = useState('')
  const [recursive, setRecursive] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [data, setData] = useState(null)

  const handleRun = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('taxon_id', taxonId)
      if (mode === 'upload') {
        for (const f of files) form.append('files', f)
      } else {
        form.append('folder_path', folderPath)
        form.append('recursive', String(recursive))
      }
      const res = await fetch('/api/analyze/batch', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Batch scan failed')
      setData(json)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const downloadCsv = () => {
    if (!data?.results?.length) return
    const cols = [
      'file',
      'taxon',
      'duration_sec',
      'sample_rate',
      'prediction',
      'pred_conf',
      'match_class',
      'best_match',
      'match_score',
      'hnr_class',
      'avg_pitch_hz',
      'peak_pitch_hz',
      'voiced_pct',
      'peak_intensity_db',
      'avg_hnr_db',
      'avg_f1_hz',
    ]
    const rows = [cols.join(','), ...data.results.map((r) => cols.map((c) => `"${r[c] ?? ''}"`).join(','))]
    const blob = new Blob([rows.join('\n')], { type: 'text/csv' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'bioacoustics_dataset.csv'
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-5">
      <form onSubmit={handleRun} className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              Batch Processor · {taxonProfile?.name || taxonId}
            </h2>
            <p className="text-xs text-zinc-500">
              Processes .wav/.mp3/.flac/.ogg recordings with classification, baseline matching, and Praat extraction.
            </p>
          </div>
          <div className="inline-flex rounded-md border border-zinc-200 bg-zinc-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setMode('upload')}
              className={`rounded px-3 py-1 font-medium cursor-pointer ${
                mode === 'upload' ? 'bg-white text-zinc-900 shadow-xs' : 'text-zinc-500'
              }`}
            >
              File Upload
            </button>
            <button
              type="button"
              onClick={() => setMode('folder')}
              className={`rounded px-3 py-1 font-medium cursor-pointer ${
                mode === 'folder' ? 'bg-white text-zinc-900 shadow-xs' : 'text-zinc-500'
              }`}
            >
              Directory Path
            </button>
          </div>
        </div>

        {mode === 'upload' ? (
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50 p-6 text-center hover:border-zinc-500">
            <Upload className="mb-2 h-4 w-4 text-zinc-500" />
            <span className="text-xs font-medium text-zinc-800">
              {files.length ? `${files.length} audio file(s) selected` : 'Select multiple .wav, .mp3, .flac, or .ogg files'}
            </span>
            <input
              type="file"
              multiple
              accept=".wav,.mp3,.flac,.ogg"
              className="hidden"
              onChange={(e) => setFiles(Array.from(e.target.files || []))}
            />
          </label>
        ) : (
          <div className="grid gap-3 sm:grid-cols-12 items-center">
            <input
              type="text"
              placeholder="e.g. X:\Audio\Avian_And_Marine_Recordings"
              value={folderPath}
              onChange={(e) => setFolderPath(e.target.value)}
              className="input-field sm:col-span-9 font-mono"
            />
            <label className="sm:col-span-3 flex items-center gap-2 text-xs text-zinc-700 cursor-pointer">
              <input
                type="checkbox"
                checked={recursive}
                onChange={(e) => setRecursive(e.target.checked)}
                className="h-3.5 w-3.5 accent-zinc-900"
              />
              Include subfolders
            </label>
          </div>
        )}

        <div className="flex justify-end">
          <button
            type="submit"
            disabled={loading || (mode === 'upload' ? files.length === 0 : !folderPath.trim())}
            className="btn-primary"
          >
            {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {loading ? 'Processing...' : 'Run Batch'}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {data && (
        <div className="space-y-5">
          <div className="grid gap-5 lg:grid-cols-3">
            <div className="panel p-4">
              <PlotlyChart
                className="h-60 w-full"
                data={[
                  {
                    type: 'bar',
                    x: Object.keys(data.prediction_distribution),
                    y: Object.values(data.prediction_distribution),
                    marker: { color: '#18181b' },
                  },
                ]}
                layout={{ title: { text: 'Classifier Predictions', font: { size: 12 } } }}
              />
            </div>
            <div className="panel p-4">
              <PlotlyChart
                className="h-60 w-full"
                data={[
                  {
                    type: 'bar',
                    x: Object.keys(data.match_distribution),
                    y: Object.values(data.match_distribution),
                    marker: { color: '#1d4ed8' },
                  },
                ]}
                layout={{ title: { text: 'Structural Match Class', font: { size: 12 } } }}
              />
            </div>
            <div className="panel p-4">
              <PlotlyChart
                className="h-60 w-full"
                data={[
                  {
                    type: 'bar',
                    x: Object.keys(data.hnr_distribution || {}),
                    y: Object.values(data.hnr_distribution || {}),
                    marker: { color: '#0f766e' },
                  },
                ]}
                layout={{ title: { text: 'Praat HNR Tonality', font: { size: 12 } } }}
              />
            </div>
          </div>

          {data.actogram && data.actogram.dates.length > 0 && (
            <div className="panel p-4">
              <div className="mb-2 flex flex-wrap items-center justify-between text-xs">
                <span className="font-semibold text-zinc-900">Diel &amp; Lunar Activity Actogram</span>
                <span className="font-mono text-[11px] text-zinc-500">
                  Day: {data.actogram.daytime_total} · Night: {data.actogram.nighttime_total} · Lunar Illum: {(data.actogram.mean_lunar_illumination * 100).toFixed(0)}%
                </span>
              </div>
              <PlotlyChart
                className="h-48 w-full"
                data={[
                  {
                    type: 'heatmap',
                    x: data.actogram.hours,
                    y: data.actogram.dates,
                    z: data.actogram.matrix,
                    colorscale: 'YlGnBu',
                  },
                ]}
                layout={{
                  xaxis: { title: 'Hour of Day (UTC)', dtick: 2 },
                  yaxis: { title: 'Date' },
                }}
              />
            </div>
          )}

          <div className="panel p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2.5">
              <span className="text-xs font-semibold text-zinc-900">
                Results ({data.total_processed} files{data.errors?.length ? `, ${data.errors.length} errors` : ''})
              </span>
              <div className="flex flex-wrap items-center gap-2">
                <a href="/api/batch/dictionary" className="btn-secondary">
                  <Download className="h-3.5 w-3.5" /> Dictionary (.md)
                </a>
                {data.batch_id && (
                  <>
                    <a href={`/api/batch/jobs/${data.batch_id}/report`} className="btn-secondary">
                      <Download className="h-3.5 w-3.5" /> Report (.txt)
                    </a>
                    <a href={`/api/batch/jobs/${data.batch_id}/npz-zip`} className="btn-secondary">
                      <Download className="h-3.5 w-3.5" /> Omni .NPZ ZIP
                    </a>
                  </>
                )}
                <button type="button" onClick={downloadCsv} className="btn-primary">
                  <Download className="h-3.5 w-3.5" /> Export CSV
                </button>
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-200 text-zinc-500">
                  <tr>
                    <th className="py-2 pr-3 font-medium">File</th>
                    <th className="py-2 pr-3 font-medium">Dur</th>
                    <th className="py-2 pr-3 font-medium">Pred</th>
                    <th className="py-2 pr-3 font-medium">Match</th>
                    <th className="py-2 pr-3 font-medium">HNR Class</th>
                    <th className="py-2 pr-3 font-medium">Avg F0</th>
                    <th className="py-2 pr-3 font-medium">Voiced</th>
                    <th className="py-2 pr-3 font-medium">HNR</th>
                    <th className="py-2 pr-3 font-medium">Peak dB</th>
                    <th className="py-2 font-medium">Avg F1</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                  {data.results.map((r, i) => (
                    <tr key={i} className="hover:bg-zinc-50">
                      <td className="py-2 pr-3 text-zinc-900">{r.file}</td>
                      <td className="py-2 pr-3 text-zinc-600">{r.duration_sec}s</td>
                      <td className="py-2 pr-3 font-semibold text-zinc-900">
                        {r.prediction} ({r.pred_conf}%)
                      </td>
                      <td className="py-2 pr-3 text-blue-700">
                        {r.match_class} ({r.match_score}%)
                      </td>
                      <td className="py-2 pr-3 text-zinc-700">{r.hnr_class}</td>
                      <td className="py-2 pr-3 text-zinc-600">{r.avg_pitch_hz} Hz</td>
                      <td className="py-2 pr-3 text-zinc-600">{r.voiced_pct}%</td>
                      <td className="py-2 pr-3 text-zinc-600">{r.avg_hnr_db}</td>
                      <td className="py-2 pr-3 text-zinc-600">{r.peak_intensity_db}</td>
                      <td className="py-2 text-zinc-600">{r.avg_f1_hz} Hz</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
