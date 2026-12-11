import React, { useEffect, useState } from 'react'
import { Download, Loader2, Save, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function SentinelTab({ status, onRefreshStatus }) {
  const visionModels = status?.models?.vision_models || [
    { id: 'yolov8n.pt', label: 'yolov8n.pt (General Wildlife / Birds / Mammals Detector)', is_pose: false },
  ]

  const [modelPath, setModelPath] = useState(visionModels[0]?.id || 'yolov8n.pt')
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [conf, setConf] = useState(0.5)
  const [jobId, setJobId] = useState('')
  const [jobState, setJobState] = useState(null)
  const [error, setError] = useState('')
  const [saveClass, setSaveClass] = useState('stand')
  const [saveMsg, setSaveMsg] = useState('')
  const [fusion, setFusion] = useState(null)
  const [fusionLoading, setFusionLoading] = useState(false)

  useEffect(() => {
    if (!file) {
      setPreviewUrl('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreviewUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  useEffect(() => {
    if (!jobId || jobState?.status === 'completed' || jobState?.status === 'failed') return
    const timer = setInterval(async () => {
      try {
        const res = await fetch(`/api/vision/jobs/${jobId}`)
        const data = await res.json()
        setJobState(data)
      } catch {
        // retry
      }
    }, 900)
    return () => clearInterval(timer)
  }, [jobId, jobState?.status])

  const uploadCustomModel = async (ptFile) => {
    if (!ptFile) return
    setError('')
    try {
      const form = new FormData()
      form.append('file', ptFile)
      const res = await fetch('/api/vision/upload-model', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Model upload failed')
      setModelPath(json.saved_to)
      onRefreshStatus?.()
    } catch (err) {
      setError(err.message)
    }
  }

  const startScan = async () => {
    if (!file) return
    setError('')
    setSaveMsg('')
    setJobState({ status: 'running', progress: 0.05, message: 'Uploading video...' })
    try {
      const form = new FormData()
      form.append('file', file)
      form.append('conf', String(conf))
      form.append('model_path', modelPath)
      const res = await fetch('/api/vision/analyze', { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Failed to start scan')
      setJobId(json.job_id)
    } catch (err) {
      setError(err.message)
      setJobState(null)
    }
  }

  const saveToBehaviorDataset = async () => {
    if (!jobId) return
    setSaveMsg('')
    try {
      const res = await fetch(`/api/vision/jobs/${jobId}/save-behavior`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ behavior_class: saveClass }),
      })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Failed to save sequence')
      setSaveMsg(`Saved to ${json.saved_path}`)
      onRefreshStatus?.()
    } catch (err) {
      setError(err.message)
    }
  }

  const runAudioFusion = async () => {
    if (!jobId) return
    setFusionLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('bin_sec', '0.5')
      const res = await fetch(`/api/vision/jobs/${jobId}/fuse-audio`, { method: 'POST', body: form })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Audio-visual fusion failed')
      setFusion(json)
    } catch (err) {
      setError(err.message)
    } finally {
      setFusionLoading(false)
    }
  }

  const result = jobState?.result
  const behavior = result?.behavior
  const spatial = result?.spatial_summary
  const trajectory = result?.trajectory || []
  const isRunning = jobState?.status === 'running'

  return (
    <div className="space-y-5">
      <div className="panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold text-zinc-900">Optional Multimodal Sync</h2>
            <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10px] font-medium text-amber-700">Optional</span>
          </div>
          <p className="text-xs text-zinc-500">
            Attach a synchronized video to a deployment for YOLO/ByteTrack tracking, 2D trajectories, and locomotion analysis.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={modelPath}
            onChange={(e) => setModelPath(e.target.value)}
            className="input-field max-w-xs"
          >
            {visionModels.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>

          <label className="btn-secondary">
            <Upload className="h-3.5 w-3.5" />
            <span>Upload .pt</span>
            <input
              type="file"
              accept=".pt"
              className="hidden"
              onChange={(e) => uploadCustomModel(e.target.files?.[0])}
            />
          </label>

          <label className="btn-secondary">
            <Upload className="h-3.5 w-3.5" />
            <span>{file ? file.name : 'Select Video'}</span>
            <input
              type="file"
              accept=".mp4,.mov,.avi,.mkv"
              className="hidden"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null)
                setJobId('')
                setJobState(null)
                setError('')
              }}
            />
          </label>
          <label className="flex items-center gap-1.5 rounded-md border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-600">
            <span>Conf</span>
            <input
              type="number"
              min="0.1"
              max="0.95"
              step="0.05"
              value={conf}
              onChange={(e) => setConf(Number(e.target.value))}
              className="w-12 bg-transparent font-mono text-zinc-900 focus:outline-none"
            />
          </label>
          <button type="button" onClick={startScan} disabled={!file || isRunning} className="btn-primary">
            {isRunning && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {isRunning ? 'Tracking...' : 'Run Scan'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      {jobState?.status === 'failed' && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">
          {jobState.error || jobState.message}
        </div>
      )}

      {isRunning && (
        <div className="panel p-4 space-y-2">
          <div className="flex justify-between text-xs">
            <span className="text-zinc-600">{jobState.message}</span>
            <span className="font-mono tabular-nums text-zinc-900">{Math.round((jobState.progress || 0) * 100)}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
            <div
              className="h-full bg-zinc-900 transition-all duration-300"
              style={{ width: `${Math.round((jobState.progress || 0) * 100)}%` }}
            />
          </div>
        </div>
      )}

      {(previewUrl || result?.video_url) && (
        <div className="grid gap-5 lg:grid-cols-2">
          {previewUrl && (
            <div className="panel p-4">
              <div className="label-caps mb-2">Source Video</div>
              <video controls src={previewUrl} className="max-h-72 w-full rounded border border-zinc-200 bg-black" />
            </div>
          )}
          {result?.video_url && (
            <div className="panel p-4">
              <div className="mb-2 flex items-center justify-between">
                <span className="label-caps">Tracked Output ({result.model_used})</span>
                <a href={result.npy_url} className="btn-secondary">
                  <Download className="h-3.5 w-3.5" /> .NPY
                </a>
              </div>
              <video controls src={result.video_url} className="max-h-72 w-full rounded border border-zinc-200 bg-black" />
            </div>
          )}
        </div>
      )}

      {result && behavior && (
        <div className="space-y-5">
          <div className="grid gap-3 sm:grid-cols-5">
            <div className="panel p-3.5">
              <div className="label-caps">Dominant State</div>
              <div className="mt-1 text-xs font-semibold text-zinc-900">{behavior.dominant_state || 'None'}</div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Task / Engine</div>
              <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
                {result.model_task} · {behavior.mode}
              </div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Detections / Skeletons</div>
              <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">
                {result.detection_frames_harvested} / {result.skeletal_frames_harvested}
              </div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Mean Speed</div>
              <div className="mt-1 font-mono text-xs font-semibold tabular-nums text-zinc-900">
                {spatial?.mean_speed_per_sec ?? 0} norm/s
              </div>
            </div>
            <div className="panel p-3.5">
              <div className="label-caps">Track IDs</div>
              <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
                {result.unique_track_ids.length ? result.unique_track_ids.join(', ') : '—'}
              </div>
            </div>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            {trajectory.length > 0 && (
              <div className="panel p-4 lg:col-span-6">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      x: trajectory.map((p) => p.cx),
                      y: trajectory.map((p) => p.cy),
                      text: trajectory.map((p) => `t=${p.sec}s · ${p.label} (ID ${p.track_id ?? '-'})`),
                      line: { color: '#1d4ed8', width: 1.5 },
                      marker: { size: 4, color: '#18181b' },
                    },
                  ]}
                  layout={{
                    title: { text: '2D Spatial Movement Trajectory', font: { size: 12 } },
                    xaxis: { title: 'Normalized X', range: [0, 1] },
                    yaxis: { title: 'Normalized Y', range: [0, 1] },
                  }}
                />
              </div>
            )}

            {spatial && (
              <div className="panel p-4 lg:col-span-6">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'bar',
                      x: Object.keys(spatial.locomotion_summary),
                      y: Object.values(spatial.locomotion_summary),
                      marker: { color: '#18181b' },
                    },
                  ]}
                  layout={{
                    title: { text: 'Locomotion Velocity Breakdown (%)', font: { size: 12 } },
                    yaxis: { title: '%', range: [0, 100] },
                  }}
                />
              </div>
            )}
          </div>

          {behavior.timeline.length > 0 && (
            <div className="grid gap-5 lg:grid-cols-12">
              <div className="panel p-4 lg:col-span-8">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines+markers',
                      x: behavior.timeline.map((t) => t.start_sec),
                      y: behavior.timeline.map((t) => t.state_id),
                      text: behavior.timeline.map((t) => `${t.state_name} (${t.confidence}%)`),
                      hovertemplate: 't=%{x}s<br>%{text}<extra></extra>',
                      line: { shape: 'hv', color: '#18181b', width: 2 },
                      marker: { size: 5, color: '#1d4ed8' },
                    },
                  ]}
                  layout={{
                    title: { text: 'Temporal Behavior Timeline', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: {
                      tickvals: [0, 1, 2, 3],
                      ticktext: ['UPRIGHT', 'TRANSIT', 'PERCHED', 'RESTING'],
                      range: [-0.4, 3.4],
                    },
                  }}
                />
              </div>

              <div className="panel p-4 lg:col-span-4">
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'bar',
                      x: Object.keys(behavior.state_summary),
                      y: Object.values(behavior.state_summary),
                      marker: { color: '#18181b' },
                    },
                  ]}
                  layout={{
                    title: { text: 'State Distribution (%)', font: { size: 12 } },
                    yaxis: { title: '%', range: [0, 100] },
                  }}
                />
              </div>
            </div>
          )}

          {result.skeletal_frames_harvested > 0 && (
            <div className="panel p-4 flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="text-xs font-semibold text-zinc-900">Save Sequence to Behavior Dataset</div>
                <div className="text-[11px] text-zinc-500">
                  Store harvested <code className="font-mono">.npy</code> matrix under <code className="font-mono">behavior_data/</code> for LSTM training.
                </div>
              </div>
              <div className="flex items-center gap-2">
                <select value={saveClass} onChange={(e) => setSaveClass(e.target.value)} className="input-field">
                  <option value="stand">UPRIGHT</option>
                  <option value="walk">TRANSIT</option>
                  <option value="sit">PERCHED</option>
                  <option value="roll">RESTING</option>
                </select>
                <button type="button" onClick={saveToBehaviorDataset} className="btn-secondary">
                  <Save className="h-3.5 w-3.5" /> Save
                </button>
              </div>
              {saveMsg && <div className="w-full text-xs text-emerald-700">{saveMsg}</div>}
            </div>
          )}

          <div className="panel p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="text-xs font-semibold text-zinc-900">
                  Multimodal Audio-Visual Fusion
                </div>
                <div className="text-[11px] text-zinc-500">
                  Correlate acoustic vocal/burst energy in the video soundtrack with ByteTrack locomotion speed.
                </div>
              </div>
              <button
                type="button"
                onClick={runAudioFusion}
                disabled={fusionLoading}
                className="btn-secondary"
              >
                {fusionLoading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Correlate Audio &amp; Kinematics
              </button>
            </div>

            {fusion && !fusion.audio_available && (
              <p className="text-xs text-zinc-500">{fusion.note}</p>
            )}

            {fusion && fusion.audio_available && fusion.bins?.length > 0 && (
              <div className="space-y-2">
                <div className="font-mono text-[11px] text-zinc-600">
                  Audio SR: {fusion.sample_rate} Hz · Pearson r(RMS dB, Speed) ={' '}
                  {fusion.correlation_r !== null ? fusion.correlation_r : '—'}
                </div>
                <PlotlyChart
                  className="h-64 w-full"
                  data={[
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Audio RMS (dB)',
                      x: fusion.bins.map((b) => b.sec),
                      y: fusion.bins.map((b) => b.rms_db),
                      line: { color: '#1d4ed8', width: 1.5 },
                    },
                    {
                      type: 'scatter',
                      mode: 'lines',
                      name: 'Kinematic Speed',
                      yaxis: 'y2',
                      x: fusion.bins.map((b) => b.sec),
                      y: fusion.bins.map((b) => b.kinematic_speed),
                      line: { color: '#dc2626', width: 1.5 },
                    },
                  ]}
                  layout={{
                    title: { text: 'Synchronized Acoustic Energy vs. Locomotion Speed', font: { size: 12 } },
                    xaxis: { title: 'Time (s)' },
                    yaxis: { title: 'RMS (dB)' },
                    yaxis2: { title: 'Speed (norm/s)', overlaying: 'y', side: 'right' },
                    legend: { orientation: 'h', y: 1.15 },
                  }}
                />
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
