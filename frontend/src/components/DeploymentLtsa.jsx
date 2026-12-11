import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Loader2, Play, Video } from 'lucide-react'
import PlotlyChart from './PlotlyChart'

const COLORSCALES = {
  gray: 'Greys',
  viridis: 'Viridis',
  inferno: 'Hot',
  magma: 'Hot',
  plasma: 'Portland',
  coolwarm: 'RdBu',
}

export default function DeploymentLtsa({
  projectId,
  projectRevision = 0,
  cmap,
  onSendToDolphin,
  onSendToAplose,
}) {
  const [jobId, setJobId] = useState('')
  const [job, setJob] = useState(null)
  const [ltsa, setLtsa] = useState(null)
  const [slice, setSlice] = useState(null)
  const [error, setError] = useState('')
  const [timeBinSec, setTimeBinSec] = useState(5)
  const [project, setProject] = useState(null)
  const [visionJobId, setVisionJobId] = useState('')
  const [visionJob, setVisionJob] = useState(null)
  const videoRef = useRef(null)

  useEffect(() => {
    setJobId('')
    setJob(null)
    setLtsa(null)
    setSlice(null)
    setError('')
    setProject(null)
    setVisionJobId('')
    setVisionJob(null)
  }, [projectId])

  useEffect(() => {
    if (!projectId) return undefined
    let active = true
    fetch(`/api/projects/${projectId}`)
      .then(async (response) => {
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Could not load project video')
        return result.project
      })
      .then((result) => {
        if (active) setProject(result)
      })
      .catch((err) => {
        if (active) setError(err.message)
      })
    return () => { active = false }
  }, [projectId, projectRevision])

  useEffect(() => {
    if (!visionJobId) return undefined
    let active = true
    const poll = async () => {
      try {
        const response = await fetch(`/api/vision/jobs/${visionJobId}`)
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Could not load video analysis')
        if (active) {
          setVisionJob(result)
          if (result.status === 'failed') setError(result.error || result.message)
        }
      } catch (err) {
        if (active) setError(err.message)
      }
    }
    poll()
    const intervalId = window.setInterval(poll, 1000)
    return () => {
      active = false
      window.clearInterval(intervalId)
    }
  }, [visionJobId])

  const analyzeVideo = async () => {
    setError('')
    try {
      const response = await fetch(`/api/projects/${projectId}/video/analyze`, { method: 'POST' })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not analyze project video')
      setVisionJob({ status: 'running', progress: 0.05, message: 'Starting YOLO/ByteTrack tracking' })
      setVisionJobId(result.job_id)
    } catch (err) {
      setError(err.message)
    }
  }

  useEffect(() => {
    if (!jobId) return undefined
    let active = true
    const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const socket = new WebSocket(`${scheme}//${window.location.host}/ws/projects/ltsa/${jobId}`)
    socket.onmessage = async (event) => {
      try {
        const update = JSON.parse(event.data)
        if (!active) return
        setJob(update)
        if (update.status === 'completed') {
          const response = await fetch(`/api/projects/${projectId}/ltsa/${jobId}`)
          const result = await response.json()
          if (!response.ok) throw new Error(result.detail || 'Could not load deployment LTSA')
          if (active) setLtsa(result)
        } else if (update.status === 'failed') {
          setError(update.error || update.message || 'Deployment LTSA failed')
        }
      } catch (err) {
        if (active) setError(err.message || 'Invalid deployment progress response')
      }
    }
    socket.onerror = () => setError('Deployment progress connection failed.')
    return () => {
      active = false
      socket.close()
    }
  }, [jobId, projectId])

  const startLtsa = async () => {
    setError('')
    setLtsa(null)
    setSlice(null)
    try {
      const response = await fetch(`/api/projects/${projectId}/ltsa`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ time_bin_sec: Number(timeBinSec) }),
      })
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Could not start deployment LTSA')
      setJob({ status: 'queued', progress: 0 })
      setJobId(result.job_id)
    } catch (err) {
      setError(err.message)
    }
  }

  const heatmap = useMemo(() => (
    ltsa
      ? [{
          type: 'heatmap',
          x: ltsa.times,
          y: ltsa.freqs,
          z: ltsa.ltsa_db,
          colorscale: COLORSCALES[cmap] || 'Viridis',
          colorbar: { title: 'dB' },
        }]
      : []
  ), [ltsa, cmap])

  const selectSlice = async (event) => {
    const point = event?.points?.[0]
    if (!point || !ltsa) return
    const globalTime = Number(point.x)
    if (videoRef.current && project?.video_path) {
      const syncedVideoTime = Math.max(0, globalTime - Number(project.video_offset_sec || 0))
      videoRef.current.currentTime = syncedVideoTime
      videoRef.current.play().catch(() => {})
    }
    const file = ltsa.file_map.find(
      (item) => globalTime >= item.global_start && globalTime <= item.global_end,
    )
    if (!file) return
    const localTime = Math.max(0, globalTime - file.global_start)
    const duration = Math.min(20, file.global_end - file.global_start)
    const start = Math.max(0, Math.min(localTime - duration / 2, file.global_end - file.global_start - duration))
    try {
      const params = new URLSearchParams({
        start_sec: String(start),
        duration_sec: String(duration),
      })
      const response = await fetch(
        `/api/projects/${projectId}/files/${file.file_id}/slice?${params.toString()}`,
      )
      if (!response.ok) {
        const result = await response.json()
        throw new Error(result.detail || 'Could not load audio slice')
      }
      const audioBlob = await response.blob()
      const sliceFile = new File([audioBlob], `${file.filename}_${start.toFixed(2)}s.wav`, { type: 'audio/wav' })
      setSlice({
        file: sliceFile,
        url: URL.createObjectURL(audioBlob),
        start,
        sampleRate: response.headers.get('X-Sample-Rate'),
        fileId: file.file_id,
      })
    } catch (err) {
      setError(err.message)
    }
  }

  useEffect(() => () => {
    if (slice?.url) URL.revokeObjectURL(slice.url)
  }, [slice?.url])

  const videoUrl = visionJob?.status === 'completed'
    ? visionJob.result?.video_url
    : project?.video_path
      ? `/api/projects/${projectId}/video`
      : null

  return (
    <section className="panel space-y-4 p-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold">Deployment LTSA</h2>
          <p className="text-xs text-zinc-500">The indexed recordings remain in place; spectra are processed to disk-backed arrays.</p>
        </div>
        <div className="flex items-end gap-2">
          <label className="text-[11px] text-zinc-500">
            <span className="mb-1 block">Time bin (s)</span>
            <input
              type="number"
              min="0.5"
              step="0.5"
              value={timeBinSec}
              onChange={(event) => setTimeBinSec(event.target.value)}
              className="input-field w-24 font-mono"
            />
          </label>
          <button type="button" onClick={startLtsa} disabled={!projectId || job?.status === 'running' || job?.status === 'queued'} className="btn-primary">
            {job?.status === 'running' || job?.status === 'queued' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            Build deployment LTSA
          </button>
        </div>
      </div>
      {job && job.status !== 'completed' && (
        <div className="rounded border border-zinc-200 bg-zinc-50 p-3 text-xs">
          <div className="mb-1 flex justify-between"><span>{job.message || job.status}</span><span>{Math.round((job.progress || 0) * 100)}%</span></div>
          <div className="h-1.5 overflow-hidden rounded bg-zinc-200"><div className="h-full bg-blue-600" style={{ width: `${Math.max(3, (job.progress || 0) * 100)}%` }} /></div>
        </div>
      )}
      {error && <div className="rounded border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>}
      {ltsa && (
        <>
          <div className="text-[11px] text-zinc-500">
            {ltsa.file_map.length} files · {ltsa.total_duration_sec.toFixed(1)} s · native minimum sample rate {ltsa.sample_rate.toLocaleString()} Hz
          </div>
          <PlotlyChart
            className="h-[26rem] w-full"
            data={heatmap}
            layout={{ title: 'Click the deployment timeline to load a native-rate audio slice', xaxis: { title: 'Deployment time (s)' }, yaxis: { title: 'Frequency (Hz)' } }}
            onClick={selectSlice}
          />
        </>
      )}
      {project?.video_path && (
        <div className="space-y-2 border-t border-zinc-100 pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-[11px] text-zinc-500">
              Optional Multimodal Sync · video offset {Number(project.video_offset_sec || 0).toFixed(2)} s on the deployment timeline
              {visionJob?.status === 'running' && ` · ${visionJob.message || 'Tracking'} (${Math.round((visionJob.progress || 0) * 100)}%)`}
            </div>
            <button type="button" onClick={analyzeVideo} disabled={visionJob?.status === 'running'} className="btn-secondary">
              {visionJob?.status === 'running' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Video className="h-3.5 w-3.5" />}
              Run YOLO / ByteTrack overlay
            </button>
          </div>
          {videoUrl && (
            <video
              ref={videoRef}
              key={videoUrl}
              controls
              preload="metadata"
              src={videoUrl}
              className="max-h-80 w-full rounded border border-zinc-200 bg-black"
            />
          )}
        </div>
      )}
      {slice && (
        <div className="flex flex-wrap items-center gap-3 border-t border-zinc-100 pt-3">
          <div className="min-w-52">
            <div className="label-caps">Slice at {slice.start.toFixed(2)} s · {Number(slice.sampleRate).toLocaleString()} Hz</div>
            <audio controls src={slice.url} className="mt-1 h-8" />
          </div>
          <button type="button" className="btn-secondary" onClick={() => onSendToDolphin?.(slice.file)}>Analyze in PAMGuard</button>
          <button type="button" className="btn-secondary" onClick={() => onSendToAplose?.({
            file: slice.file,
            campaign: 'default_campaign',
            projectContext: { projectId, fileId: slice.fileId, offsetSec: slice.start },
          })}>Review in APLOSE</button>
        </div>
      )}
    </section>
  )
}
