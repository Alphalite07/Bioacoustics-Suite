import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Check,
  Download,
  Loader2,
  Scissors,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

const PLOTLY_COLORSCALES = {
  gray: 'Greys',
  viridis: 'Viridis',
  inferno: 'Hot',
  magma: 'Hot',
  plasma: 'Portland',
  coolwarm: 'RdBu',
}

const STATUS_STYLE = {
  accepted: { line: '#16a34a', fill: 'rgba(22, 163, 74, 0.14)', badge: 'bg-emerald-50 text-emerald-700 border-emerald-200' },
  rejected: { line: '#dc2626', fill: 'rgba(220, 38, 38, 0.12)', badge: 'bg-red-50 text-red-700 border-red-200' },
  pending: { line: '#2563eb', fill: 'rgba(37, 99, 235, 0.14)', badge: 'bg-blue-50 text-blue-700 border-blue-200' },
}

const DEFAULT_TAGS = [
  'echolocation_click',
  'feeding_buzz',
  'signature_whistle',
  'baleen_moan',
  'vessel_noise',
  'avian_song',
]

export default function AploseTab({
  cmap = 'viridis',
  taxonId = 'universal',
  handoff = null,
  sharedFile = null,
  cachedData = null,
  onCacheUpdate = null,
  onFileChange = null,
  onRefreshStatus,
  onOpenTraining = null,
}) {
  const [campaigns, setCampaigns] = useState(['default_campaign'])
  const [campaign, setCampaign] = useState('default_campaign')
  const [newCampaign, setNewCampaign] = useState('')
  const [datasetName, setDatasetName] = useState('hydrophone_survey')
  const [annotator, setAnnotator] = useState('researcher')
  const [phase, setPhase] = useState('annotation')
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [file, setFile] = useState(sharedFile || null)
  const [nFft, setNFft] = useState(2048)
  const [overlap, setOverlap] = useState(0.75)
  const [fmaxHz, setFmaxHz] = useState('')
  const [zMin, setZMin] = useState('')
  const [zMax, setZMax] = useState('')
  const [playbackRate, setPlaybackRate] = useState(1.0)

  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [cropping, setCropping] = useState(false)
  const [error, setError] = useState('')
  const [infoMsg, setInfoMsg] = useState('')
  const [specData, setSpecData] = useState(cachedData || null)
  const [annotations, setAnnotations] = useState([])
  const [agreement, setAgreement] = useState(null)
  const [playTime, setPlayTime] = useState(null)
  const audioRef = useRef(null)

  const [boxStart, setBoxStart] = useState(0)
  const [boxEnd, setBoxEnd] = useState(0.5)
  const [boxFmin, setBoxFmin] = useState(1000)
  const [boxFmax, setBoxFmax] = useState(12000)
  const [label, setLabel] = useState('signature_whistle')
  const [quickTags, setQuickTags] = useState(DEFAULT_TAGS)
  const [annType, setAnnType] = useState('strong')
  const [confidence, setConfidence] = useState(5)
  const [comment, setComment] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [projectContext, setProjectContext] = useState(null)

  const colorscale = PLOTLY_COLORSCALES[cmap] || 'Viridis'

  const loadCampaigns = useCallback(() => {
    fetch('/api/aplose/campaigns')
      .then((r) => r.json())
      .then((d) => {
        const list = d.campaigns?.length ? d.campaigns : ['default_campaign']
        setCampaigns(list)
      })
      .catch(() => {})
  }, [])

  const loadAnnotations = useCallback((camp, fname) => {
    if (projectContext?.projectId && projectContext?.fileId) {
      fetch(`/api/projects/${projectContext.projectId}/annotations?file_id=${encodeURIComponent(projectContext.fileId)}`)
        .then((r) => r.json())
        .then((d) => {
          const offset = Number(projectContext.offsetSec || 0)
          setAnnotations((d.annotations || []).map((a) => ({
            ...a,
            start_time: Number((a.start_sec - offset).toFixed(4)),
            end_time: Number((a.end_sec - offset).toFixed(4)),
            min_freq: a.min_hz,
            max_freq: a.max_hz,
            status: a.verified_status,
            confidence: a.confidence == null ? 3 : Math.max(1, Math.round(a.confidence * 5)),
            uncertainty: a.confidence == null ? 0.5 : 1 - a.confidence,
            annotator: a.source,
            filename: a.filename?.split(/[\\/]/).pop() || 'recording',
          })))
        })
        .catch((err) => setError(err.message || 'Could not load project annotations'))
      setAgreement(null)
      return
    }
    const q = fname ? `?filename=${encodeURIComponent(fname)}` : ''
    fetch(`/api/aplose/campaigns/${encodeURIComponent(camp)}/annotations${q}`)
      .then((r) => r.json())
      .then((d) => setAnnotations(d.annotations || []))
      .catch(() => {})
    fetch(`/api/aplose/campaigns/${encodeURIComponent(camp)}/agreement`)
      .then((r) => r.json())
      .then((d) => setAgreement(d))
      .catch(() => {})
  }, [projectContext])

  useEffect(() => {
    loadCampaigns()
  }, [loadCampaigns])

  useEffect(() => {
    loadAnnotations(campaign, specData?.filename || '')
  }, [campaign, specData?.filename, loadAnnotations])

  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = Number(playbackRate)
    }
  }, [playbackRate, specData])

  const computeSpec = useCallback(
    async (targetFile) => {
      if (!targetFile) return
      setLoading(true)
      setError('')
      setInfoMsg('')
      try {
        const form = new FormData()
        form.append('file', targetFile)
        form.append('n_fft', String(nFft))
        form.append('overlap', String(overlap))
        form.append('fmin_hz', '0')
        if (fmaxHz) form.append('fmax_hz', String(fmaxHz))

        const res = await fetch('/api/aplose/spectrogram', { method: 'POST', body: form })
        const json = await res.json()
        if (!res.ok) throw new Error(json.detail || 'Spectrogram failed')
        setSpecData(json)
        onCacheUpdate?.(json)
        setBoxStart(0)
        setBoxEnd(Number(Math.min(1.0, json.duration_sec || 1.0).toFixed(3)))
        setBoxFmin(json.fmin_hz || 0)
        setBoxFmax(json.fmax_hz || Math.round((json.sample_rate || 44100) / 2))
      } catch (err) {
        setError(err.message)
      } finally {
        setLoading(false)
      }
    },
    [nFft, overlap, fmaxHz],
  )

  useEffect(() => {
    if (handoff?.file) {
      if (handoff.campaign) setCampaign(handoff.campaign)
      setProjectContext(handoff.projectContext || null)
      setFile(handoff.file)
      computeSpec(handoff.file)
    }
  }, [handoff?.nonce])

  useEffect(() => {
    if (sharedFile) setFile(sharedFile)
  }, [sharedFile])

  useEffect(() => {
    if (cachedData) {
      setSpecData(cachedData)
      setBoxStart(0)
      setBoxEnd(Number(Math.min(1.0, cachedData.duration_sec || 1.0).toFixed(3)))
      setBoxFmin(cachedData.fmin_hz || 0)
      setBoxFmax(cachedData.fmax_hz || Math.round((cachedData.sample_rate || 44100) / 2))
    }
  }, [cachedData])

  const handleComputeSpec = (e) => {
    e?.preventDefault()
    computeSpec(file)
  }

  const handleBoxSelect = useCallback((evt) => {
    const rx = evt?.range?.x
    const ry = evt?.range?.y
    if (!rx || !ry) return
    setBoxStart(Number(Math.max(0, Math.min(rx[0], rx[1])).toFixed(3)))
    setBoxEnd(Number(Math.max(rx[0], rx[1]).toFixed(3)))
    setBoxFmin(Number(Math.max(0, Math.min(ry[0], ry[1])).toFixed(1)))
    setBoxFmax(Number(Math.max(ry[0], ry[1]).toFixed(1)))
    setAnnType('strong')
  }, [])

  const handleAddAnnotation = async (e) => {
    e?.preventDefault()
    if (!specData || !label.trim()) return
    setSaving(true)
    setError('')
    try {
      const cleanLbl = label.trim()
      if (!quickTags.includes(cleanLbl)) setQuickTags((p) => [cleanLbl, ...p.slice(0, 9)])
      if (projectContext?.projectId && projectContext?.fileId) {
        const offset = Number(projectContext.offsetSec || 0)
        const response = await fetch(`/api/projects/${projectContext.projectId}/annotations`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            file_id: projectContext.fileId,
            start_sec: offset + (annType === 'weak' ? 0 : Number(boxStart)),
            end_sec: offset + (annType === 'weak' ? specData.duration_sec : Number(boxEnd)),
            min_hz: annType === 'weak' ? specData.fmin_hz : Number(boxFmin),
            max_hz: annType === 'weak' ? specData.fmax_hz : Number(boxFmax),
            label: cleanLbl,
            confidence: Number(confidence) / 5,
            source: 'human',
            verified_status: phase === 'verification' ? 'accepted' : 'pending',
          }),
        })
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Failed to save project annotation')
        setComment('')
        loadAnnotations(campaign, specData.filename)
        return
      }
      const res = await fetch(
        `/api/aplose/campaigns/${encodeURIComponent(campaign)}/annotations`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset: datasetName,
            filename: specData.filename,
            start_time: annType === 'weak' ? 0 : Number(boxStart),
            end_time: annType === 'weak' ? specData.duration_sec : Number(boxEnd),
            min_freq: annType === 'weak' ? specData.fmin_hz : Number(boxFmin),
            max_freq: annType === 'weak' ? specData.fmax_hz : Number(boxFmax),
            label: cleanLbl,
            annotation_type: annType,
            annotator,
            phase,
            confidence: Number(confidence),
            status: phase === 'verification' ? 'accepted' : 'pending',
            comment,
          }),
        },
      )
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Failed to save annotation')
      setComment('')
      loadCampaigns()
      loadAnnotations(campaign, specData.filename)
    } catch (err) {
      setError(err.message)
    } finally {
      setSaving(false)
    }
  }

  const handlePatchAnnotation = useCallback(
    async (annId, bodyObj) => {
      setError('')
      try {
        if (projectContext?.projectId) {
          const projectBody = {
            verified_status: bodyObj.status || bodyObj.verified_status,
            label: bodyObj.label,
            confidence: bodyObj.confidence == null ? undefined : Number(bodyObj.confidence) / 5,
          }
          Object.keys(projectBody).forEach((key) => projectBody[key] === undefined && delete projectBody[key])
          const projectResponse = await fetch(
            `/api/projects/${projectContext.projectId}/annotations/${annId}`,
            {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(projectBody),
            },
          )
          const projectResult = await projectResponse.json()
          if (!projectResponse.ok) throw new Error(projectResult.detail || 'Project annotation update failed')
          loadAnnotations(campaign, specData?.filename || '')
          return
        }
        const res = await fetch(
          `/api/aplose/campaigns/${encodeURIComponent(campaign)}/annotations/${annId}`,
          {
            method: 'PATCH',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bodyObj),
          },
        )
        if (!res.ok) {
          const j = await res.json()
          throw new Error(j.detail || 'Update failed')
        }
        loadAnnotations(campaign, specData?.filename || '')
      } catch (err) {
        setError(err.message)
      }
    },
    [campaign, specData?.filename, loadAnnotations, projectContext],
  )

  const handleDelete = async (annId) => {
    setError('')
    try {
      if (projectContext?.projectId) {
        const response = await fetch(
          `/api/projects/${projectContext.projectId}/annotations/${annId}`,
          { method: 'DELETE' },
        )
        const result = await response.json()
        if (!response.ok) throw new Error(result.detail || 'Project annotation delete failed')
        loadAnnotations(campaign, specData?.filename || '')
        return
      }
      const res = await fetch(
        `/api/aplose/campaigns/${encodeURIComponent(campaign)}/annotations/${annId}`,
        { method: 'DELETE' },
      )
      if (!res.ok) {
        const j = await res.json()
        throw new Error(j.detail || 'Delete failed')
      }
      loadAnnotations(campaign, specData?.filename || '')
    } catch (err) {
      setError(err.message)
    }
  }

  const handleImportTable = async (tableFile) => {
    if (!tableFile) return
    setError('')
    setInfoMsg('')
    try {
      const form = new FormData()
      form.append('file', tableFile)
      form.append('default_filename', specData?.filename || 'recording.wav')
      const res = await fetch(`/api/aplose/campaigns/${encodeURIComponent(campaign)}/import-table`, {
        method: 'POST',
        body: form,
      })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Import failed')
      setInfoMsg(`Imported ${json.imported_count} selection(s) into '${campaign}'.`)
      loadCampaigns()
      loadAnnotations(campaign, specData?.filename || '')
    } catch (err) {
      setError(err.message)
    }
  }

  const handleActiveLearningSort = async () => {
    if (projectContext?.projectId) {
      setAnnotations((current) => [...current].sort(
        (a, b) => Number(b.uncertainty || 0) - Number(a.uncertainty || 0),
      ))
      setInfoMsg('Sorted project annotations by uncertainty (lowest confidence first).')
      return
    }
    if (!specData?.session_id) return
    setError('')
    try {
      const form = new FormData()
      form.append('session_id', specData.session_id)
      form.append('taxon_id', taxonId)
      form.append('filename', specData.filename)
      const res = await fetch(
        `/api/aplose/campaigns/${encodeURIComponent(campaign)}/active-learning`,
        { method: 'POST', body: form },
      )
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Active learning ranking failed')
      setAnnotations(json.annotations || [])
      setInfoMsg('Sorted pending boxes by AI uncertainty (most ambiguous calls first).')
    } catch (err) {
      setError(err.message)
    }
  }

  const handleCropToTraining = async () => {
    if (!specData?.session_id) return
    setCropping(true)
    setError('')
    setInfoMsg('')
    try {
      const form = new FormData()
      form.append('session_id', specData.session_id)
      form.append('taxon_id', taxonId)
      form.append('include_statuses', 'accepted,pending')
      form.append('filename', specData.filename)

      const res = await fetch(
        `/api/aplose/campaigns/${encodeURIComponent(campaign)}/crop-to-training`,
        { method: 'POST', body: form },
      )
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Crop export failed')
      setInfoMsg(
        `Exported ${json.exported_count} spectrogram crop(s) into raw_images/ (${json.taxon}) · Pool total: ${json.baseline_total}`,
      )
      onRefreshStatus?.()
    } catch (err) {
      setError(err.message)
    } finally {
      setCropping(false)
    }
  }

  const handleProjectRetrain = async () => {
    if (!projectContext?.projectId) return
    setCropping(true)
    setError('')
    setInfoMsg('')
    try {
      const response = await fetch(
        `/api/projects/${projectContext.projectId}/active-learning/retrain`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ seed: 42, backbone: 'resnet18' }),
        },
      )
      const result = await response.json()
      if (!response.ok) throw new Error(result.detail || 'Active-learning retrain failed')
      setInfoMsg(
        `Round ${result.round} complete · Macro-F1 ${result.metrics.macro_f1} · PR-AUC ${result.metrics.macro_pr_auc ?? 'n/a'}`,
      )
      onOpenTraining?.(result)
    } catch (err) {
      setError(err.message)
    } finally {
      setCropping(false)
    }
  }

  useEffect(() => {
    const onKey = (e) => {
      const tag = e.target?.tagName?.toLowerCase()
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return
      const firstPending = annotations.find((a) => a.status === 'pending')
      if (!firstPending) return
      if (e.key.toLowerCase() === 'a') {
        e.preventDefault()
        handlePatchAnnotation(firstPending.id, { status: 'accepted', phase: 'verification' })
      } else if (e.key.toLowerCase() === 'r') {
        e.preventDefault()
        handlePatchAnnotation(firstPending.id, { status: 'rejected', phase: 'verification' })
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [annotations, handlePatchAnnotation])

  const verifiedCount = useMemo(
    () => annotations.filter((a) => ['accepted', 'rejected', 'relabeled'].includes(a.status)).length,
    [annotations],
  )
  const progressPct = annotations.length ? Math.round((verifiedCount / annotations.length) * 100) : 0

  const visibleAnnotations = useMemo(() => {
    if (statusFilter === 'all') return annotations
    return annotations.filter((a) => a.status === statusFilter)
  }, [annotations, statusFilter])

  const specPlotData = useMemo(() => {
    if (!specData) return []
    const trace = {
      type: 'heatmap',
      x: specData.spectrogram.times,
      y: specData.spectrogram.freqs,
      z: specData.spectrogram.z,
      colorscale,
      colorbar: { title: 'dB', thickness: 12 },
    }
    if (zMin !== '') trace.zmin = Number(zMin)
    if (zMax !== '') trace.zmax = Number(zMax)
    return [trace]
  }, [specData, colorscale, zMin, zMax])

  const specPlotLayout = useMemo(() => {
    const shapes = visibleAnnotations.map((a) => {
      const st = STATUS_STYLE[a.status] || STATUS_STYLE.pending
      return {
        type: 'rect',
        xref: 'x',
        yref: 'y',
        x0: a.start_time,
        x1: a.end_time,
        y0: a.min_freq,
        y1: a.max_freq,
        line: { color: st.line, width: 2 },
        fillcolor: st.fill,
      }
    })
    if (specData && annType === 'strong') {
      shapes.push({
        type: 'rect',
        xref: 'x',
        yref: 'y',
        x0: boxStart,
        x1: boxEnd,
        y0: boxFmin,
        y1: boxFmax,
        line: { color: '#f59e0b', width: 2, dash: 'dash' },
        fillcolor: 'rgba(245, 158, 11, 0.08)',
      })
    }
    if (playTime !== null) {
      shapes.push({
        type: 'line',
        xref: 'x',
        yref: 'paper',
        x0: playTime,
        x1: playTime,
        y0: 0,
        y1: 1,
        line: { color: '#18181b', width: 1.5, dash: 'dot' },
      })
    }
    const annText = visibleAnnotations.map((a) => ({
      x: (a.start_time + a.end_time) / 2,
      y: a.max_freq,
      text: `${a.label} (${a.status})`,
      showarrow: false,
      yshift: 8,
      font: { size: 10, color: (STATUS_STYLE[a.status] || STATUS_STYLE.pending).line },
      bgcolor: 'rgba(255,255,255,0.8)',
    }))

    return {
      title: {
        text: specData
          ? `APLOSE Canvas · ${specData.filename} (${specData.sample_rate} Hz · Drag box to select · Keys: A=Accept, R=Reject)`
          : 'APLOSE Spectrogram Canvas',
        font: { size: 12 },
      },
      xaxis: { title: 'Time (s)' },
      yaxis: { title: 'Frequency (Hz)' },
      dragmode: 'select',
      shapes,
      annotations: annText,
    }
  }, [specData, visibleAnnotations, annType, boxStart, boxEnd, boxFmin, boxFmax, playTime])

  const chartConfig = useMemo(() => ({ modeBarButtonsToRemove: ['lasso2d'] }), [])

  return (
    <div className="space-y-5">
      <form onSubmit={handleComputeSpec} className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-zinc-900">
              OSmOSE APLOSE Annotation &amp; Verification Studio
            </h2>
            <p className="text-xs text-zinc-500">
              Click quick-label chips, drag boxes on the spectrogram, verify AI detections (<kbd className="rounded border px-1 font-mono text-[10px]">A</kbd> / <kbd className="rounded border px-1 font-mono text-[10px]">R</kbd>), and export to CSV, Raven, TextGrid, or ResNet-18.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => setShowAdvanced((v) => !v)} className="btn-secondary">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {showAdvanced ? 'Hide STFT' : 'STFT & Contrast'}
            </button>
            <label className="btn-secondary">
              <Upload className="h-3.5 w-3.5" />
              <span>Import Raven/CSV</span>
              <input type="file" accept=".txt,.tsv,.csv" className="hidden" onChange={(e) => handleImportTable(e.target.files?.[0])} />
            </label>
            <label className="btn-secondary">
              <Upload className="h-3.5 w-3.5" />
              <span>{file ? file.name : 'Select Recording'}</span>
              <input
                type="file"
                accept=".wav,.flac,.ogg,.mp3,.mp4"
                className="hidden"
                onChange={(e) => {
                  const picked = e.target.files?.[0] || null
                  setFile(picked)
                  if (picked) onFileChange?.(picked)
                  setSpecData(null)
                  setError('')
                }}
              />
            </label>
            <button type="submit" disabled={!file || loading} className="btn-primary">
              {loading && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              {loading ? 'Rendering...' : 'Load Spectrogram'}
            </button>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-4 text-xs">
          <label className="block sm:col-span-2">
            <span className="mb-1 block text-[11px] text-zinc-500">Campaign</span>
            <div className="flex gap-1.5">
              <select value={campaign} onChange={(e) => setCampaign(e.target.value)} className="input-field flex-1">
                {campaigns.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
              <input
                type="text"
                placeholder="New campaign + Enter"
                value={newCampaign}
                onChange={(e) => setNewCampaign(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && newCampaign.trim()) {
                    e.preventDefault()
                    const cleaned = newCampaign.trim().replace(/[^a-zA-Z0-9_-]+/g, '_')
                    if (cleaned) {
                      if (!campaigns.includes(cleaned)) setCampaigns((p) => [...p, cleaned])
                      setCampaign(cleaned)
                      setNewCampaign('')
                    }
                  }
                }}
                className="input-field w-36"
              />
            </div>
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-zinc-500">Annotator</span>
            <input type="text" value={annotator} onChange={(e) => setAnnotator(e.target.value)} className="input-field w-full" />
          </label>
          <label className="block">
            <span className="mb-1 block text-[11px] text-zinc-500">Workflow Phase</span>
            <select value={phase} onChange={(e) => setPhase(e.target.value)} className="input-field w-full">
              <option value="annotation">Annotation</option>
              <option value="verification">Verification</option>
            </select>
          </label>
        </div>

        {showAdvanced && (
          <div className="grid gap-3 sm:grid-cols-3 lg:grid-cols-6 text-xs border-t border-zinc-100 pt-3">
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Dataset</span>
              <input type="text" value={datasetName} onChange={(e) => setDatasetName(e.target.value)} className="input-field w-full" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">N_FFT</span>
              <select value={nFft} onChange={(e) => setNFft(Number(e.target.value))} className="input-field w-full font-mono">
                {[512, 1024, 2048, 4096].map((n) => (<option key={n} value={n}>{n}</option>))}
              </select>
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Overlap</span>
              <input type="number" step="0.05" min="0.1" max="0.95" value={overlap} onChange={(e) => setOverlap(Number(e.target.value))} className="input-field w-full font-mono" />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] text-zinc-500">Max Hz</span>
              <input type="number" placeholder="Nyquist" value={fmaxHz} onChange={(e) => setFmaxHz(e.target.value)} className="input-field w-full font-mono" />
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
      {infoMsg && (
        <div className="rounded-md border border-emerald-300 bg-emerald-50 p-3 text-xs text-emerald-800">{infoMsg}</div>
      )}

      {specData && (
        <div className="space-y-5">
          <div className="panel p-4 space-y-3">
            <PlotlyChart
              className="h-80 w-full"
              data={specPlotData}
              layout={specPlotLayout}
              config={chartConfig}
              onSelected={handleBoxSelect}
            />

            <div className="flex flex-wrap items-center justify-between gap-4 border-t border-zinc-100 pt-3">
              <div className="flex flex-wrap items-center gap-5">
                <div>
                  <div className="label-caps mb-1">Audio ({playbackRate}x Speed · Live Playhead)</div>
                  <audio
                    ref={audioRef}
                    controls
                    src={specData.audio_b64}
                    onTimeUpdate={(e) => setPlayTime(e.currentTarget.currentTime)}
                    onEnded={() => setPlayTime(null)}
                    className="h-8"
                  />
                </div>
                <div>
                  <div className="label-caps mb-1">Speed</div>
                  <div className="flex gap-1">
                    {[0.25, 0.5, 1.0, 2.0].map((r) => (
                      <button
                        key={r}
                        type="button"
                        onClick={() => setPlaybackRate(r)}
                        className={`rounded border px-2 py-1 font-mono text-[11px] cursor-pointer ${
                          playbackRate === r ? 'border-zinc-900 bg-zinc-900 text-white' : 'border-zinc-300 bg-white text-zinc-700'
                        }`}
                      >
                        {r}x
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="label-caps mb-1">0.2x Time-Expanded</div>
                  <audio controls src={specData.expanded_audio_b64} className="h-8" />
                </div>
              </div>
              <div className="font-mono text-[11px] text-zinc-500">
                {specData.duration_sec}s · {(specData.sample_rate / 1000).toFixed(1)} kHz
              </div>
            </div>
          </div>

          <form onSubmit={handleAddAnnotation} className="panel p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 pb-2">
              <span className="text-xs font-semibold text-zinc-900">Quick-Label Chips &amp; Box Bounds</span>
              <div className="flex flex-wrap gap-1.5">
                {quickTags.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setLabel(tag)}
                    className={`rounded border px-2 py-0.5 font-mono text-[11px] cursor-pointer ${
                      label === tag ? 'border-zinc-900 bg-zinc-900 text-white' : 'border-zinc-300 bg-zinc-50 text-zinc-700 hover:bg-white'
                    }`}
                  >
                    {tag}
                  </button>
                ))}
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-4 lg:grid-cols-9 text-xs">
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Type</span>
                <select value={annType} onChange={(e) => setAnnType(e.target.value)} className="input-field w-full">
                  <option value="strong">Strong Box</option>
                  <option value="weak">Weak File</option>
                </select>
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Start (s)</span>
                <input type="number" step="0.01" value={boxStart} disabled={annType === 'weak'} onChange={(e) => setBoxStart(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">End (s)</span>
                <input type="number" step="0.01" value={boxEnd} disabled={annType === 'weak'} onChange={(e) => setBoxEnd(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Min Hz</span>
                <input type="number" step="10" value={boxFmin} disabled={annType === 'weak'} onChange={(e) => setBoxFmin(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Max Hz</span>
                <input type="number" step="10" value={boxFmax} disabled={annType === 'weak'} onChange={(e) => setBoxFmax(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Label</span>
                <input type="text" value={label} onChange={(e) => setLabel(e.target.value)} placeholder="whistle" className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Conf (1–5)</span>
                <input type="number" min="1" max="5" value={confidence} onChange={(e) => setConfidence(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Comment</span>
                <input type="text" value={comment} onChange={(e) => setComment(e.target.value)} placeholder="Optional" className="input-field w-full" />
              </label>
              <div className="flex items-end">
                <button type="submit" disabled={saving || !label.trim()} className="btn-primary w-full">
                  {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : 'Save Box'}
                </button>
              </div>
            </div>
          </form>
        </div>
      )}

      <div className="panel p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-3">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-semibold text-zinc-900">
              Campaign Verification ({verifiedCount}/{annotations.length} · {progressPct}%)
            </span>
            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} className="input-field text-[11px]">
              <option value="all">All Statuses</option>
              <option value="pending">Pending</option>
              <option value="accepted">Accepted</option>
              <option value="rejected">Rejected</option>
              <option value="relabeled">Relabeled</option>
            </select>
            {agreement && agreement.cohens_kappa !== null && (
              <span className="rounded border border-zinc-200 bg-zinc-50 px-2 py-0.5 font-mono text-[11px] text-zinc-700">
                IAA k={agreement.cohens_kappa} · IoU={agreement.mean_iou}
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {(projectContext?.projectId || specData?.session_id) && annotations.length > 0 && (
              <button type="button" onClick={handleActiveLearningSort} className="btn-secondary">
                <Sparkles className="h-3.5 w-3.5" /> AI Priority Sort
              </button>
            )}
            {projectContext?.projectId && annotations.some((a) => a.status === 'accepted' || a.status === 'relabeled') && (
              <button type="button" onClick={handleProjectRetrain} disabled={cropping} className="btn-primary">
                {cropping ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
                Retrain Few-Shot Probe
              </button>
            )}
            <a href={`/api/aplose/campaigns/${encodeURIComponent(campaign)}/export/csv`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> APLOSE CSV</a>
            <a href={`/api/aplose/campaigns/${encodeURIComponent(campaign)}/export/raven`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> Raven TSV</a>
            <a href={`/api/aplose/campaigns/${encodeURIComponent(campaign)}/export/textgrid`} className="btn-secondary"><Download className="h-3.5 w-3.5" /> TextGrid</a>
            <button type="button" onClick={handleCropToTraining} disabled={!specData?.session_id || !annotations.length || cropping} className="btn-primary">
              {cropping ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Scissors className="h-3.5 w-3.5" />}
              Crop to Training ({taxonId})
            </button>
          </div>
        </div>

        {annotations.length > 0 && (
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-200">
            <div className="h-full bg-emerald-600 transition-all" style={{ width: `${progressPct}%` }} />
          </div>
        )}

        {visibleAnnotations.length === 0 ? (
          <p className="text-xs text-zinc-500">No annotations recorded in campaign <span className="font-mono">{campaign}</span> yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-200 text-zinc-500">
                <tr>
                  <th className="py-2 pr-3 font-medium">File</th>
                  <th className="py-2 pr-3 font-medium">Time (s)</th>
                  <th className="py-2 pr-3 font-medium">Freq (Hz)</th>
                  <th className="py-2 pr-3 font-medium">Label (Editable)</th>
                  <th className="py-2 pr-3 font-medium">Annotator</th>
                  <th className="py-2 pr-3 font-medium">Score</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 font-medium text-right">Verify / Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                {visibleAnnotations.map((a) => {
                  const st = STATUS_STYLE[a.status] || STATUS_STYLE.pending
                  return (
                    <tr key={a.id} className="hover:bg-zinc-50">
                      <td className="py-2 pr-3 font-sans text-zinc-700">{a.filename}</td>
                      <td className="py-2 pr-3 text-zinc-700">{a.start_time}–{a.end_time}</td>
                      <td className="py-2 pr-3 text-zinc-700">{a.min_freq}–{a.max_freq}</td>
                      <td className="py-2 pr-3 font-sans">
                        <input
                          type="text"
                          defaultValue={a.label}
                          onBlur={(e) => {
                            const val = e.target.value.trim()
                            if (val && val !== a.label) handlePatchAnnotation(a.id, { label: val })
                          }}
                          className="w-36 rounded border border-transparent bg-transparent px-1.5 py-0.5 font-medium text-zinc-900 hover:border-zinc-300 focus:border-zinc-900 focus:bg-white focus:outline-none"
                        />
                      </td>
                      <td className="py-2 pr-3 font-sans text-zinc-500">{a.annotator}</td>
                      <td className="py-2 pr-3 text-zinc-500">
                        {a.uncertainty !== undefined ? `${Math.round(a.uncertainty * 100)}%` : `${a.confidence}/5`}
                      </td>
                      <td className="py-2 pr-3 font-sans">
                        <span className={`inline-block rounded border px-1.5 py-0.5 text-[10px] font-medium ${st.badge}`}>{a.status}</span>
                      </td>
                      <td className="py-2 text-right font-sans">
                        <div className="inline-flex items-center gap-1">
                          <button type="button" title="Accept (A)" onClick={() => handlePatchAnnotation(a.id, { status: 'accepted', phase: 'verification' })} className="rounded border border-emerald-300 bg-white p-1 text-emerald-700 hover:bg-emerald-50 cursor-pointer"><Check className="h-3 w-3" /></button>
                          <button type="button" title="Reject (R)" onClick={() => handlePatchAnnotation(a.id, { status: 'rejected', phase: 'verification' })} className="rounded border border-red-300 bg-white p-1 text-red-700 hover:bg-red-50 cursor-pointer"><X className="h-3 w-3" /></button>
                          <button type="button" title="Delete" onClick={() => handleDelete(a.id)} className="rounded border border-zinc-300 bg-white p-1 text-zinc-600 hover:bg-zinc-100 cursor-pointer"><Trash2 className="h-3 w-3" /></button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
