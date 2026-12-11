import React, { useCallback, useEffect, useState } from 'react'
import { Database, FolderArchive, Image as ImageIcon, Loader2, Plus, RefreshCw, Sparkles, Table, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

const LAB_MODES = [
  { id: 'acoustic', label: 'Acoustic Signals', icon: Sparkles },
  { id: 'visual', label: 'Dolphin & Wildlife Photos', icon: ImageIcon },
  { id: 'import', label: 'HuggingFace & ZIP Import', icon: Database },
  { id: 'tabular', label: 'Tabular & Behavior ML', icon: Table },
]

export default function LabTab({ taxonId, status, onRefreshStatus, projectTrainingMetrics = null }) {
  const [subMode, setSubMode] = useState('acoustic')
  const [mlStatus, setMlStatus] = useState(null)

  // Acoustic ResNet state
  const classes = status?.classes || []
  const suggested = status?.taxon?.suggested_classes || ['clicks', 'notes', 'whistles', 'calls']
  const [vocalClass, setVocalClass] = useState(classes[0] || '')
  const [newClassName, setNewClassName] = useState('')
  const [uploadFiles, setUploadFiles] = useState([])
  const [uploadMsg, setUploadMsg] = useState('')
  const [epochs, setEpochs] = useState(12)
  const [lr, setLr] = useState(0.0005)
  const [acousticBackbone, setAcousticBackbone] = useState('resnet18')
  const [behEpochs, setBehEpochs] = useState(150)
  const [trainState, setTrainState] = useState(null)
  const [error, setError] = useState('')

  // Visual / Dolphin Photo ID state
  const [photoClass, setPhotoClass] = useState('')
  const [photoFiles, setPhotoFiles] = useState([])
  const [photoMsg, setPhotoMsg] = useState('')
  const [visualEpochs, setVisualEpochs] = useState(8)
  const [visualBackbone, setVisualBackbone] = useState('resnet18')
  const [testPhoto, setTestPhoto] = useState(null)
  const [testPhotoRes, setTestPhotoRes] = useState(null)

  // HuggingFace & ZIP state
  const [hfId, setHfId] = useState('')
  const [hfConfig, setHfConfig] = useState('')
  const [hfSplit, setHfSplit] = useState('train')
  const [hfLabelCol, setHfLabelCol] = useState('')
  const [hfMax, setHfMax] = useState(80)
  const [hfModality, setHfModality] = useState('auto')
  const [hfAutoTrain, setHfAutoTrain] = useState(false)
  const [hfJobId, setHfJobId] = useState('')
  const [hfJob, setHfJob] = useState(null)
  const [zipFile, setZipFile] = useState(null)
  const [zipModality, setZipModality] = useState('auto')
  const [zipMsg, setZipMsg] = useState('')

  // Tabular Behavior / Signal ML state
  const [csvFile, setCsvFile] = useState(null)
  const [savedCsv, setSavedCsv] = useState('')
  const [csvMeta, setCsvMeta] = useState(null)
  const [targetCol, setTargetCol] = useState('')
  const [tabAlgo, setTabAlgo] = useState('random_forest')
  const [tabRes, setTabRes] = useState(null)
  const [predCsv, setPredCsv] = useState(null)
  const [predRes, setPredRes] = useState(null)
  const [busy, setBusy] = useState(false)

  const refreshMlStatus = useCallback(() => {
    fetch('/api/ml/status')
      .then((r) => r.json())
      .then((d) => setMlStatus(d))
      .catch(() => {})
  }, [])

  useEffect(() => {
    refreshMlStatus()
  }, [refreshMlStatus])

  useEffect(() => {
    if (classes.length && !classes.includes(vocalClass)) {
      setVocalClass(classes[0])
    } else if (!classes.length) {
      setVocalClass('')
    }
  }, [classes, vocalClass])

  const pollTraining = useCallback(() => {
    fetch('/api/train/status')
      .then((r) => r.json())
      .then((d) => setTrainState(d))
      .catch(() => {})
  }, [])

  useEffect(() => {
    pollTraining()
    const timer = setInterval(pollTraining, 1500)
    return () => clearInterval(timer)
  }, [pollTraining])

  useEffect(() => {
    if (
      trainState?.acoustic?.status === 'completed' ||
      trainState?.visual?.status === 'completed' ||
      trainState?.behavior?.status === 'completed'
    ) {
      onRefreshStatus?.()
      refreshMlStatus()
    }
  }, [
    trainState?.acoustic?.status,
    trainState?.visual?.status,
    trainState?.behavior?.status,
  ])

  useEffect(() => {
    if (!hfJobId || hfJob?.status === 'completed' || hfJob?.status === 'failed') return
    const t = setInterval(async () => {
      try {
        const res = await fetch(`/api/ml/huggingface/jobs/${hfJobId}`)
        const j = await res.json()
        setHfJob(j)
        if (j.status === 'completed') {
          onRefreshStatus?.()
          refreshMlStatus()
        }
      } catch {
        // retry
      }
    }, 1200)
    return () => clearInterval(t)
  }, [hfJobId, hfJob?.status, onRefreshStatus, refreshMlStatus])

  const createClassByName = async (name) => {
    if (!name.trim()) return
    setError('')
    try {
      const res = await fetch('/api/baselines/create-class', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ vocal_class: name, taxon_id: taxonId }),
      })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || 'Failed to create class')
      setNewClassName('')
      setVocalClass(name.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '_'))
      onRefreshStatus?.()
    } catch (err) {
      setError(err.message)
    }
  }

  const handleUploadSamples = async (e) => {
    e.preventDefault()
    if (!uploadFiles.length || !vocalClass) return
    setError('')
    setUploadMsg('')
    try {
      let lastRes = null
      for (const f of uploadFiles) {
        const form = new FormData()
        form.append('vocal_class', vocalClass)
        form.append('taxon_id', taxonId)
        form.append('file', f)
        const res = await fetch('/api/baselines/upload', { method: 'POST', body: form })
        const json = await res.json()
        if (!res.ok) throw new Error(json.detail || 'Upload failed')
        lastRes = json
      }
      setUploadMsg(`Uploaded ${uploadFiles.length} file(s) to '${vocalClass}' (pool: ${lastRes?.baseline_total ?? 0})`)
      setUploadFiles([])
      onRefreshStatus?.()
    } catch (err) {
      setError(err.message)
    }
  }

  const startAcousticTraining = async () => {
    setError('')
    const res = await fetch('/api/train/acoustic', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ taxon_id: taxonId, epochs, lr, val_ratio: 0.2, backbone: acousticBackbone }),
    })
    if (!res.ok) {
      const j = await res.json()
      setError(j.detail || 'Failed to start training')
    }
    pollTraining()
  }

  const startBehaviorTraining = async () => {
    setError('')
    const res = await fetch('/api/train/behavior', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epochs: behEpochs, lr: 0.001 }),
    })
    if (!res.ok) {
      const j = await res.json()
      setError(j.detail || 'Failed to start behavior training')
    }
    pollTraining()
  }

  const handleUploadPhotos = async (e) => {
    e.preventDefault()
    if (!photoClass.trim() || !photoFiles.length) return
    setError('')
    setPhotoMsg('')
    setBusy(true)
    try {
      const form = new FormData()
      form.append('photo_class', photoClass.trim())
      for (const f of photoFiles) form.append('files', f)
      const res = await fetch('/api/ml/visual/upload', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'Photo upload failed')
      setPhotoMsg(`Saved ${j.saved} photo(s) to '${j.class}' (total pool: ${j.pool_total})`)
      setPhotoFiles([])
      refreshMlStatus()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const startVisualTraining = async () => {
    setError('')
    const res = await fetch('/api/ml/visual/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epochs: visualEpochs, lr: 0.0005, val_ratio: 0.2, backbone: visualBackbone }),
    })
    if (!res.ok) {
      const j = await res.json()
      setError(j.detail || 'Failed to start photo training')
    }
    pollTraining()
  }

  const handleTestPhoto = async (picked) => {
    const f = picked || testPhoto
    if (!f) return
    setTestPhoto(f)
    setError('')
    try {
      const form = new FormData()
      form.append('file', f)
      const res = await fetch('/api/ml/visual/predict', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'Prediction failed')
      setTestPhotoRes(j)
    } catch (err) {
      setError(err.message)
    }
  }

  const handleHfIngest = async (e) => {
    e.preventDefault()
    if (!hfId.trim()) return
    setError('')
    setHfJob(null)
    try {
      const res = await fetch('/api/ml/huggingface/ingest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: hfId.trim(),
          config_name: hfConfig.trim() || null,
          split: hfSplit.trim() || 'train',
          label_col: hfLabelCol.trim(),
          taxon_id: taxonId,
          max_samples: Number(hfMax),
          target_modality: hfModality,
          auto_train: hfAutoTrain,
        }),
      })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'Failed to start HuggingFace ingest')
      setHfJobId(j.job_id)
      setHfJob(j)
    } catch (err) {
      setError(err.message)
    }
  }

  const handleZipIngest = async (e) => {
    e.preventDefault()
    if (!zipFile) return
    setBusy(true)
    setError('')
    setZipMsg('')
    try {
      const form = new FormData()
      form.append('file', zipFile)
      form.append('target_modality', zipModality)
      form.append('taxon_id', taxonId)
      const res = await fetch('/api/ml/zip/ingest', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'ZIP ingest failed')
      setZipMsg(`Imported ${j.ingested_count} item(s) across ${Object.keys(j.classes || {}).length} class(es).`)
      setZipFile(null)
      onRefreshStatus?.()
      refreshMlStatus()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const inspectCsv = async (f, savedName) => {
    setError('')
    try {
      const form = new FormData()
      if (f) form.append('file', f)
      else if (savedName) form.append('saved_csv', savedName)
      const res = await fetch('/api/ml/tabular/inspect', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'CSV inspect failed')
      setCsvMeta(j)
      if (j.columns?.length) setTargetCol(j.columns[j.columns.length - 1])
    } catch (err) {
      setError(err.message)
    }
  }

  const trainTabular = async () => {
    setBusy(true)
    setError('')
    try {
      const form = new FormData()
      if (csvFile) form.append('file', csvFile)
      else if (savedCsv) form.append('saved_csv', savedCsv)
      if (targetCol) form.append('target_col', targetCol)
      form.append('algorithm', tabAlgo)
      const res = await fetch('/api/ml/tabular/train', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'Tabular training failed')
      setTabRes(j)
      refreshMlStatus()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const predictTabular = async (f) => {
    if (!f) return
    setPredCsv(f)
    setBusy(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', f)
      const res = await fetch('/api/ml/tabular/predict', { method: 'POST', body: form })
      const j = await res.json()
      if (!res.ok) throw new Error(j.detail || 'Prediction failed')
      setPredRes(j)
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  const refreshPool = async () => {
    await fetch(`/api/pool/refresh?taxon_id=${encodeURIComponent(taxonId)}`, { method: 'POST' })
    onRefreshStatus?.()
    refreshMlStatus()
  }

  const acJob = trainState?.acoustic
  const visJob = trainState?.visual
  const behJob = trainState?.behavior
  const visualClasses = mlStatus?.visual?.classes || {}

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}
      {projectTrainingMetrics?.metrics && (
        <section className="panel space-y-3 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-xs font-semibold">Project Few-Shot Training · Round {projectTrainingMetrics.round}</h2>
              <p className="text-[11px] text-zinc-500">
                Seed {projectTrainingMetrics.metrics.seed} · {projectTrainingMetrics.metrics.evaluation_split} split · {projectTrainingMetrics.metrics.embedding_count} training slices
              </p>
            </div>
            <div className="flex gap-4 font-mono text-xs">
              <span>Macro-F1 {projectTrainingMetrics.metrics.macro_f1}</span>
              <span>PR-AUC {projectTrainingMetrics.metrics.macro_pr_auc ?? 'n/a'}</span>
            </div>
          </div>
          <div className="grid gap-3 lg:grid-cols-2">
            <PlotlyChart
              className="h-52 w-full"
              data={[{
                type: 'heatmap',
                x: projectTrainingMetrics.metrics.classes,
                y: projectTrainingMetrics.metrics.classes,
                z: projectTrainingMetrics.metrics.confusion_matrix,
                colorscale: 'Blues',
                showscale: false,
              }]}
              layout={{ xaxis: { title: 'Predicted' }, yaxis: { title: 'Actual', autorange: 'reversed' } }}
            />
            <div className="space-y-2">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-zinc-200 text-zinc-500">
                  <tr><th className="py-1 pr-2">Class</th><th className="py-1 pr-2">Precision</th><th className="py-1 pr-2">Recall</th><th className="py-1">F1</th></tr>
                </thead>
                <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                  {projectTrainingMetrics.metrics.per_class.map((row) => (
                    <tr key={row.class}>
                      <td className="py-1 pr-2 font-sans">{row.class}</td>
                      <td className="py-1 pr-2">{row.precision}</td>
                      <td className="py-1 pr-2">{row.recall}</td>
                      <td className="py-1">{row.f1}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {projectTrainingMetrics.history?.length > 1 && (
                <div className="text-[11px] text-zinc-500">
                  Prior rounds: {projectTrainingMetrics.history.slice(0, -1).map((round) => (
                    `${round.architecture} F1 ${round.metrics.macro_f1}`
                  )).join(' · ')}
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      <div className="grid gap-3 sm:grid-cols-4">
        <div className="panel p-3.5">
          <div className="label-caps">Acoustic Model ({taxonId})</div>
          <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
            {status?.models?.acoustic_resnet?.ready ? 'TRAINED RESNET-18' : status?.baseline_pool?.total ? 'ZERO-SHOT READY' : 'AWAITING DATA'}
          </div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Photo / Dolphin ID ML</div>
          <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
            {mlStatus?.visual?.ready ? `TRAINED (${Object.keys(visualClasses).length} classes)` : `${mlStatus?.visual?.pool_total || 0} ref photos`}
          </div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Tabular / Behavior ML</div>
          <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
            {mlStatus?.tabular?.ready ? 'MODEL READY' : `${mlStatus?.tabular?.csv_files?.length || 0} CSV(s)`}
          </div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Behavior LSTM</div>
          <div className="mt-1 font-mono text-xs font-semibold text-zinc-900">
            {status?.models?.behavior_lstm?.ready ? 'READY' : 'HEURISTIC'}
          </div>
        </div>
      </div>

      {/* Sub-mode switcher */}
      <div className="flex flex-wrap gap-2">
        {LAB_MODES.map((m) => {
          const Icon = m.icon
          const active = subMode === m.id
          return (
            <button
              key={m.id}
              type="button"
              onClick={() => setSubMode(m.id)}
              className={`inline-flex items-center gap-2 rounded-md border px-3 py-2 text-xs font-medium transition-colors cursor-pointer ${
                active
                  ? 'border-zinc-900 bg-zinc-900 text-white'
                  : 'border-zinc-300 bg-white text-zinc-700 hover:bg-zinc-50'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {m.label}
            </button>
          )
        })}
      </div>

      {/* 1. ACOUSTIC SIGNALS */}
      {subMode === 'acoustic' && (
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="panel p-4 space-y-4">
            <div className="flex items-center justify-between border-b border-zinc-100 pb-2.5">
              <span className="text-xs font-semibold text-zinc-900">
                1. Acoustic Classes &amp; Audio Uploads ({taxonId})
              </span>
              <button type="button" onClick={refreshPool} className="btn-secondary">
                <RefreshCw className="h-3 w-3" /> Refresh
              </button>
            </div>

            {classes.length === 0 ? (
              <div className="panel-muted p-3 text-xs text-zinc-600 space-y-2">
                <div>No acoustic classes yet. Create classes or quick-add below:</div>
                <div className="flex flex-wrap gap-1.5">
                  {suggested.map((s) => (
                    <button key={s} type="button" onClick={() => createClassByName(s)} className="btn-secondary px-2.5 py-1 text-[11px]">
                      + {s}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {classes.map((cls) => (
                  <div key={cls} className="panel-muted p-2.5">
                    <div className="label-caps truncate">{cls}</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-zinc-900">
                      {status?.baseline_pool?.counts?.[cls.toUpperCase()] || 0}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault()
                createClassByName(newClassName)
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                placeholder="New class name (e.g. clicks, whistles, burst_pulses)"
                value={newClassName}
                onChange={(e) => setNewClassName(e.target.value)}
                className="input-field flex-1 font-mono"
              />
              <button type="submit" disabled={!newClassName.trim()} className="btn-secondary">
                <Plus className="h-3.5 w-3.5" /> Add Class
              </button>
            </form>

            <form onSubmit={handleUploadSamples} className="flex flex-wrap items-center gap-2">
              <select value={vocalClass} onChange={(e) => setVocalClass(e.target.value)} disabled={!classes.length} className="input-field">
                {!classes.length && <option value="">Create class first</option>}
                {classes.map((cls) => (
                  <option key={cls} value={cls}>{cls}</option>
                ))}
              </select>
              <label className="btn-secondary flex-1">
                <Upload className="h-3.5 w-3.5" />
                <span className="truncate">
                  {uploadFiles.length ? `${uploadFiles.length} file(s) selected` : 'Select .wav/.mp3/.flac or .png'}
                </span>
                <input
                  type="file"
                  multiple
                  accept=".wav,.mp3,.flac,.ogg,.png,.jpg,.jpeg"
                  className="hidden"
                  onChange={(e) => setUploadFiles(Array.from(e.target.files || []))}
                />
              </label>
              <button type="submit" disabled={!uploadFiles.length || !vocalClass} className="btn-primary">Upload</button>
            </form>
            {uploadMsg && <p className="text-xs text-emerald-700">{uploadMsg}</p>}
          </div>

          <div className="panel p-4 space-y-4">
            <div className="border-b border-zinc-100 pb-2.5">
              <div className="text-xs font-semibold text-zinc-900">2. Train Acoustic Vision Backbone ({taxonId})</div>
              <div className="text-[11px] text-zinc-500">
                Saves <code className="font-mono">{status?.models?.acoustic_resnet?.path}</code> and computes Confusion Matrix.
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <label className="block">
                <span className="mb-1 block text-zinc-500">Backbone</span>
                <select value={acousticBackbone} onChange={(e) => setAcousticBackbone(e.target.value)} className="input-field w-full font-mono">
                  {(status?.models?.supported_backbones || ['resnet18', 'convnext_tiny', 'efficientnet_b0', 'mobilenet_v3_large', 'resnet50']).map((b) => (
                    <option key={b} value={b}>{b}</option>
                  ))}
                </select>
              </label>
              <label className="block">
                <span className="mb-1 block text-zinc-500">Epochs</span>
                <input type="number" min="1" max="100" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-zinc-500">Learning Rate</span>
                <input type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
            </div>

            <div className="flex items-center justify-between">
              <span className="font-mono text-[11px] text-zinc-600">{acJob?.message || 'Ready'}</span>
              <button type="button" onClick={startAcousticTraining} disabled={acJob?.status === 'running' || classes.length === 0} className="btn-primary">
                {acJob?.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Train {acousticBackbone}
              </button>
            </div>

            {acJob?.history?.length > 0 && (
              <PlotlyChart
                className="h-44 w-full"
                data={[
                  { type: 'scatter', mode: 'lines+markers', name: 'Train Loss', x: acJob.history.map((h) => h.epoch), y: acJob.history.map((h) => h.train_loss), line: { color: '#18181b' } },
                  { type: 'scatter', mode: 'lines+markers', name: 'Acc', x: acJob.history.map((h) => h.epoch), y: acJob.history.map((h) => h.val_acc ?? h.train_acc), line: { color: '#1d4ed8' } },
                ]}
                layout={{ xaxis: { title: 'Epoch' } }}
              />
            )}

            {acJob?.result?.evaluation && (
              <div className="space-y-3 border-t border-zinc-100 pt-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-zinc-900">Validation Confusion Matrix ({acJob.result.evaluation.split})</span>
                  <span className="font-mono text-zinc-600">Macro F1: {acJob.result.evaluation.macro_f1}</span>
                </div>
                <div className="grid gap-3 lg:grid-cols-2 items-start">
                  <PlotlyChart
                    className="h-48 w-full"
                    data={[{ type: 'heatmap', x: acJob.result.evaluation.classes, y: acJob.result.evaluation.classes, z: acJob.result.evaluation.confusion_matrix, colorscale: 'Blues', showscale: false }]}
                    layout={{ margin: { l: 72, r: 16, t: 16, b: 48 }, xaxis: { title: 'Predicted' }, yaxis: { title: 'Actual', autorange: 'reversed' } }}
                  />
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-zinc-200 text-zinc-500">
                      <tr><th className="py-1 pr-2">Class</th><th className="py-1 pr-2">Prec</th><th className="py-1 pr-2">Rec</th><th className="py-1">F1</th></tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100 font-mono tabular-nums">
                      {acJob.result.evaluation.per_class.map((row) => (
                        <tr key={row.class}>
                          <td className="py-1 pr-2 font-sans text-zinc-900">{row.class}</td>
                          <td className="py-1 pr-2">{row.precision}</td>
                          <td className="py-1 pr-2">{row.recall}</td>
                          <td className="py-1 font-semibold">{row.f1}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 2. DOLPHIN & WILDLIFE PHOTOS */}
      {subMode === 'visual' && (
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="panel p-4 space-y-4">
            <div className="border-b border-zinc-100 pb-2.5">
              <div className="text-xs font-semibold text-zinc-900">1. Upload Dolphin / Wildlife Photos by Class</div>
              <div className="text-[11px] text-zinc-500">
                Train on dorsal fin photo-IDs, dolphin species, behaviors, or any custom images saved under <code className="font-mono">raw_photos/</code>.
              </div>
            </div>

            {Object.keys(visualClasses).length > 0 && (
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                {Object.entries(visualClasses).map(([cls, cnt]) => (
                  <div key={cls} className="panel-muted p-2.5">
                    <div className="label-caps truncate">{cls}</div>
                    <div className="mt-0.5 font-mono text-sm font-semibold text-zinc-900">{cnt} pics</div>
                  </div>
                ))}
              </div>
            )}

            <form onSubmit={handleUploadPhotos} className="space-y-2.5 text-xs">
              <div className="flex gap-2">
                <input
                  type="text"
                  placeholder="Class name (e.g. bottlenose_fin_a, spinner, foraging)"
                  value={photoClass}
                  onChange={(e) => setPhotoClass(e.target.value)}
                  className="input-field flex-1 font-mono"
                />
                <label className="btn-secondary">
                  <Upload className="h-3.5 w-3.5" />
                  <span>{photoFiles.length ? `${photoFiles.length} pic(s)` : 'Select Photos'}</span>
                  <input type="file" multiple accept=".png,.jpg,.jpeg,.webp,.bmp" className="hidden" onChange={(e) => setPhotoFiles(Array.from(e.target.files || []))} />
                </label>
                <button type="submit" disabled={busy || !photoClass.trim() || !photoFiles.length} className="btn-primary">Upload</button>
              </div>
              {photoMsg && <p className="text-emerald-700">{photoMsg}</p>}
            </form>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-100 pt-3 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-zinc-500">Backbone</span>
                <select value={visualBackbone} onChange={(e) => setVisualBackbone(e.target.value)} className="input-field font-mono">
                  {(status?.models?.supported_backbones || ['resnet18', 'convnext_tiny', 'efficientnet_b0', 'mobilenet_v3_large', 'resnet50']).map((b) => (
                    <option key={b} value={b}>{b}</option>
                  ))}
                </select>
                <span className="text-zinc-500">Epochs</span>
                <input type="number" min="1" max="50" value={visualEpochs} onChange={(e) => setVisualEpochs(Number(e.target.value))} className="input-field w-16 font-mono" />
              </div>
              <span className="font-mono text-[11px] text-zinc-600">{visJob?.message || 'Ready'}</span>
              <button type="button" onClick={startVisualTraining} disabled={visJob?.status === 'running' || Object.keys(visualClasses).length < 2} className="btn-primary">
                {visJob?.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Train Photo AI
              </button>
            </div>
          </div>

          <div className="panel p-4 space-y-4">
            <div className="flex items-center justify-between border-b border-zinc-100 pb-2.5">
              <div>
                <div className="text-xs font-semibold text-zinc-900">2. Identify Any Dolphin / Wildlife Photo</div>
                <div className="text-[11px] text-zinc-500">Uses trained ResNet-18 or zero-shot visual similarity matching.</div>
              </div>
              <label className="btn-primary">
                <Upload className="h-3.5 w-3.5" />
                <span>Identify Photo</span>
                <input type="file" accept=".png,.jpg,.jpeg,.webp,.bmp" className="hidden" onChange={(e) => handleTestPhoto(e.target.files?.[0])} />
              </label>
            </div>

            {testPhotoRes ? (
              <div className="space-y-3">
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <div className="label-caps mb-1">Uploaded Photo</div>
                    <img src={testPhotoRes.image_b64} alt="Query" className="h-36 w-full rounded border border-zinc-200 object-contain bg-zinc-50" />
                  </div>
                  {testPhotoRes.analysis.match_image_b64 && (
                    <div>
                      <div className="label-caps mb-1">Closest Match ({testPhotoRes.analysis.match_label})</div>
                      <img src={testPhotoRes.analysis.match_image_b64} alt="Match" className="h-36 w-full rounded border border-zinc-200 object-contain bg-zinc-50" />
                    </div>
                  )}
                </div>
                <div className="panel-muted p-3 flex items-center justify-between text-xs">
                  <span className="font-semibold text-zinc-900">
                    Prediction: {testPhotoRes.analysis.pred_label.toUpperCase()} ({testPhotoRes.analysis.pred_conf}%)
                  </span>
                  <span className="font-mono text-[11px] text-zinc-500">{testPhotoRes.analysis.inference_mode}</span>
                </div>
              </div>
            ) : (
              <p className="py-10 text-center text-xs text-zinc-500">Upload a dolphin or wildlife photo to classify and find its closest visual match.</p>
            )}
          </div>
        </div>
      )}

      {/* 3. HUGGINGFACE & ZIP IMPORTER */}
      {subMode === 'import' && (
        <div className="grid gap-5 lg:grid-cols-2">
          <form onSubmit={handleHfIngest} className="panel p-4 space-y-3">
            <div className="border-b border-zinc-100 pb-2.5">
              <div className="text-xs font-semibold text-zinc-900">HuggingFace Dataset Importer (Audio, Photos, or Tabular)</div>
              <div className="text-[11px] text-zinc-500">
                Stream samples directly from HuggingFace Hub without downloading huge archives. Auto-detects audio, images, or CSV tables.
              </div>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-2 text-xs">
              <label className="block sm:col-span-2">
                <span className="mb-1 block text-[11px] text-zinc-500">HuggingFace Dataset ID</span>
                <input type="text" placeholder="e.g. DBD-research-group/BirdSet, ashraq/esc50, beans" value={hfId} onChange={(e) => setHfId(e.target.value)} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Subset / Config (optional)</span>
                <input type="text" placeholder="default" value={hfConfig} onChange={(e) => setHfConfig(e.target.value)} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Split</span>
                <input type="text" value={hfSplit} onChange={(e) => setHfSplit(e.target.value)} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Label Column (blank = auto)</span>
                <input type="text" placeholder="label / species / ebird_code" value={hfLabelCol} onChange={(e) => setHfLabelCol(e.target.value)} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Max Samples</span>
                <input type="number" min="5" max="2000" value={hfMax} onChange={(e) => setHfMax(Number(e.target.value))} className="input-field w-full font-mono" />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-zinc-500">Modality</span>
                <select value={hfModality} onChange={(e) => setHfModality(e.target.value)} className="input-field w-full">
                  <option value="auto">Auto-Detect</option>
                  <option value="audio">Audio → Spectrograms</option>
                  <option value="image">Images / Dolphin Pics</option>
                  <option value="tabular">Tabular → CSV</option>
                </select>
              </label>
              <label className="flex items-end pb-1.5 gap-2 text-zinc-700 cursor-pointer">
                <input type="checkbox" checked={hfAutoTrain} onChange={(e) => setHfAutoTrain(e.target.checked)} className="accent-zinc-900" />
                <span>Auto-Train Model after ingest</span>
              </label>
            </div>

            <div className="flex items-center justify-between pt-1">
              <span className="font-mono text-[11px] text-zinc-600">{hfJob?.message || 'Ready to stream'}</span>
              <button type="submit" disabled={!hfId.trim() || hfJob?.status === 'running'} className="btn-primary">
                {hfJob?.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Ingest from HuggingFace
              </button>
            </div>
          </form>

          <form onSubmit={handleZipIngest} className="panel p-4 space-y-4">
            <div className="border-b border-zinc-100 pb-2.5">
              <div className="text-xs font-semibold text-zinc-900">Bulk ZIP Dataset Importer</div>
              <div className="text-[11px] text-zinc-500">
                Upload any <code className="font-mono">.zip</code> organized by folders (<code className="font-mono">class_name/file.wav</code> or <code className="font-mono">dolphin_id/pic.jpg</code>) or containing CSVs.
              </div>
            </div>

            <label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-zinc-300 bg-zinc-50 p-6 text-center hover:border-zinc-500">
              <FolderArchive className="mb-2 h-5 w-5 text-zinc-500" />
              <span className="text-xs font-medium text-zinc-800">{zipFile ? zipFile.name : 'Select labeled .zip dataset archive'}</span>
              <input type="file" accept=".zip" className="hidden" onChange={(e) => setZipFile(e.target.files?.[0] || null)} />
            </label>

            <div className="flex items-center justify-between gap-3 text-xs">
              <select value={zipModality} onChange={(e) => setZipModality(e.target.value)} className="input-field">
                <option value="auto">Auto-Detect Contents</option>
                <option value="image">Photos → Visual ID</option>
                <option value="audio">Audio / Specs → Acoustic AI</option>
              </select>
              <button type="submit" disabled={busy || !zipFile} className="btn-primary">
                {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                Extract &amp; Import ZIP
              </button>
            </div>
            {zipMsg && <p className="text-xs text-emerald-700">{zipMsg}</p>}
          </form>
        </div>
      )}

      {/* 4. TABULAR / BEHAVIOR DATA ML */}
      {subMode === 'tabular' && (
        <div className="grid gap-5 lg:grid-cols-2">
          <div className="panel p-4 space-y-4">
            <div className="border-b border-zinc-100 pb-2.5">
              <div className="text-xs font-semibold text-zinc-900">1. Train on Any CSV / Behavior / Acoustic Table</div>
              <div className="text-[11px] text-zinc-500">
                Feed exported <code className="font-mono">bioacoustics_dataset.csv</code>, tag/sensor telemetry, or HuggingFace CSVs to learn behaviors or call classes.
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <label className="btn-secondary">
                <Upload className="h-3.5 w-3.5" />
                <span>{csvFile ? csvFile.name : 'Upload CSV'}</span>
                <input
                  type="file"
                  accept=".csv"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null
                    setCsvFile(f)
                    setSavedCsv('')
                    if (f) inspectCsv(f, '')
                  }}
                />
              </label>
              {(mlStatus?.tabular?.csv_files?.length || 0) > 0 && (
                <select
                  value={savedCsv}
                  onChange={(e) => {
                    setSavedCsv(e.target.value)
                    setCsvFile(null)
                    if (e.target.value) inspectCsv(null, e.target.value)
                  }}
                  className="input-field"
                >
                  <option value="">Or pick saved/HF CSV...</option>
                  {mlStatus.tabular.csv_files.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              )}
            </div>

            {csvMeta && (
              <div className="space-y-3 border-t border-zinc-100 pt-3 text-xs">
                <div className="font-mono text-[11px] text-zinc-600">
                  {csvMeta.filename} · {csvMeta.rows} rows × {csvMeta.columns.length} cols
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-zinc-500">Target Column to Predict</span>
                    <select value={targetCol} onChange={(e) => setTargetCol(e.target.value)} className="input-field w-full font-mono">
                      {csvMeta.columns.map((c) => (
                        <option key={c} value={c}>{c}</option>
                      ))}
                    </select>
                  </label>
                  <label className="block">
                    <span className="mb-1 block text-[11px] text-zinc-500">Algorithm</span>
                    <select value={tabAlgo} onChange={(e) => setTabAlgo(e.target.value)} className="input-field w-full">
                      <option value="random_forest">Random Forest</option>
                      <option value="gradient_boosting">Gradient Boosting</option>
                      <option value="logistic">Logistic Regression</option>
                    </select>
                  </label>
                </div>
                <button type="button" onClick={trainTabular} disabled={busy} className="btn-primary">
                  {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Train Classifier
                </button>
              </div>
            )}

            {tabRes && (
              <div className="space-y-2 border-t border-zinc-100 pt-3 text-xs">
                <div className="font-semibold text-emerald-700">
                  Trained on {tabRes.rows_trained} rows · Val Acc: {(tabRes.val_acc * 100).toFixed(1)}% · Macro F1: {tabRes.evaluation.macro_f1}
                </div>
                {tabRes.feature_importances?.length > 0 && (
                  <PlotlyChart
                    className="h-44 w-full"
                    data={[{ type: 'bar', orientation: 'h', x: tabRes.feature_importances.map((f) => f.importance).reverse(), y: tabRes.feature_importances.map((f) => f.feature).reverse(), marker: { color: '#18181b' } }]}
                    layout={{ margin: { l: 110, r: 16, t: 20, b: 28 }, title: { text: 'Top Predictive Features', font: { size: 11 } } }}
                  />
                )}
              </div>
            )}
          </div>

          <div className="panel p-4 space-y-4">
            <div className="flex items-center justify-between border-b border-zinc-100 pb-2.5">
              <div>
                <div className="text-xs font-semibold text-zinc-900">2. Predict Behaviors / Signals on New CSV</div>
                <div className="text-[11px] text-zinc-500">Upload unlabeled observations matching your trained schema.</div>
              </div>
              <label className="btn-primary">
                <Upload className="h-3.5 w-3.5" />
                <span>{predCsv ? predCsv.name : 'Predict CSV'}</span>
                <input type="file" accept=".csv" className="hidden" onChange={(e) => predictTabular(e.target.files?.[0])} />
              </label>
            </div>

            {predRes ? (
              <div className="overflow-x-auto max-h-72">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-zinc-200 text-zinc-500">
                    <tr><th className="py-1.5 pr-3">Row</th><th className="py-1.5 pr-3">Predicted ({predRes.target_col})</th><th className="py-1.5">Confidence</th></tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-100 font-mono">
                    {predRes.predictions.map((p) => (
                      <tr key={p.row}>
                        <td className="py-1.5 pr-3 text-zinc-500">#{p.row}</td>
                        <td className="py-1.5 pr-3 font-sans font-medium text-zinc-900">{p.predicted}</td>
                        <td className="py-1.5 text-zinc-600">{p.confidence}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="py-10 text-center text-xs text-zinc-500">Train a tabular classifier on the left, then upload a CSV here to predict behaviors or acoustic classes.</p>
            )}
          </div>
        </div>
      )}

      {/* Behavior LSTM Section (always accessible below) */}
      <div className="panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-2.5">
          <div>
            <div className="text-xs font-semibold text-zinc-900">Behavior LSTM (Video Skeletal Trajectories)</div>
            <div className="text-[11px] text-zinc-500">
              Trains on <code className="font-mono">.npy</code> kinematic sequences harvested in <strong>Kinematic Sentinel</strong> (<code className="font-mono">behavior_data/</code>).
            </div>
          </div>
          <div className="flex items-center gap-2">
            <input type="number" min="20" max="500" value={behEpochs} onChange={(e) => setBehEpochs(Number(e.target.value))} className="input-field w-20 font-mono" />
            <button type="button" onClick={startBehaviorTraining} disabled={behJob?.status === 'running'} className="btn-primary">
              {behJob?.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Train LSTM
            </button>
          </div>
        </div>

        <div className="grid grid-cols-4 gap-2">
          {[
            ['stand', 'UPRIGHT'],
            ['walk', 'TRANSIT'],
            ['sit', 'PERCHED'],
            ['roll', 'RESTING'],
          ].map(([cls, lbl]) => (
            <div key={cls} className="panel-muted p-2.5">
              <div className="label-caps">{lbl}</div>
              <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-zinc-900">
                {status?.datasets?.behavior_data?.[cls] || 0}
              </div>
            </div>
          ))}
        </div>

        <div className="font-mono text-[11px] text-zinc-600">{behJob?.message || 'Ready'}</div>

        {behJob?.history?.length > 0 && (
          <PlotlyChart
            className="h-44 w-full"
            data={[
              { type: 'scatter', mode: 'lines', name: 'Loss', x: behJob.history.map((h) => h.epoch), y: behJob.history.map((h) => h.loss), line: { color: '#b45309' } },
              { type: 'scatter', mode: 'lines', name: 'Accuracy', x: behJob.history.map((h) => h.epoch), y: behJob.history.map((h) => h.acc), line: { color: '#18181b' } },
            ]}
            layout={{ xaxis: { title: 'Epoch' } }}
          />
        )}
      </div>

      {status?.ecosystem_backends && (
        <div className="panel p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div>
            <div className="font-semibold text-zinc-900">Ecosystem Packages Status</div>
            <div className="text-[11px] text-zinc-500">
              Optional external bioacoustics libraries detected in the Python environment (built-in DSP, ML &amp; HuggingFace work offline/standalone).
            </div>
          </div>
          <div className="flex flex-wrap gap-2 font-mono text-[11px]">
            {Object.entries(status.ecosystem_backends).map(([pkg, installed]) => (
              <span
                key={pkg}
                className={`rounded border px-2 py-0.5 ${
                  installed ? 'border-emerald-200 bg-emerald-50 text-emerald-700' : 'border-zinc-200 bg-zinc-50 text-zinc-500'
                }`}
              >
                {pkg}: {installed ? 'installed' : 'not installed'}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
