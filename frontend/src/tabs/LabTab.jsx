import React, { useEffect, useState } from 'react'
import { Loader2, Plus, RefreshCw, Upload } from 'lucide-react'
import PlotlyChart from '../components/PlotlyChart'

export default function LabTab({ taxonId, status, onRefreshStatus }) {
  const classes = status?.classes || []
  const suggested = status?.taxon?.suggested_classes || ['clicks', 'notes', 'whistles', 'calls']
  const [vocalClass, setVocalClass] = useState(classes[0] || '')
  const [newClassName, setNewClassName] = useState('')
  const [uploadFiles, setUploadFiles] = useState([])
  const [uploadMsg, setUploadMsg] = useState('')
  const [epochs, setEpochs] = useState(12)
  const [lr, setLr] = useState(0.0005)
  const [behEpochs, setBehEpochs] = useState(150)
  const [trainState, setTrainState] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    if (classes.length && !classes.includes(vocalClass)) {
      setVocalClass(classes[0])
    } else if (!classes.length) {
      setVocalClass('')
    }
  }, [classes, vocalClass])

  const pollTraining = () => {
    fetch('/api/train/status')
      .then((r) => r.json())
      .then((d) => setTrainState(d))
      .catch(() => {})
  }

  useEffect(() => {
    pollTraining()
    const timer = setInterval(pollTraining, 1500)
    return () => clearInterval(timer)
  }, [])

  useEffect(() => {
    if (
      trainState?.acoustic?.status === 'completed' ||
      trainState?.behavior?.status === 'completed'
    ) {
      onRefreshStatus?.()
    }
  }, [trainState?.acoustic?.status, trainState?.behavior?.status])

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
      body: JSON.stringify({ taxon_id: taxonId, epochs, lr, val_ratio: 0.2 }),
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

  const refreshPool = async () => {
    await fetch(`/api/pool/refresh?taxon_id=${encodeURIComponent(taxonId)}`, { method: 'POST' })
    onRefreshStatus?.()
  }

  const acJob = trainState?.acoustic
  const behJob = trainState?.behavior

  return (
    <div className="space-y-5">
      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      <div className="grid gap-3 sm:grid-cols-4">
        <div className="panel p-3.5">
          <div className="label-caps">Active Taxon</div>
          <div className="mt-1 font-mono text-sm font-semibold uppercase text-zinc-900">{taxonId}</div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Acoustic Classifier</div>
          <div className="mt-1 font-mono text-sm font-semibold text-zinc-900">
            {status?.models?.acoustic_resnet?.ready
              ? 'TRAINED'
              : status?.baseline_pool?.total
                ? 'ZERO-SHOT'
                : 'AWAITING DATA'}
          </div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Active Classes</div>
          <div className="mt-1 font-mono text-sm font-semibold tabular-nums text-zinc-900">
            {classes.length}
          </div>
        </div>
        <div className="panel p-3.5">
          <div className="label-caps">Behavior LSTM</div>
          <div className="mt-1 font-mono text-sm font-semibold text-zinc-900">
            {status?.models?.behavior_lstm?.ready ? 'READY' : 'HEURISTIC'}
          </div>
        </div>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <div className="panel p-4 space-y-4">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-2.5">
            <span className="text-xs font-semibold text-zinc-900">
              1. Classes &amp; Reference Uploads ({taxonId})
            </span>
            <button type="button" onClick={refreshPool} className="btn-secondary">
              <RefreshCw className="h-3 w-3" /> Refresh
            </button>
          </div>

          {classes.length === 0 ? (
            <div className="panel-muted p-3 text-xs text-zinc-600 space-y-2">
              <div>No classes created yet. Create custom classes (e.g. clicks, notes, whistles) or quick-add below:</div>
              <div className="flex flex-wrap gap-1.5">
                {suggested.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => createClassByName(s)}
                    className="btn-secondary px-2.5 py-1 text-[11px]"
                  >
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
              placeholder="New class name (e.g. clicks, notes, whistles)"
              value={newClassName}
              onChange={(e) => setNewClassName(e.target.value)}
              className="input-field flex-1 font-mono"
            />
            <button type="submit" disabled={!newClassName.trim()} className="btn-secondary">
              <Plus className="h-3.5 w-3.5" /> Add Class
            </button>
          </form>

          <form onSubmit={handleUploadSamples} className="flex flex-wrap items-center gap-2">
            <select
              value={vocalClass}
              onChange={(e) => setVocalClass(e.target.value)}
              disabled={!classes.length}
              className="input-field"
            >
              {!classes.length && <option value="">Create class first</option>}
              {classes.map((cls) => (
                <option key={cls} value={cls}>
                  {cls}
                </option>
              ))}
            </select>
            <label className="btn-secondary flex-1">
              <Upload className="h-3.5 w-3.5" />
              <span className="truncate">
                {uploadFiles.length ? `${uploadFiles.length} file(s) selected` : 'Select .wav/.mp3/.flac or .png/.jpg'}
              </span>
              <input
                type="file"
                multiple
                accept=".wav,.mp3,.flac,.ogg,.png,.jpg,.jpeg"
                className="hidden"
                onChange={(e) => setUploadFiles(Array.from(e.target.files || []))}
              />
            </label>
            <button type="submit" disabled={!uploadFiles.length || !vocalClass} className="btn-primary">
              Upload
            </button>
          </form>
          {uploadMsg && <p className="text-xs text-emerald-700">{uploadMsg}</p>}
        </div>

        <div className="panel p-4 space-y-4">
          <div className="border-b border-zinc-100 pb-2.5">
            <div className="text-xs font-semibold text-zinc-900">2. Train Acoustic ResNet-18 ({taxonId})</div>
            <div className="text-[11px] text-zinc-500">
              Compiles your uploaded <code className="font-mono">raw_images/</code> classes and saves <code className="font-mono">{status?.models?.acoustic_resnet?.path}</code>.
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <label className="block">
              <span className="mb-1 block text-zinc-500">Epochs</span>
              <input
                type="number"
                min="1"
                max="100"
                value={epochs}
                onChange={(e) => setEpochs(Number(e.target.value))}
                className="input-field w-full font-mono"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-zinc-500">Learning Rate</span>
              <input
                type="number"
                step="0.0001"
                value={lr}
                onChange={(e) => setLr(Number(e.target.value))}
                className="input-field w-full font-mono"
              />
            </label>
          </div>

          <div className="flex items-center justify-between">
            <span className="font-mono text-[11px] text-zinc-600">{acJob?.message || 'Ready'}</span>
            <button
              type="button"
              onClick={startAcousticTraining}
              disabled={acJob?.status === 'running' || classes.length === 0}
              className="btn-primary"
            >
              {acJob?.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
              Train ResNet-18
            </button>
          </div>

          {acJob?.history?.length > 0 && (
            <PlotlyChart
              className="h-48 w-full"
              data={[
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Train Loss',
                  x: acJob.history.map((h) => h.epoch),
                  y: acJob.history.map((h) => h.train_loss),
                  line: { color: '#18181b' },
                },
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'Acc',
                  x: acJob.history.map((h) => h.epoch),
                  y: acJob.history.map((h) => h.val_acc ?? h.train_acc),
                  line: { color: '#1d4ed8' },
                },
              ]}
              layout={{ xaxis: { title: 'Epoch' } }}
            />
          )}
        </div>
      </div>

      <div className="panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-zinc-100 pb-2.5">
          <div>
            <div className="text-xs font-semibold text-zinc-900">Train Behavior LSTM</div>
            <div className="text-[11px] text-zinc-500">
              Trains on <code className="font-mono">.npy</code> skeletal sequences in <code className="font-mono">behavior_data/</code>.
            </div>
          </div>
          <div className="flex items-center gap-2">
            <input
              type="number"
              min="20"
              max="500"
              value={behEpochs}
              onChange={(e) => setBehEpochs(Number(e.target.value))}
              className="input-field w-20 font-mono"
            />
            <button
              type="button"
              onClick={startBehaviorTraining}
              disabled={behJob?.status === 'running'}
              className="btn-primary"
            >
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
          ].map(([cls, label]) => (
            <div key={cls} className="panel-muted p-2.5">
              <div className="label-caps">{label}</div>
              <div className="mt-0.5 font-mono text-sm font-semibold tabular-nums text-zinc-900">
                {status?.datasets?.behavior_data?.[cls] || 0}
              </div>
            </div>
          ))}
        </div>

        <div className="font-mono text-[11px] text-zinc-600">{behJob?.message || 'Ready'}</div>

        {behJob?.history?.length > 0 && (
          <PlotlyChart
            className="h-48 w-full"
            data={[
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Loss',
                x: behJob.history.map((h) => h.epoch),
                y: behJob.history.map((h) => h.loss),
                line: { color: '#b45309' },
              },
              {
                type: 'scatter',
                mode: 'lines',
                name: 'Accuracy',
                x: behJob.history.map((h) => h.epoch),
                y: behJob.history.map((h) => h.acc),
                line: { color: '#18181b' },
              },
            ]}
            layout={{ xaxis: { title: 'Epoch' } }}
          />
        )}
      </div>
    </div>
  )
}
