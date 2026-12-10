import React, { useCallback, useEffect, useState } from 'react'
import AnalyzerTab from './tabs/AnalyzerTab'
import DolphinTab from './tabs/DolphinTab'
import ForensicsTab from './tabs/ForensicsTab'
import BatchTab from './tabs/BatchTab'
import RadarTab from './tabs/RadarTab'
import SentinelTab from './tabs/SentinelTab'
import LabTab from './tabs/LabTab'

const TABS = [
  { id: 'analyzer', label: 'Slicer & Classifier' },
  { id: 'dolphin', label: 'Dolphin Lab' },
  { id: 'forensics', label: 'Forensics' },
  { id: 'batch', label: 'Batch' },
  { id: 'radar', label: 'Live Radar' },
  { id: 'sentinel', label: 'Kinematic Sentinel' },
  { id: 'lab', label: 'Models & Data' },
]

export default function App() {
  const [activeTab, setActiveTab] = useState('analyzer')
  const [taxonId, setTaxonId] = useState('universal')
  const [taxaList, setTaxaList] = useState([])
  const [cmap, setCmap] = useState('gray')
  const [status, setStatus] = useState(null)

  const refreshTaxa = useCallback(() => {
    fetch('/api/taxa')
      .then((r) => r.json())
      .then((d) => setTaxaList(d.taxa || []))
      .catch(() => {})
  }, [])

  const refreshStatus = useCallback(() => {
    fetch(`/api/status?taxon_id=${encodeURIComponent(taxonId)}`)
      .then((r) => r.json())
      .then((d) => setStatus(d))
      .catch(() => {})
  }, [taxonId])

  useEffect(() => {
    refreshTaxa()
  }, [refreshTaxa])

  useEffect(() => {
    refreshStatus()
  }, [refreshStatus])

  const activeTaxon = status?.taxon || taxaList.find((t) => t.id === taxonId)

  return (
    <div className="min-h-screen bg-[#F6F6F4] text-zinc-900">
      <header className="sticky top-0 z-30 border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-baseline gap-3">
            <h1 className="text-sm font-semibold tracking-tight text-zinc-900">
              Bioacoustics Suite
            </h1>
            <span className="hidden text-xs text-zinc-400 md:inline">
              Avian · Marine Mammals · Wildlife
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="flex items-center gap-1.5 text-zinc-500">
              <span>Taxon</span>
              <select
                value={taxonId}
                onChange={(e) => setTaxonId(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-1 text-[11px] font-medium text-zinc-900 focus:border-zinc-900 focus:outline-none"
              >
                {(taxaList.length ? taxaList : [{ id: 'universal', name: 'Universal Multi-Taxa' }]).map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex items-center gap-1.5 text-zinc-500">
              <span>Colormap</span>
              <select
                value={cmap}
                onChange={(e) => setCmap(e.target.value)}
                className="rounded border border-zinc-300 bg-white px-2 py-1 font-mono text-[11px] text-zinc-800 focus:border-zinc-900 focus:outline-none"
              >
                {['gray', 'magma', 'viridis', 'inferno', 'plasma', 'coolwarm'].map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>

            <div className="flex items-center gap-1.5 border-l border-zinc-200 pl-3 font-mono text-[11px] tabular-nums text-zinc-600">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  status ? (status.cuda_available ? 'bg-emerald-600' : 'bg-zinc-900') : 'bg-zinc-300'
                }`}
              />
              {status
                ? `${status.device.toUpperCase()} · ${status.baseline_pool.total} refs · ${activeTaxon?.fmin ?? 20}–${activeTaxon?.fmax ?? 16000} Hz`
                : 'offline'}
            </div>
          </div>
        </div>

        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <nav className="-mb-px flex gap-6 overflow-x-auto">
            {TABS.map((t) => {
              const active = activeTab === t.id
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`shrink-0 border-b-2 py-2.5 text-xs font-medium transition-colors cursor-pointer ${
                    active
                      ? 'border-zinc-900 text-zinc-900'
                      : 'border-transparent text-zinc-500 hover:border-zinc-300 hover:text-zinc-800'
                  }`}
                >
                  {t.label}
                </button>
              )
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {activeTab === 'analyzer' && (
          <AnalyzerTab
            cmap={cmap}
            taxonId={taxonId}
            taxonProfile={activeTaxon}
            modelReady={Boolean(status?.models?.acoustic_resnet?.ready)}
          />
        )}
        {activeTab === 'dolphin' && <DolphinTab />}
        {activeTab === 'forensics' && (
          <ForensicsTab cmap={cmap} taxonId={taxonId} taxonProfile={activeTaxon} />
        )}
        {activeTab === 'batch' && <BatchTab taxonId={taxonId} taxonProfile={activeTaxon} />}
        {activeTab === 'radar' && <RadarTab taxonId={taxonId} />}
        {activeTab === 'sentinel' && (
          <SentinelTab status={status} onRefreshStatus={refreshStatus} />
        )}
        {activeTab === 'lab' && (
          <LabTab
            taxonId={taxonId}
            status={status}
            onRefreshStatus={() => {
              refreshStatus()
              refreshTaxa()
            }}
          />
        )}
      </main>
    </div>
  )
}
