import React, { useMemo } from 'react'
import PlotlyChart from './PlotlyChart'

const PALETTE = [
  '#1d4ed8',
  '#b45309',
  '#6d28d9',
  '#0f766e',
  '#be123c',
  '#0369a1',
  '#4d7c0f',
  '#3f3f46',
]

function colorForLabel(label) {
  let sum = 0
  const s = label.toUpperCase()
  for (let i = 0; i < s.length; i += 1) sum += s.charCodeAt(i)
  return PALETTE[sum % PALETTE.length]
}

export default function Galaxy3D({ pca }) {
  const traces = useMemo(() => {
    if (!pca?.points?.length) return []
    const grouped = {}
    for (const pt of pca.points) {
      const key = pt.is_target ? '__TARGET__' : pt.label
      if (!grouped[key]) grouped[key] = []
      grouped[key].push(pt)
    }

    return Object.entries(grouped).map(([key, pts]) => {
      const isTarget = key === '__TARGET__'
      return {
        type: 'scatter3d',
        mode: 'markers',
        name: isTarget ? pts[0].label : key,
        x: pts.map((p) => p.x),
        y: pts.map((p) => p.y),
        z: pts.map((p) => p.z),
        text: pts.map((p) => `${p.name} (${p.label})`),
        hovertemplate: '%{text}<br>PC1: %{x:.2f}<br>PC2: %{y:.2f}<br>PC3: %{z:.2f}<extra></extra>',
        marker: {
          size: isTarget ? 8 : 4,
          symbol: isTarget ? 'diamond' : 'circle',
          color: isTarget ? '#dc2626' : colorForLabel(key),
          line: { width: isTarget ? 1.5 : 0.5, color: '#ffffff' },
          opacity: isTarget ? 1 : 0.85,
        },
      }
    })
  }, [pca])

  if (!pca || pca.message) {
    return (
      <div className="panel p-4 text-xs text-zinc-600">
        {pca?.message || 'Not enough vectors to compute 3D PCA projection.'}
      </div>
    )
  }

  const ev = pca.explained_variance || []
  return (
    <div className="panel p-4">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2 border-b border-zinc-100 pb-2.5">
        <span className="text-xs font-semibold text-zinc-900">PCA Embedding Space (512-D → 3-D)</span>
        {ev.length === 3 && (
          <span className="font-mono text-[11px] tabular-nums text-zinc-500">
            Variance: {ev[0]}% / {ev[1]}% / {ev[2]}%
          </span>
        )}
      </div>
      <PlotlyChart
        className="h-88 w-full"
        data={traces}
        layout={{
          margin: { l: 0, r: 0, t: 8, b: 0 },
          legend: { orientation: 'h', y: 1.03, font: { size: 11 } },
          scene: {
            bgcolor: '#fafafa',
            xaxis: { title: 'PC1', gridcolor: '#e4e4e7', zerolinecolor: '#d4d4d8', backgroundcolor: '#fafafa' },
            yaxis: { title: 'PC2', gridcolor: '#e4e4e7', zerolinecolor: '#d4d4d8', backgroundcolor: '#fafafa' },
            zaxis: { title: 'PC3', gridcolor: '#e4e4e7', zerolinecolor: '#d4d4d8', backgroundcolor: '#fafafa' },
          },
        }}
      />
    </div>
  )
}
