import React, { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export default function PlotlyChart({ data, layout = {}, config = {}, className = 'w-full h-80' }) {
  const containerRef = useRef(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const baseAxis = {
      gridcolor: '#ecece9',
      zerolinecolor: '#d4d4d8',
      linecolor: '#d4d4d8',
      tickfont: { size: 11, color: '#52525b' },
      titlefont: { size: 11, color: '#52525b' },
    }

    const mergedLayout = {
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#ffffff',
      font: { color: '#18181b', family: 'Inter, system-ui, -apple-system, sans-serif', size: 11 },
      margin: { l: 48, r: 16, t: 32, b: 40 },
      xaxis: { ...baseAxis, ...(layout.xaxis || {}) },
      yaxis: { ...baseAxis, ...(layout.yaxis || {}) },
      ...layout,
      ...(layout.xaxis ? { xaxis: { ...baseAxis, ...layout.xaxis } } : {}),
      ...(layout.yaxis ? { yaxis: { ...baseAxis, ...layout.yaxis } } : {}),
    }

    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
      ...config,
    }

    Plotly.react(el, data, mergedLayout, mergedConfig)

    const onResize = () => Plotly.Plots.resize(el)
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
    }
  }, [data, layout, config])

  return <div ref={containerRef} className={className} />
}
