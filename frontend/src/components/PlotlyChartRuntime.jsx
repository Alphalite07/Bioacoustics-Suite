import React, { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js/lib/core'
import bar from 'plotly.js/lib/bar'
import heatmap from 'plotly.js/lib/heatmap'
import histogram from 'plotly.js/lib/histogram'
import scatter from 'plotly.js/lib/scatter'

Plotly.register([bar, heatmap, histogram, scatter])

export default function PlotlyChartRuntime({
  data,
  layout = {},
  config = {},
  className = 'w-full h-80',
  onSelected = null,
  onClick = null,
  onHover = null,
}) {
  const containerRef = useRef(null)
  const [isDark, setIsDark] = useState(() =>
    typeof document !== 'undefined' && document.documentElement.classList.contains('dark'),
  )

  useEffect(() => {
    if (typeof document === 'undefined') return
    const obs = new MutationObserver(() => {
      setIsDark(document.documentElement.classList.contains('dark'))
    })
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => obs.disconnect()
  }, [])

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const baseAxis = isDark
      ? {
          gridcolor: '#27272a',
          zerolinecolor: '#3f3f46',
          linecolor: '#3f3f46',
          tickfont: { size: 11, color: '#a1a1aa' },
          titlefont: { size: 11, color: '#d4d4d8' },
        }
      : {
          gridcolor: '#ecece9',
          zerolinecolor: '#d4d4d8',
          linecolor: '#d4d4d8',
          tickfont: { size: 11, color: '#52525b' },
          titlefont: { size: 11, color: '#52525b' },
        }

    const mergedLayout = {
      paper_bgcolor: isDark ? '#18181b' : '#ffffff',
      plot_bgcolor: isDark ? '#18181b' : '#ffffff',
      font: {
        color: isDark ? '#f4f4f5' : '#18181b',
        family: 'Inter, system-ui, -apple-system, sans-serif',
        size: 11,
      },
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

    if (typeof el.removeAllListeners === 'function') {
      el.removeAllListeners('plotly_selected')
      el.removeAllListeners('plotly_click')
      el.removeAllListeners('plotly_hover')
    }
    if (onSelected && typeof el.on === 'function') {
      el.on('plotly_selected', onSelected)
    }
    if (onClick && typeof el.on === 'function') {
      el.on('plotly_click', onClick)
    }
    if (onHover && typeof el.on === 'function') {
      el.on('plotly_hover', onHover)
    }

    const onResize = () => Plotly.Plots.resize(el)
    window.addEventListener('resize', onResize)
    return () => {
      window.removeEventListener('resize', onResize)
      if (typeof el.removeAllListeners === 'function') {
        el.removeAllListeners('plotly_selected')
        el.removeAllListeners('plotly_click')
        el.removeAllListeners('plotly_hover')
      }
      Plotly.purge(el)
    }
  }, [data, layout, config, onSelected, onClick, onHover, isDark])

  return <div ref={containerRef} className={className} />
}
