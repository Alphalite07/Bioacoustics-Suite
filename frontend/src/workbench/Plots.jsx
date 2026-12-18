import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  colormapLut,
  computeSpectrogram,
  renderSpectrogramImage,
  spectrumAt,
  waveformPeaks,
} from './dsp'

const MARGIN = { left: 54, right: 14, top: 10, bottom: 22 }
const FONT = '10px ui-monospace, SFMono-Regular, Menlo, monospace'
const SMALL = '9px ui-monospace, SFMono-Regular, Menlo, monospace'

const LIGHT = {
  bg: '#ffffff',
  plot: '#fbfbfa',
  ink: '#18181b',
  muted: '#71717a',
  axis: '#a1a1aa',
  grid: '#e4e4e7',
  accent: '#0f766e',
  selection: '#b91c1c',
}
const DARK = {
  bg: '#111114',
  plot: '#08080a',
  ink: '#e4e4e7',
  muted: '#a1a1aa',
  axis: '#52525b',
  grid: '#27272a',
  accent: '#2dd4bf',
  selection: '#f87171',
}

export function paletteFor(theme) {
  return theme === 'light' ? LIGHT : DARK
}

function useElementSize(ref) {
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    if (!ref.current) return undefined
    const observer = new ResizeObserver((entries) => {
      const entry = entries[0]
      if (!entry) return
      setSize({ width: entry.contentRect.width, height: entry.contentRect.height })
    })
    observer.observe(ref.current)
    setSize({ width: ref.current.clientWidth, height: ref.current.clientHeight })
    return () => observer.disconnect()
  }, [ref])
  return size
}

function useCanvas(draw, deps) {
  const ref = useRef(null)
  const size = useElementSize(ref)
  useEffect(() => {
    const canvas = ref.current
    if (!canvas || size.width < 8 || size.height < 8) return
    const dpr = Math.min(2, window.devicePixelRatio || 1)
    canvas.width = Math.round(size.width * dpr)
    canvas.height = Math.round(size.height * dpr)
    const context = canvas.getContext('2d')
    context.setTransform(dpr, 0, 0, dpr, 0, 0)
    context.imageSmoothingEnabled = false
    draw(context, size.width, size.height)
  }, [size.width, size.height, draw, ...deps])
  return ref
}

function niceTicks(min, max, count) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return []
  const span = max - min
  const rough = span / Math.max(1, count)
  const power = 10 ** Math.floor(Math.log10(rough))
  const steps = [1, 2, 2.5, 5, 10]
  let step = power
  for (const candidate of steps) {
    if (candidate * power >= rough) {
      step = candidate * power
      break
    }
  }
  const ticks = []
  for (let value = Math.ceil(min / step) * step; value <= max + step * 1e-9; value += step) {
    ticks.push(value)
  }
  return ticks
}

function drawAxes(context, options) {
  const {
    width, height, pal, xMin, xMax, yMin, yMax, xLabel, yLabel,
    xFormatter, yFormatter, xTicks = 6, yTicks = 5, grid = true,
  } = options
  const left = MARGIN.left
  const right = width - MARGIN.right
  const top = MARGIN.top
  const bottom = height - MARGIN.bottom
  context.strokeStyle = pal.axis
  context.lineWidth = 1
  context.strokeRect(left + 0.5, top + 0.5, right - left, bottom - top)
  context.font = SMALL
  context.fillStyle = pal.muted
  context.textAlign = 'center'
  context.textBaseline = 'top'
  for (const value of niceTicks(xMin, xMax, xTicks)) {
    const x = left + ((value - xMin) / (xMax - xMin)) * (right - left)
    if (grid) {
      context.strokeStyle = pal.grid
      context.beginPath()
      context.moveTo(Math.round(x) + 0.5, top)
      context.lineTo(Math.round(x) + 0.5, bottom)
      context.stroke()
    }
    context.fillStyle = pal.muted
    context.fillText(xFormatter(value), x, bottom + 3)
  }
  context.textAlign = 'right'
  context.textBaseline = 'middle'
  for (const value of niceTicks(yMin, yMax, yTicks)) {
    const y = bottom - ((value - yMin) / (yMax - yMin)) * (bottom - top)
    if (grid) {
      context.strokeStyle = pal.grid
      context.beginPath()
      context.moveTo(left, Math.round(y) + 0.5)
      context.lineTo(right, Math.round(y) + 0.5)
      context.stroke()
    }
    context.fillStyle = pal.muted
    context.fillText(yFormatter(value), left - 4, y)
  }
  context.fillStyle = pal.muted
  context.font = SMALL
  context.textAlign = 'center'
  context.textBaseline = 'alphabetic'
  context.fillText(xLabel, (left + right) / 2, height - 2)
  if (yLabel) {
    context.save()
    context.translate(10, (top + bottom) / 2)
    context.rotate(-Math.PI / 2)
    context.textAlign = 'center'
    context.fillText(yLabel, 0, 0)
    context.restore()
  }
}

function plotRect(width, height) {
  return {
    left: MARGIN.left,
    right: width - MARGIN.right,
    top: MARGIN.top,
    bottom: height - MARGIN.bottom,
  }
}

export function WaveformPlot({
  samples, sampleRate, view, palette, playhead, height = 96, canvasRef,
  onSeek, channelLabel = 'CH 1', gain = 1, title,
}) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    const mid = (top + bottom) / 2
    const half = (bottom - top) / 2
    const start = view.startSec
    const duration = Math.max(0.001, view.durationSec)
    const { mins, maxs, columns } = waveformPeaks(samples, sampleRate, start, duration, right - left)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    context.strokeStyle = pal.accent
    context.beginPath()
    for (let x = 0; x < columns; x += 1) {
      const xPos = left + x + 0.5
      const yTop = mid - Math.max(-1, Math.min(1, maxs[x] * gain)) * half
      const yBottom = mid - Math.max(-1, Math.min(1, mins[x] * gain)) * half
      context.moveTo(xPos, yTop)
      context.lineTo(xPos, Math.max(yBottom, yTop + 0.6))
    }
    context.stroke()
    context.strokeStyle = pal.grid
    context.beginPath()
    context.moveTo(left, mid + 0.5)
    context.lineTo(right, mid + 0.5)
    context.stroke()
    if (playhead != null && playhead >= start && playhead <= start + duration) {
      const x = left + ((playhead - start) / duration) * (right - left)
      context.strokeStyle = '#dc2626'
      context.beginPath()
      context.moveTo(x + 0.5, top)
      context.lineTo(x + 0.5, bottom)
      context.stroke()
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: start, xMax: start + duration, yMin: -1, yMax: 1,
      xLabel: 'Time (s)', yLabel: `Amplitude · ${channelLabel}`,
      xFormatter: (value) => value.toFixed(2),
      yFormatter: (value) => value.toFixed(2),
      xTicks: 6, yTicks: 2,
    })
    if (title) {
      context.font = SMALL
      context.fillStyle = pal.muted
      context.textAlign = 'left'
      context.textBaseline = 'top'
      context.fillText(title, left + 4, top + 3)
    }
  }, [samples, sampleRate, view, palette, playhead, gain, channelLabel, title])

  const ref = useCanvas(draw, [samples, sampleRate, view, palette, playhead, gain])
  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])

  const seek = (event) => {
    if (!onSeek) return
    const rect = event.currentTarget.getBoundingClientRect()
    const { left, right } = plotRect(rect.width, rect.height)
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / Math.max(1, right - left)))
    onSeek(view.startSec + ratio * view.durationSec)
  }

  const fill = height === 'fill'
  return (
    <canvas
      ref={merged}
      role="img"
      aria-label="Synchronized audio waveform display"
      className={`wk-canvas ${fill ? 'is-fill' : ''}`}
      style={fill ? { width: '100%' } : { height, width: '100%' }}
      onClick={seek}
    />
  )
}

export function SpectrogramPlot({
  tile, view, palette, cmap, brightness, contrast, floorDb, ceilingDb,
  selections = [], hover = null, playhead, height = 260, canvasRef,
  showSelections = true, aiDetections = [], contours = [], clickEvents = [],
  pitchTrack = null, onHover, onSelect, onUpdateSelection, onZoom, tool = 'select',
  oversample = 1.6,
}) {
  const [drag, setDrag] = useState(null)
  const render = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    if (!tile) {
      context.fillStyle = pal.muted
      context.font = FONT
      context.textAlign = 'center'
      context.fillText('Load audio to render the spectrogram', (left + right) / 2, (top + bottom) / 2)
      drawAxes(context, {
        width, height: heightPx, pal,
        xMin: view.startSec, xMax: view.startSec + view.durationSec,
        yMin: view.lowFreq, yMax: view.highFreq,
        xLabel: 'Time (s)', yLabel: 'Frequency (kHz)',
        xFormatter: (value) => value.toFixed(2),
        yFormatter: (value) => (value / 1000).toFixed(1),
        xTicks: 6, yTicks: 5,
      })
      return
    }
    const image = renderSpectrogramImage(tile, document.createElement('canvas'), {
      cmap, brightness, contrast, floorDb, ceilingDb,
    })
    const scratch = document.createElement('canvas')
    scratch.width = tile.columns
    scratch.height = tile.bins
    scratch.getContext('2d').putImageData(image, 0, 0)
    context.imageSmoothingEnabled = true
    context.imageSmoothingQuality = 'high'
    const tileFmax = Math.max(1e-9, tile.fmax || view.highFreq)
    const lowFrac = Math.max(0, Math.min(1, view.lowFreq / tileFmax))
    const highFrac = Math.max(lowFrac, Math.min(1, view.highFreq / tileFmax))
    const sy = (1 - highFrac) * tile.bins
    const sh = Math.max(1, (highFrac - lowFrac) * tile.bins)
    context.drawImage(scratch, 0, sy, tile.columns, sh, left, top, right - left, bottom - top)
    context.imageSmoothingEnabled = false

    const xOf = (timeSec) => left + ((timeSec - view.startSec) / Math.max(1e-9, view.durationSec)) * (right - left)
    const yOf = (hz) => bottom - ((hz - view.lowFreq) / Math.max(1e-9, view.highFreq - view.lowFreq)) * (bottom - top)

    if (contours.length) {
      context.strokeStyle = '#22d3ee'
      context.lineWidth = 1.25
      for (const contour of contours) {
        context.beginPath()
        contour.forEach((point, index) => {
          const x = xOf(point.t)
          const y = yOf(point.f)
          if (index === 0) context.moveTo(x, y)
          else context.lineTo(x, y)
        })
        context.stroke()
      }
    }

    if (aiDetections.length) {
      context.strokeStyle = '#a855f7'
      context.setLineDash([4, 3])
      context.lineWidth = 1.25
      for (const detection of aiDetections) {
        const x1 = xOf(detection.startSec ?? detection.begin_time_s)
        const x2 = xOf(detection.endSec ?? detection.end_time_s)
        const y1 = yOf(detection.lowFreqHz ?? detection.low_freq_hz)
        const y2 = yOf(detection.highFreqHz ?? detection.high_freq_hz)
        context.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1))
      }
      context.setLineDash([])
    }

    if (clickEvents.length) {
      // Ticks along the top edge keep dense click trains readable.
      context.strokeStyle = '#f59e0b'
      context.lineWidth = 1
      context.beginPath()
      for (const click of clickEvents) {
        if (click.timeSec < view.startSec || click.timeSec > view.startSec + view.durationSec) continue
        const x = xOf(click.timeSec)
        context.moveTo(x + 0.5, top)
        context.lineTo(x + 0.5, top + 8)
      }
      context.stroke()
    }

    if (pitchTrack?.length) {
      context.strokeStyle = '#f97316'
      context.lineWidth = 1.5
      context.beginPath()
      pitchTrack.forEach((point, index) => {
        const x = xOf(point.timeSec)
        const y = yOf(point.f0)
        if (index === 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      })
      context.stroke()
    }

    if (showSelections && selections.length) {
      selections.forEach((selection, index) => {
        const x1 = xOf(selection.beginTime)
        const x2 = xOf(selection.endTime)
        const y1 = yOf(selection.lowFreq)
        const y2 = yOf(selection.highFreq)
        context.strokeStyle = selection.status === 'accepted' ? '#16a34a'
          : selection.status === 'rejected' ? '#9ca3af' : pal.selection
        context.lineWidth = 1.5
        const rx = Math.min(x1, x2)
        const ry = Math.min(y1, y2)
        const rw = Math.abs(x2 - x1)
        const rh = Math.abs(y1 - y2)
        context.strokeRect(rx, ry, rw, rh)
        context.fillStyle = selection.status === 'accepted' ? '#16a34a'
          : selection.status === 'rejected' ? '#9ca3af' : pal.selection
        context.font = SMALL
        context.textAlign = 'left'
        context.textBaseline = 'bottom'
        context.fillText(`#${index + 1}`, rx + 2, ry - 2)
      })
    }

    if (drag) {
      const x1 = xOf(Math.min(drag.beginTime, drag.endTime))
      const x2 = xOf(Math.max(drag.beginTime, drag.endTime))
      const y1 = yOf(Math.min(drag.lowFreq, drag.highFreq))
      const y2 = yOf(Math.max(drag.lowFreq, drag.highFreq))
      context.strokeStyle = pal.accent
      context.setLineDash([5, 4])
      context.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y1 - y2))
      context.setLineDash([])
    }

    if (hover) {
      const x = xOf(hover.timeSec)
      const y = yOf(hover.freqHz)
      context.strokeStyle = pal.accent
      context.setLineDash([2, 4])
      context.lineWidth = 1
      context.beginPath()
      context.moveTo(x + 0.5, top)
      context.lineTo(x + 0.5, bottom)
      context.moveTo(left, y + 0.5)
      context.lineTo(right, y + 0.5)
      context.stroke()
      context.setLineDash([])
    }

    if (playhead != null && playhead >= view.startSec && playhead <= view.startSec + view.durationSec) {
      const x = xOf(playhead)
      context.strokeStyle = '#ef4444'
      context.lineWidth = 1.25
      context.beginPath()
      context.moveTo(x + 0.5, top)
      context.lineTo(x + 0.5, bottom)
      context.stroke()
    }

    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: view.startSec, xMax: view.startSec + view.durationSec,
      yMin: view.lowFreq, yMax: view.highFreq,
      xLabel: 'Time (s)', yLabel: 'Frequency (kHz)',
      xFormatter: (value) => value.toFixed(2),
      yFormatter: (value) => (value / 1000).toFixed(1),
      xTicks: 6, yTicks: 5,
    })

    // dB colourbar inside the top-right corner keeps figures self-contained.
    const barWidth = 10
    const barHeight = Math.min(90, bottom - top - 20)
    const barX = right - barWidth - 8
    const barY = top + 8
    const lut = colormapLut(cmap)
    for (let i = 0; i < barHeight; i += 1) {
      const index = Math.round((1 - i / barHeight) * 255)
      context.fillStyle = `rgb(${lut[index * 3]},${lut[index * 3 + 1]},${lut[index * 3 + 2]})`
      context.fillRect(barX, barY + i, barWidth, 1)
    }
    context.strokeStyle = pal.axis
    context.strokeRect(barX + 0.5, barY + 0.5, barWidth, barHeight)
    context.font = SMALL
    const topLabel = `${ceilingDb.toFixed(0)} dB`
    const botLabel = `${floorDb.toFixed(0)} dB`
    const labelW = Math.max(context.measureText(topLabel).width, context.measureText(botLabel).width) + 8
    context.fillStyle = pal.bg
    context.globalAlpha = 0.88
    context.fillRect(barX - labelW - 3, barY - 1, labelW, 13)
    context.fillRect(barX - labelW - 3, barY + barHeight - 12, labelW, 13)
    context.globalAlpha = 1
    context.fillStyle = pal.ink
    context.textAlign = 'right'
    context.textBaseline = 'top'
    context.fillText(topLabel, barX - 6, barY + 1)
    context.textBaseline = 'bottom'
    context.fillText(botLabel, barX - 6, barY + barHeight)
    context.textAlign = 'left'
    context.textBaseline = 'top'
    context.fillStyle = pal.muted
    context.fillText('dB', barX, barY + barHeight + 4)
  }, [tile, view, palette, cmap, brightness, contrast, floorDb, ceilingDb, selections, hover,
    playhead, drag, showSelections, aiDetections, contours, clickEvents, pitchTrack])

  const ref = useCanvas(render, [tile, view, palette, cmap, brightness, contrast, selections,
    hover, playhead, drag, aiDetections, contours, clickEvents, pitchTrack])

  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])

  const pointFor = (event) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const { left, right, top, bottom } = plotRect(rect.width, rect.height)
    const xRatio = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / Math.max(1, right - left)))
    const yRatio = Math.max(0, Math.min(1, (event.clientY - rect.top - top) / Math.max(1, bottom - top)))
    return {
      timeSec: view.startSec + xRatio * view.durationSec,
      freqHz: view.highFreq - yRatio * (view.highFreq - view.lowFreq),
      xRatio,
      yRatio,
    }
  }

  const dbAt = (point) => {
    if (!tile) return null
    const column = Math.max(0, Math.min(tile.columns - 1, Math.round(point.xRatio * (tile.columns - 1))))
    const bin = Math.max(0, Math.min(tile.bins - 1, Math.round((point.freqHz / tile.fmax) * (tile.bins - 1))))
    return tile.db[column * tile.bins + bin]
  }

  const hitSelection = (point) => {
    for (let index = selections.length - 1; index >= 0; index -= 1) {
      const selection = selections[index]
      const insideTime = point.timeSec >= selection.beginTime && point.timeSec <= selection.endTime
      const insideFreq = point.freqHz >= selection.lowFreq && point.freqHz <= selection.highFreq
      if (insideTime && insideFreq) return index
    }
    return -1
  }

  const fill = height === 'fill'
  return (
    <canvas
      ref={merged}
      role="img"
      aria-label="Interactive time-frequency spectrogram"
      className={`wk-canvas ${fill ? 'is-fill' : ''}`}
      style={{ ...(fill ? { width: '100%' } : { height }), cursor: tool === 'select' ? 'crosshair' : 'default' }}
      onMouseMove={(event) => {
        const point = pointFor(event)
        onHover?.({ ...point, db: dbAt(point) })
        if (drag) {
          setDrag({ ...drag, endTime: point.timeSec, highFreq: point.freqHz, lowFreq: drag.lowFreq })
        }
      }}
      onMouseLeave={() => {
        onHover?.(null)
        if (drag && (drag.endTime - drag.beginTime) * sampleRateSafe(tile) > 0) { /* noop */ }
        setDrag(null)
      }}
      onMouseDown={(event) => {
        const point = pointFor(event)
        const hit = hitSelection(point)
        if (tool === 'select' && hit >= 0) {
          const selection = selections[hit]
          onUpdateSelection?.(hit, {
            ...selection,
            beginTime: selection.beginTime,
            endTime: selection.endTime,
            lowFreq: selection.lowFreq,
            highFreq: selection.highFreq,
          }, 'focus')
          return
        }
        if (tool !== 'select') return
        setDrag({ beginTime: point.timeSec, endTime: point.timeSec, lowFreq: point.freqHz, highFreq: point.freqHz })
      }}
      onMouseUp={() => {
        if (!drag) return
        const begin = Math.min(drag.beginTime, drag.endTime)
        const end = Math.max(drag.beginTime, drag.endTime)
        const low = Math.min(drag.lowFreq, drag.highFreq)
        const high = Math.max(drag.lowFreq, drag.highFreq)
        setDrag(null)
        if ((end - begin) * 1000 < 4 || high - low < 1) return
        onSelect?.({ beginTime: begin, endTime: end, lowFreq: low, highFreq: high })
      }}
      onWheel={(event) => {
        event.preventDefault()
        const point = pointFor(event)
        const factor = event.deltaY > 0 ? 1.25 : 0.8
        const zoomFreq = event.shiftKey
        onZoom?.({ factor, anchorTime: point.timeSec, anchorFreq: point.freqHz, zoomFreq })
      }}
    />
  )
}

function sampleRateSafe(tile) {
  return tile ? 1 : 0
}

export function SpectrumPlot({
  samples, sampleRate, cursor, view, palette, height = 150, floorDb, ceilingDb,
  fftSize = 4096, windowName = 'hann', canvasRef, band = null,
}) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    const spectrum = samples ? spectrumAt(samples, sampleRate, cursor?.timeSec ?? view.startSec, {
      fftSize, windowName, maxFreq: view.highFreq,
    }) : null
    if (spectrum) {
      context.strokeStyle = pal.accent
      context.lineWidth = 1
      context.beginPath()
      spectrum.freqs.forEach((freq, index) => {
        if (freq > view.highFreq) return
        const x = left + (freq / view.highFreq) * (right - left)
        const clamped = Math.max(floorDb, Math.min(ceilingDb, spectrum.power[index]))
        const y = bottom - ((clamped - floorDb) / Math.max(1e-9, ceilingDb - floorDb)) * (bottom - top)
        if (index === 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      })
      context.stroke()
    }
    if (band) {
      const x1 = left + (band.low / view.highFreq) * (right - left)
      const x2 = left + (band.high / view.highFreq) * (right - left)
      context.fillStyle = 'rgba(20,184,166,0.14)'
      context.fillRect(x1, top, x2 - x1, bottom - top)
    }
    if (cursor?.freqHz != null) {
      const x = left + (cursor.freqHz / view.highFreq) * (right - left)
      context.strokeStyle = pal.accent
      context.setLineDash([2, 3])
      context.beginPath()
      context.moveTo(x + 0.5, top)
      context.lineTo(x + 0.5, bottom)
      context.stroke()
      context.setLineDash([])
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: 0, xMax: view.highFreq, yMin: floorDb, yMax: ceilingDb,
      xLabel: 'Frequency (kHz)', yLabel: 'Power (dB)',
      xFormatter: (value) => (value / 1000).toFixed(0),
      yFormatter: (value) => value.toFixed(0),
      xTicks: 5, yTicks: 4,
    })
    context.font = SMALL
    context.fillStyle = pal.muted
    context.textAlign = 'left'
    context.textBaseline = 'top'
    context.fillText(`Spectrum slice · t=${(cursor?.timeSec ?? 0).toFixed(3)} s`, left + 4, top + 3)
  }, [samples, sampleRate, cursor, view, palette, floorDb, ceilingDb, fftSize, windowName, band])

  const ref = useCanvas(draw, [samples, sampleRate, cursor, view, palette, floorDb, ceilingDb, band])
  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])
  return <canvas ref={merged} role="img" aria-label="Power spectrum slice" className="wk-canvas" style={{ height, width: '100%' }} />
}

export function LtsaPlot({
  ltsa, palette, viewport, onPick, onViewportChange, height = 220, canvasRef,
  cmap = 'jet', brightness = 0, contrast = 1,
}) {
  const [drag, setDrag] = useState(null)
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    if (!ltsa) {
      context.fillStyle = pal.muted
      context.font = FONT
      context.textAlign = 'center'
      context.fillText('Build or open a deployment LTSA', (left + right) / 2, (top + bottom) / 2)
      return
    }
    const tile = {
      db: ltsa.db,
      columns: ltsa.columns,
      bins: ltsa.bins,
      fmax: ltsa.freqs[ltsa.bins - 1] || ltsa.fmax || 96000,
    }
    // Percentile stretch keeps faint deployment detail visible.
    const sample = []
    for (let i = 0; i < ltsa.db.length; i += Math.max(1, Math.floor(ltsa.db.length / 4000))) {
      sample.push(ltsa.db[i])
    }
    sample.sort((a, b) => a - b)
    const floorDb = sample[Math.floor(sample.length * 0.04)] ?? (ltsa.minDb ?? -120)
    const ceilingDb = sample[Math.floor(sample.length * 0.985)] ?? (ltsa.maxDb ?? -20)
    const image = renderSpectrogramImage(tile, document.createElement('canvas'), {
      cmap, brightness, contrast,
      floorDb,
      ceilingDb: Math.max(floorDb + 6, ceilingDb),
    })
    const scratch = document.createElement('canvas')
    scratch.width = tile.columns
    scratch.height = tile.bins
    scratch.getContext('2d').putImageData(image, 0, 0)
    context.imageSmoothingEnabled = true
    context.drawImage(scratch, left, top, right - left, bottom - top)
    context.imageSmoothingEnabled = false
    const total = ltsa.times[ltsa.columns - 1] || ltsa.totalDurationSec || 1
    const xOf = (timeSec) => left + (timeSec / Math.max(1e-9, total)) * (right - left)
    const yOf = (hz) => bottom - (hz / Math.max(1e-9, tile.fmax)) * (bottom - top)
    const box = drag || viewport
    if (box) {
      const x1 = xOf(box.startSec)
      const x2 = xOf(box.startSec + box.durationSec)
      context.strokeStyle = '#f8fafc'
      context.lineWidth = 1.5
      context.strokeRect(x1, top, x2 - x1, bottom - top)
      context.strokeStyle = pal.accent
      context.lineWidth = 1
      context.strokeRect(x1 - 1, top - 1, x2 - x1 + 2, bottom - top + 2)
      context.fillStyle = 'rgba(248,250,252,0.06)'
      context.fillRect(x1, top, x2 - x1, bottom - top)
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: 0, xMax: total, yMin: 0, yMax: tile.fmax,
      xLabel: 'Deployment time (s)', yLabel: 'Frequency (kHz)',
      xFormatter: (value) => value.toFixed(0),
      yFormatter: (value) => (value / 1000).toFixed(0),
      xTicks: 8, yTicks: 4,
    })
    const hudText = `LTSA · tave=${ltsa.taveSec}s · dfreq=${ltsa.dfreqHz}Hz`
    context.font = SMALL
    const hudW = context.measureText(hudText).width + 10
    context.fillStyle = 'rgba(15, 23, 42, 0.78)'
    context.fillRect(left + 4, top + 4, hudW, 15)
    context.fillStyle = '#f8fafc'
    context.textAlign = 'left'
    context.textBaseline = 'top'
    context.fillText(hudText, left + 9, top + 6)
  }, [ltsa, palette, viewport, drag, cmap, brightness, contrast])
  const ref = useCanvas(draw, [ltsa, palette, viewport, drag, cmap, brightness, contrast])
  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])
  const pointFor = (event) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const { left, right, top, bottom } = plotRect(rect.width, rect.height)
    const total = ltsa ? ltsa.times[ltsa.columns - 1] || 1 : 1
    const xRatio = Math.max(0, Math.min(1, (event.clientX - rect.left - left) / Math.max(1, right - left)))
    const yRatio = Math.max(0, Math.min(1, (event.clientY - rect.top - top) / Math.max(1, bottom - top)))
    return {
      timeSec: xRatio * total,
      freqHz: (1 - yRatio) * (ltsa ? ltsa.freqs[ltsa.bins - 1] : 0),
    }
  }
  return (
    <canvas
      ref={merged}
      role="img"
      aria-label="Long-Term Spectral Average timeline"
      className="wk-canvas"
      style={{ height, width: '100%', cursor: 'crosshair' }}
      onMouseDown={(event) => {
        const point = pointFor(event)
        if (event.shiftKey) {
          setDrag({ anchorSec: point.timeSec, startSec: point.timeSec, durationSec: 0 })
        } else {
          onPick?.(point.timeSec)
        }
      }}
      onMouseMove={(event) => {
        if (!drag) return
        const point = pointFor(event)
        const anchor = drag.anchorSec ?? drag.startSec
        const startSec = Math.min(anchor, point.timeSec)
        setDrag({ anchorSec: anchor, startSec, durationSec: Math.abs(point.timeSec - anchor) })
      }}
      onMouseUp={() => {
        if (drag && drag.durationSec > 0.05) onViewportChange?.(drag)
        setDrag(null)
      }}
    />
  )
}

const BAND_COLORS = {
  Delphinid: '#22d3ee',
  'NBHF Porpoise': '#f472b6',
  'Sperm Whale': '#a78bfa',
  Buzz: '#f59e0b',
  Unclassified: '#94a3b8',
}

export function BTDisplay({
  clicks, palette, durationSec, bearingMode = 'tdoa', height = 240, canvasRef,
  selectedClick, onSelectClick, playhead,
}) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    for (const click of clicks) {
      const x = left + (click.timeSec / Math.max(1e-9, durationSec)) * (right - left)
      const value = bearingMode === 'tdoa'
        ? Math.max(-90, Math.min(90, click.bearingDeg ?? 0))
        : Math.min(1, click.amplitude * 4)
      const y = bearingMode === 'tdoa'
        ? bottom - ((value + 90) / 180) * (bottom - top)
        : bottom - value * (bottom - top)
      if (x < left || x > right) continue
      context.fillStyle = BAND_COLORS[click.band] || BAND_COLORS.Unclassified
      context.beginPath()
      if (click.buzz) {
        context.rect(x - 1.5, y - 1.5, 3, 3)
      } else {
        context.arc(x, y, click.band === 'NBHF Porpoise' ? 2.4 : 2, 0, Math.PI * 2)
      }
      context.fill()
    }
    if (selectedClick) {
      const x = left + (selectedClick.timeSec / Math.max(1e-9, durationSec)) * (right - left)
      const value = bearingMode === 'tdoa'
        ? Math.max(-90, Math.min(90, selectedClick.bearingDeg ?? 0))
        : Math.min(1, selectedClick.amplitude * 4)
      const y = bearingMode === 'tdoa'
        ? bottom - ((value + 90) / 180) * (bottom - top)
        : bottom - value * (bottom - top)
      context.strokeStyle = '#f8fafc'
      context.lineWidth = 1.5
      context.beginPath()
      context.arc(x, y, 6, 0, Math.PI * 2)
      context.stroke()
    }
    if (playhead != null) {
      const x = left + (playhead / Math.max(1e-9, durationSec)) * (right - left)
      context.strokeStyle = '#ef4444'
      context.beginPath()
      context.moveTo(x + 0.5, top)
      context.lineTo(x + 0.5, bottom)
      context.stroke()
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: 0, xMax: durationSec,
      yMin: bearingMode === 'tdoa' ? -90 : 0, yMax: bearingMode === 'tdoa' ? 90 : 1,
      xLabel: 'Time (s)', yLabel: bearingMode === 'tdoa' ? 'Bearing (deg)' : 'Norm. amplitude',
      xFormatter: (value) => value.toFixed(1),
      yFormatter: (value) => (bearingMode === 'tdoa' ? value.toFixed(0) : value.toFixed(2)),
      xTicks: 6, yTicks: 4,
    })
    context.font = SMALL
    context.textBaseline = 'top'
    context.textAlign = 'left'
    const entries = Object.entries(BAND_COLORS)
    if (right - left > 520) {
      let legendX = left + 6
      entries.forEach(([band, color]) => {
        context.fillStyle = color
        context.fillRect(legendX, bottom + 4, 6, 6)
        context.fillStyle = pal.muted
        context.fillText(band, legendX + 8, bottom + 3)
        legendX += context.measureText(band).width + 22
      })
    } else {
      entries.forEach(([band, color], index) => {
        const x = left + 8 + (index % 2) * ((right - left) / 2 - 10)
        const y = top + 8 + Math.floor(index / 2) * 12
        context.fillStyle = pal.plot
        context.globalAlpha = 0.82
        context.fillRect(x - 2, y - 1, 118, 11)
        context.globalAlpha = 1
        context.fillStyle = color
        context.fillRect(x, y + 1, 6, 6)
        context.fillStyle = pal.muted
        context.fillText(band, x + 8, y)
      })
    }
  }, [clicks, palette, durationSec, bearingMode, selectedClick, playhead])
  const ref = useCanvas(draw, [clicks, palette, durationSec, bearingMode, selectedClick, playhead])
  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])
  return (
    <canvas
      ref={merged}
      role="img"
      aria-label="PAMGuard Bearing-Time display"
      className="wk-canvas"
      style={{ height, width: '100%', cursor: 'crosshair' }}
      onClick={(event) => {
        if (!onSelectClick || !clicks.length) return
        const rect = event.currentTarget.getBoundingClientRect()
        const { left, right, top, bottom } = plotRect(rect.width, rect.height)
        const timeSec = ((event.clientX - rect.left - left) / Math.max(1, right - left)) * durationSec
        const bearing = 90 - ((event.clientY - rect.top - top) / Math.max(1, bottom - top)) * 180
        let best = null
        let bestScore = Infinity
        for (const click of clicks) {
          const value = bearingMode === 'tdoa'
            ? Math.max(-90, Math.min(90, click.bearingDeg ?? 0))
            : Math.min(1, click.amplitude * 4) * 180 - 90
          const score = Math.abs(click.timeSec - timeSec) * 20 + Math.abs(value - bearing)
          if (score < bestScore) {
            bestScore = score
            best = click
          }
        }
        if (best) onSelectClick(best)
      }}
    />
  )
}

export function IciHistogram({ clicks, palette, height = 120 }) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    const intervals = clicks.map((click) => click.iciMs).filter((value) => value != null && value <= 60)
    const maxIci = 60
    const bins = 30
    const counts = new Array(bins).fill(0)
    intervals.forEach((value) => {
      const index = Math.min(bins - 1, Math.floor((value / maxIci) * bins))
      counts[index] += 1
    })
    const peak = Math.max(1, ...counts)
    counts.forEach((count, index) => {
      const x1 = left + (index / bins) * (right - left)
      const x2 = left + ((index + 0.9) / bins) * (right - left)
      const y = bottom - (count / peak) * (bottom - top)
      const midpoint = (index + 0.5) * (maxIci / bins)
      context.fillStyle = midpoint <= 12 ? '#f59e0b' : pal.accent
      context.fillRect(x1, y, Math.max(1, x2 - x1), bottom - y)
    })
    const cutX = left + (12 / maxIci) * (right - left)
    context.strokeStyle = '#f59e0b'
    context.setLineDash([3, 3])
    context.beginPath()
    context.moveTo(cutX + 0.5, top)
    context.lineTo(cutX + 0.5, bottom)
    context.stroke()
    context.setLineDash([])
    context.fillStyle = '#f59e0b'
    context.font = SMALL
    context.textAlign = 'left'
    context.textBaseline = 'top'
    context.fillText('buzz ≤ 12 ms', cutX + 3, top + 2)
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: 0, xMax: maxIci, yMin: 0, yMax: peak,
      xLabel: 'ICI (ms)', yLabel: 'Count',
      xFormatter: (value) => value.toFixed(0),
      yFormatter: (value) => value.toFixed(0),
      xTicks: 6, yTicks: 3,
    })
  }, [clicks, palette])
  const ref = useCanvas(draw, [clicks, palette])
  return <canvas ref={ref} className="wk-canvas" style={{ height, width: '100%' }} />
}

export function ClickWaveform({ samples, sampleRate, click, palette, height = 90 }) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    if (click) {
      // The Python backend returns the pulse snippet; no browser DSP.
      let waveform = click.waveform || []
      if (waveform.length < 4) {
        const halfWindow = 0.002
        const start = Math.max(0, Math.floor((click.timeSec - halfWindow) * sampleRate))
        const count = Math.floor(halfWindow * 2 * sampleRate)
        waveform = Array.from(samples.slice(start, start + count))
      }
      const peak = Math.max(1e-9, ...waveform.map((value) => Math.abs(value)))
      const mid = (top + bottom) / 2
      const half = (bottom - top) / 2
      context.strokeStyle = '#f59e0b'
      context.beginPath()
      waveform.forEach((value, i) => {
        const x = left + (i / Math.max(1, waveform.length - 1)) * (right - left)
        const y = mid - Math.max(-1, Math.min(1, (value / peak) * 0.95)) * half
        if (i === 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      })
      context.stroke()
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: -2, xMax: 2, yMin: -1, yMax: 1,
      xLabel: 'Time (ms)', yLabel: 'Click',
      xFormatter: (value) => value.toFixed(1),
      yFormatter: (value) => value.toFixed(1),
      xTicks: 4, yTicks: 2,
    })
  }, [click, samples, sampleRate, palette])
  const ref = useCanvas(draw, [click, samples, sampleRate, palette])
  return <canvas ref={ref} className="wk-canvas" style={{ height, width: '100%' }} />
}

export function ClickSpectrum({ click, palette, height = 120, sampleRate }) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    const { left, right, top, bottom } = plotRect(width, heightPx)
    context.fillStyle = pal.plot
    context.fillRect(left, top, right - left, bottom - top)
    const spectrumFreqs = click?.spectrum?.f || []
    const spectrumDb = click?.spectrum?.db || []
    if (spectrumFreqs.length > 1) {
      context.strokeStyle = '#22d3ee'
      context.beginPath()
      spectrumFreqs.forEach((frequency, index) => {
        const x = left + (frequency / Math.max(1, sampleRate / 2)) * (right - left)
        const y = bottom - ((Math.max(-120, Math.min(0, spectrumDb[index] ?? -120)) + 120) / 120) * (bottom - top)
        if (index === 0) context.moveTo(x, y)
        else context.lineTo(x, y)
      })
      context.stroke()
    }
    drawAxes(context, {
      width, height: heightPx, pal,
      xMin: 0, xMax: sampleRate / 2, yMin: -120, yMax: 0,
      xLabel: 'Frequency (kHz)', yLabel: 'dBFS',
      xFormatter: (value) => (value / 1000).toFixed(0),
      yFormatter: (value) => value.toFixed(0),
      xTicks: 4, yTicks: 3,
    })
  }, [click, palette, sampleRate])
  const ref = useCanvas(draw, [click, palette, sampleRate])
  return <canvas ref={ref} className="wk-canvas" style={{ height, width: '100%' }} />
}

export function ConfusionMatrix({ matrix, labels, palette, size = 190, canvasRef }) {
  const draw = useCallback((context, width, heightPx) => {
    const pal = palette
    context.fillStyle = pal.bg
    context.fillRect(0, 0, width, heightPx)
    if (!matrix?.length) {
      context.fillStyle = pal.muted
      context.font = FONT
      context.textAlign = 'center'
      context.fillText('No model run yet', width / 2, heightPx / 2)
      return
    }
    const pad = 34
    const cell = Math.min(
      (width - pad - 8) / Math.max(1, labels.length),
      (heightPx - pad - 8) / Math.max(1, labels.length),
    )
    const max = Math.max(1, ...matrix.flat())
    matrix.forEach((row, rowIndex) => {
      row.forEach((value, columnIndex) => {
        const intensity = value / max
        context.fillStyle = `rgb(${Math.round(236 - intensity * 190)},${Math.round(244 - intensity * 130)},${Math.round(240 - intensity * 60)})`
        context.fillRect(pad + columnIndex * cell, pad + rowIndex * cell, cell - 1, cell - 1)
        context.fillStyle = intensity > 0.55 ? '#fafafa' : '#18181b'
        context.font = SMALL
        context.textAlign = 'center'
        context.textBaseline = 'middle'
        context.fillText(String(value), pad + columnIndex * cell + cell / 2, pad + rowIndex * cell + cell / 2)
      })
    })
    context.fillStyle = pal.muted
    context.textAlign = 'right'
    context.textBaseline = 'middle'
    labels.forEach((label, index) => {
      context.fillText(label.slice(0, 9), pad - 3, pad + index * cell + cell / 2)
    })
    context.save()
    context.translate(10, pad)
    context.rotate(-Math.PI / 2)
    context.textAlign = 'right'
    context.fillText('True', 0, 0)
    context.restore()
    context.textAlign = 'center'
    context.textBaseline = 'top'
    context.fillText('Predicted', pad + (labels.length * cell) / 2, heightPx - 12)
  }, [matrix, labels, palette])
  const ref = useCanvas(draw, [matrix, labels, palette])
  const merged = useCallback((node) => {
    ref.current = node
    if (canvasRef) canvasRef.current = node
  }, [ref, canvasRef])
  return <canvas ref={merged} className="wk-canvas" style={{ height: size, width: '100%' }} />
}

export function useSpectrogramTile(samples, sampleRate, view, spec) {
  return useMemo(() => {
    if (!samples) return null
    return computeSpectrogram(samples, sampleRate, {
      fftSize: spec.fftSize,
      windowName: spec.window,
      overlapPct: spec.overlap,
      startSec: view.startSec,
      durationSec: view.durationSec,
      maxFreq: view.highFreq,
      maxFrames: 1400,
    })
  }, [samples, sampleRate, view.startSec, view.durationSec, view.highFreq, spec.fftSize, spec.window, spec.overlap])
}
