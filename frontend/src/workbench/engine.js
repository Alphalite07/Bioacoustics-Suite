// Audio playback and thesis-figure export helpers.
import { parseWav, monoFrom } from './dsp'

let sharedContext = null

export function audioContext() {
  if (!sharedContext) {
    const Ctor = window.AudioContext || window.webkitAudioContext
    sharedContext = new Ctor()
  }
  return sharedContext
}

export class PlaybackEngine {
  constructor() {
    this.context = null
    this.buffer = null
    this.source = null
    this.gain = null
    this.loop = false
    this.startedAt = 0
    this.offsetSec = 0
    this.rate = 1
    this.durationSec = 0
    this.rateScale = 1
    this.onEnded = null
    this.onTime = null
    this.raf = null
    this.filter = null
  }

  ensureContext() {
    if (!this.context) {
      this.context = audioContext()
      this.gain = this.context.createGain()
      this.gain.connect(this.context.destination)
    }
    return this.context
  }

  load(channels, sampleRate) {
    const context = this.ensureContext()
    const channelCount = Math.max(1, channels.length)
    const frames = Math.max(1, channels[0]?.length || 0)
    let buffer
    let rateScale = 1
    try {
      buffer = context.createBuffer(channelCount, frames, sampleRate)
    } catch {
      // Chromium rejects extreme ultrasonic sample rates (> 384 kHz) in AudioBuffer;
      // fall back to a supported rate and preserve timing via rateScale.
      const fallbackRate = Math.max(8000, Math.min(384000, context.sampleRate || 48000))
      buffer = context.createBuffer(channelCount, frames, fallbackRate)
      rateScale = sampleRate / fallbackRate
    }
    for (let c = 0; c < channels.length; c += 1) buffer.copyToChannel(channels[c], c)
    this.buffer = buffer
    this.rateScale = rateScale
    this.durationSec = frames / Math.max(1, sampleRate)
    return buffer
  }

  stop() {
    if (this.source) {
      try {
        this.source.onended = null
        this.source.stop()
      } catch {
        // already stopped
      }
      this.source.disconnect()
      this.source = null
    }
    if (this.raf) {
      cancelAnimationFrame(this.raf)
      this.raf = null
    }
    if (this.filter) {
      try {
        this.filter.disconnect()
      } catch {
        // already disconnected
      }
      this.filter = null
    }
  }

  // Raven Pro style bandpass: hear only the frequencies inside the active
  // selection. Both band edges are shifted by the time-expansion rate so a
  // 0.1x slowed 40 kHz click keeps the right center frequency and Q.
  setBandFilter(lowHz, highHz, rate = 1) {
    if (!this.filter || !this.context) return
    const safeRate = Math.max(0.01, Number(rate) || 1)
    const maxAudioHz = Math.max(40, this.context.sampleRate * 0.49)
    const low = Math.max(1, (Number(lowHz) || 0) * safeRate)
    const high = Math.max(low + 1, (Number(highHz) || 0) * safeRate)
    const clampedLow = Math.min(maxAudioHz - 1, low)
    const clampedHigh = Math.min(maxAudioHz, Math.max(clampedLow + 1, high))
    const center = Math.min(maxAudioHz, Math.max(20, Math.sqrt(clampedLow * clampedHigh)))
    const bandwidth = Math.max(1, clampedHigh - clampedLow)
    this.filter.frequency.value = center
    this.filter.Q.value = Math.max(0.3, Math.min(20, center / bandwidth))
  }

  play({ startSec = 0, endSec = null, rate = 1, loop = false, channelMode = 'mix', band = null } = {}) {
    if (!this.buffer) return
    this.stop()
    const context = this.ensureContext()
    if (context.state === 'suspended') context.resume()
    const source = context.createBufferSource()
    source.buffer = this.buffer
    const scale = this.rateScale || 1
    source.playbackRate.value = rate * scale
    if (band && Number(band.highHz) > Number(band.lowHz)) {
      const filter = context.createBiquadFilter()
      filter.type = 'bandpass'
      this.filter = filter
      source.connect(filter)
      filter.connect(this.gain)
      this.setBandFilter(band.lowHz, band.highHz, rate)
    } else {
      source.connect(this.gain)
    }
    this.rate = rate
    this.loop = loop
    const start = Math.max(0, Math.min(this.durationSec - 0.001, startSec))
    const end = endSec != null ? Math.min(this.durationSec, endSec) : this.durationSec
    this.playFrom = start
    this.playTo = end
    this.startedAt = context.currentTime
    this.offsetSec = start
    this.channelMode = channelMode
    const bufStart = start * scale
    const bufEnd = end * scale
    if (loop && bufEnd > bufStart) {
      source.loop = true
      source.loopStart = bufStart
      source.loopEnd = bufEnd
      source.start(0, bufStart)
    } else {
      source.start(0, bufStart, Math.max(0.01, bufEnd - bufStart))
    }
    source.onended = () => {
      if (this.source === source) this.onEnded?.()
    }
    this.source = source
    const tick = () => {
      if (!this.source) return
      const elapsed = (context.currentTime - this.startedAt) * this.rate
      const current = this.playFrom + elapsed
      this.currentTime = loop && this.playTo > this.playFrom
        ? this.playFrom + ((current - this.playFrom) % (this.playTo - this.playFrom))
        : current
      this.onTime?.(this.currentTime)
      this.raf = requestAnimationFrame(tick)
    }
    this.raf = requestAnimationFrame(tick)
  }

  setGain(value) {
    if (this.gain) this.gain.gain.value = value
  }
}

// Encode a mono float clip as 16-bit PCM WAV for backend measurement. This is
// serialization only: no filtering, FFT or detection runs in the browser.
export function encodeWavMono(samples, sampleRate) {
  const frames = samples.length
  const buffer = new ArrayBuffer(44 + frames * 2)
  const view = new DataView(buffer)
  const writeTag = (offset, tag) => {
    for (let i = 0; i < 4; i += 1) view.setUint8(offset + i, tag.charCodeAt(i))
  }
  writeTag(0, 'RIFF')
  view.setUint32(4, 36 + frames * 2, true)
  writeTag(8, 'WAVE')
  writeTag(12, 'fmt ')
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeTag(36, 'data')
  view.setUint32(40, frames * 2, true)
  for (let i = 0; i < frames; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i] || 0))
    view.setInt16(44 + i * 2, Math.round(clamped * 32767), true)
  }
  return new Blob([buffer], { type: 'audio/wav' })
}

export async function decodeAudioFile(file) {
  const name = file.name?.toLowerCase() || ''
  if (name.endsWith('.wav')) {
    const buffer = await file.arrayBuffer()
    try {
      const parsed = parseWav(buffer)
      return { ...parsed, native: true, name: file.name }
    } catch {
      // fall through to the browser decoder
    }
  }
  const context = audioContext()
  const buffer = await context.decodeAudioData(await file.arrayBuffer())
  const channels = []
  for (let c = 0; c < buffer.numberOfChannels; c += 1) {
    channels.push(buffer.getChannelData(c).slice())
  }
  return {
    sampleRate: buffer.sampleRate,
    channels,
    durationSec: buffer.duration,
    native: false,
    name: file.name,
  }
}


// --- Export ---------------------------------------------------------------

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  document.body.appendChild(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 2000)
}

// Re-rasterize the active canvas at 300 DPI so figures are thesis-ready.
export function exportCanvasPng(canvas, filename = 'raven_figure', dpi = 300) {
  if (!canvas) return
  const scale = dpi / 96
  const output = document.createElement('canvas')
  output.width = Math.round(canvas.width * scale)
  output.height = Math.round(canvas.height * scale)
  const context = output.getContext('2d')
  context.imageSmoothingEnabled = false
  context.drawImage(canvas, 0, 0, output.width, output.height)
  context.font = `${Math.round(9 * scale)}px monospace`
  context.fillStyle = '#52525b'
  context.fillText(`Bioacoustics Suite · ${dpi} DPI`, 8 * scale, output.height - 6 * scale)
  output.toBlob((blob) => {
    if (blob) downloadBlob(blob, `${filename}_${dpi}dpi.png`)
  }, 'image/png')
}

export function exportCanvasSvg(canvas, filename = 'raven_figure') {
  if (!canvas) return
  const dataUrl = canvas.toDataURL('image/png')
  const width = canvas.width
  const height = canvas.height
  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
  width="${width}pt" height="${height}pt" viewBox="0 0 ${width} ${height}">
  <image x="0" y="0" width="${width}" height="${height}" xlink:href="${dataUrl}" />
</svg>`
  downloadBlob(new Blob([svg], { type: 'image/svg+xml' }), `${filename}.svg`)
}

export function downloadJson(value, filename) {
  downloadBlob(
    new Blob([JSON.stringify(value, null, 2)], { type: 'application/json' }),
    filename,
  )
}
