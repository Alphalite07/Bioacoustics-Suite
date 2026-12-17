// Client-side DSP for the PAM workbench: native-rate WAV parsing, radix-2 FFT,
// STFT spectrograms, LTSA reduction, click detection and colour LUTs.
// Everything runs in the browser so brightness, contrast and colormap changes
// redraw at 60 fps without a server roundtrip.

const TWO_PI = Math.PI * 2

export function isPowerOfTwo(value) {
  return value > 0 && (value & (value - 1)) === 0
}

export function nextPowerOfTwo(value) {
  let n = 1
  while (n < value) n <<= 1
  return n
}

// Iterative in-place radix-2 FFT with cached twiddle factors.
export function createFFT(size) {
  if (!isPowerOfTwo(size)) throw new Error(`FFT size must be a power of two, got ${size}`)
  const cos = new Float64Array(size / 2)
  const sin = new Float64Array(size / 2)
  for (let i = 0; i < size / 2; i += 1) {
    cos[i] = Math.cos((TWO_PI * i) / size)
    sin[i] = Math.sin((TWO_PI * i) / size)
  }
  const reverse = new Uint32Array(size)
  const bits = Math.log2(size)
  for (let i = 0; i < size; i += 1) {
    let r = 0
    for (let b = 0; b < bits; b += 1) r = (r << 1) | ((i >> b) & 1)
    reverse[i] = r
  }
  const re = new Float64Array(size)
  const im = new Float64Array(size)

  return function transform(reInput, imInput) {
    for (let i = 0; i < size; i += 1) {
      re[reverse[i]] = reInput[i]
      im[reverse[i]] = imInput[i]
    }
    for (let len = 2; len <= size; len <<= 1) {
      const half = len >> 1
      const step = size / len
      for (let start = 0; start < size; start += len) {
        for (let k = 0; k < half; k += 1) {
          const twiddle = k * step
          const wr = cos[twiddle]
          const wi = -sin[twiddle]
          const a = start + k
          const b = a + half
          const xr = re[b] * wr - im[b] * wi
          const xi = re[b] * wi + im[b] * wr
          re[b] = re[a] - xr
          im[b] = im[a] - xi
          re[a] += xr
          im[a] += xi
        }
      }
    }
    return { re, im }
  }
}

const WINDOWS = {
  hann: (i, n) => 0.5 - 0.5 * Math.cos((TWO_PI * i) / (n - 1)),
  hamming: (i, n) => 0.54 - 0.46 * Math.cos((TWO_PI * i) / (n - 1)),
  blackman: (i, n) => 0.42 - 0.5 * Math.cos((TWO_PI * i) / (n - 1)) + 0.08 * Math.cos((2 * TWO_PI * i) / (n - 1)),
}

export function makeWindow(name, size) {
  const fn = WINDOWS[name] || WINDOWS.hann
  const values = new Float32Array(size)
  let sum = 0
  for (let i = 0; i < size; i += 1) {
    values[i] = fn(i, size)
    sum += values[i]
  }
  // Coherent gain keeps absolute dB levels independent of the window shape.
  const gain = sum / size || 1
  for (let i = 0; i < size; i += 1) values[i] /= gain
  return values
}

export function windowFor(fftSize, windowName, cache = new Map()) {
  const key = `${windowName}:${fftSize}`
  if (!cache.has(key)) cache.set(key, makeWindow(windowName, fftSize))
  return cache.get(key)
}

// Parse a RIFF/WAVE file without resampling. Returns native sample rate and channels.
export function parseWav(arrayBuffer) {
  const view = new DataView(arrayBuffer)
  const readTag = (offset) => String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  )
  if (readTag(0) !== 'RIFF' || readTag(8) !== 'WAVE') {
    throw new Error('Not a RIFF/WAVE file')
  }
  let offset = 12
  let fmt = null
  let dataStart = -1
  let dataLength = 0
  while (offset + 8 <= view.byteLength) {
    const tag = readTag(offset)
    const size = view.getUint32(offset + 4, true)
    const body = offset + 8
    if (tag === 'fmt ') {
      let format = view.getUint16(body, true)
      const channels = view.getUint16(body + 2, true)
      const sampleRate = view.getUint32(body + 4, true)
      const bitsPerSample = view.getUint16(body + 14, true)
      if (format === 0xfffe && size >= 40) format = view.getUint16(body + 24, true)
      fmt = { format, channels, sampleRate, bitsPerSample }
    } else if (tag === 'data') {
      dataStart = body
      dataLength = Math.min(size, view.byteLength - body)
    }
    offset = body + size + (size % 2)
    if (fmt && dataStart >= 0) break
  }
  if (!fmt || dataStart < 0) throw new Error('WAVE file is missing fmt or data chunk')
  const { format, channels, sampleRate, bitsPerSample } = fmt
  const bytesPerSample = bitsPerSample / 8
  const frameCount = Math.floor(dataLength / (bytesPerSample * channels))
  const output = Array.from({ length: channels }, () => new Float32Array(frameCount))
  const readSample = (() => {
    if (format === 3) {
      if (bitsPerSample === 32) return (o) => view.getFloat32(o, true)
      if (bitsPerSample === 64) return (o) => view.getFloat64(o, true)
      throw new Error('Unsupported float WAVE bit depth')
    }
    if (bitsPerSample === 8) return (o) => (view.getUint8(o) - 128) / 128
    if (bitsPerSample === 16) return (o) => view.getInt16(o, true) / 32768
    if (bitsPerSample === 24) {
      return (o) => {
        const value = view.getUint8(o) | (view.getUint8(o + 1) << 8) | (view.getInt8(o + 2) << 16)
        return value / 8388608
      }
    }
    if (bitsPerSample === 32) return (o) => view.getInt32(o, true) / 2147483648
    throw new Error('Unsupported PCM WAVE bit depth')
  })()
  for (let frame = 0; frame < frameCount; frame += 1) {
    const base = dataStart + frame * bytesPerSample * channels
    for (let channel = 0; channel < channels; channel += 1) {
      output[channel][frame] = readSample(base + channel * bytesPerSample)
    }
  }
  return { sampleRate, channels: output, durationSec: frameCount / sampleRate }
}

export function monoFrom(channels, channelIndex = 'mix') {
  if (!channels.length) return new Float32Array(0)
  if (channels.length === 1) return channels[0]
  if (channelIndex === 'mix') {
    const mono = new Float32Array(channels[0].length)
    for (let c = 0; c < channels.length; c += 1) {
      const data = channels[c]
      for (let i = 0; i < data.length; i += 1) mono[i] += data[i]
    }
    for (let i = 0; i < mono.length; i += 1) mono[i] /= channels.length
    return mono
  }
  const index = Math.max(0, Math.min(channels.length - 1, Number(channelIndex) || 0))
  return channels[index]
}

// Compute a dB STFT tile for one time window. Columns are capped so the
// spectrogram stays redrawable at 60 fps.
export function computeSpectrogram(samples, sampleRate, options = {}) {
  const {
    fftSize = 1024,
    windowName = 'hann',
    overlapPct = 75,
    startSec = 0,
    durationSec = 5,
    maxFreq = null,
    maxFrames = 1400,
  } = options
  const size = Math.max(64, fftSize)
  if (!samples || samples.length === 0) return null
  const nyquist = sampleRate / 2
  const fmax = Math.min(maxFreq || nyquist, nyquist)
  const start = Math.max(0, Math.floor(startSec * sampleRate))
  const end = Math.min(samples.length, Math.ceil((startSec + durationSec) * sampleRate))
  if (end - start < size) return null
  const hopBase = Math.max(1, Math.round(size * (1 - overlapPct / 100)))
  const available = end - start
  const columns = Math.max(1, Math.min(maxFrames, Math.floor((available - size) / hopBase) + 1))
  const hop = columns > maxFrames ? hopBase : Math.max(hopBase, Math.floor((available - size) / Math.max(1, columns - 1)))
  const usableColumns = Math.max(1, Math.min(columns, Math.floor((available - size) / hop) + 1))
  const bins = Math.min(size / 2 + 1, Math.floor(((size / 2) * fmax) / nyquist) + 1)
  const db = new Float32Array(usableColumns * bins)
  const fft = createFFT(size)
  const win = windowFor(size, windowName)
  const re = new Float64Array(size)
  const im = new Float64Array(size)
  let minDb = Infinity
  let maxDb = -Infinity
  for (let column = 0; column < usableColumns; column += 1) {
    const offset = start + column * hop
    for (let i = 0; i < size; i += 1) {
      re[i] = (samples[offset + i] || 0) * win[i]
      im[i] = 0
    }
    const transformed = fft(re, im)
    const columnBase = column * bins
    for (let bin = 0; bin < bins; bin += 1) {
      const magnitude = Math.hypot(transformed.re[bin], transformed.im[bin]) / (size / 4)
      const value = 20 * Math.log10(magnitude + 1e-12)
      db[columnBase + bin] = value
      if (value < minDb) minDb = value
      if (value > maxDb) maxDb = value
    }
  }
  return {
    db,
    columns: usableColumns,
    bins,
    fftSize: size,
    hopSamples: hop,
    sampleRate,
    fmax,
    minDb,
    maxDb,
    startSec,
    durationSec: (usableColumns * hop + size) / sampleRate,
    frameTimes: Array.from({ length: usableColumns }, (_, c) => startSec + (c * hop + size / 2) / sampleRate),
    freqStep: fmax / Math.max(1, bins - 1),
  }
}

// One-sided power spectrum at a single time, returned in dB.
export function spectrumAt(samples, sampleRate, timeSec, options = {}) {
  const { fftSize = 4096, windowName = 'hann', maxFreq = null } = options
  const size = Math.max(64, fftSize)
  const start = Math.max(0, Math.min(samples.length - size, Math.floor(timeSec * sampleRate) - size / 2))
  if (start < 0 || samples.length < size) return null
  const fft = createFFT(size)
  const win = windowFor(size, windowName)
  const re = new Float64Array(size)
  const im = new Float64Array(size)
  for (let i = 0; i < size; i += 1) {
    re[i] = (samples[start + i] || 0) * win[i]
    im[i] = 0
  }
  const { re: rr, im: ii } = fft(re, im)
  const nyquist = sampleRate / 2
  const fmax = Math.min(maxFreq || nyquist, nyquist)
  const bins = Math.min(size / 2 + 1, Math.floor(((size / 2) * fmax) / nyquist) + 1)
  const freqs = new Float32Array(bins)
  const power = new Float32Array(bins)
  for (let bin = 0; bin < bins; bin += 1) {
    freqs[bin] = (bin * nyquist) / (size / 2)
    const magnitude = Math.hypot(rr[bin], ii[bin]) / (size / 4)
    power[bin] = 20 * Math.log10(magnitude + 1e-12)
  }
  return { freqs, power, fftSize: size }
}

// Long-term spectral average: collapse a spectrogram into tave/dfreq cells.
export function waveformPeaks(samples, sampleRate, startSec, durationSec, width) {
  if (!samples || samples.length === 0) {
    const empty = new Float32Array(Math.max(1, Math.floor(width)))
    return { mins: empty, maxs: empty, columns: empty.length }
  }
  const start = Math.max(0, Math.floor(startSec * sampleRate))
  const end = Math.min(samples.length, Math.ceil((startSec + durationSec) * sampleRate))
  const columns = Math.max(1, Math.floor(width))
  const mins = new Float32Array(columns)
  const maxs = new Float32Array(columns)
  if (end <= start) return { mins, maxs, columns }
  const perColumn = (end - start) / columns
  for (let column = 0; column < columns; column += 1) {
    const from = start + Math.floor(column * perColumn)
    const to = Math.min(end, start + Math.floor((column + 1) * perColumn) + 1)
    let min = 0
    let max = 0
    for (let i = from; i < to; i += 1) {
      const value = samples[i]
      if (value < min) min = value
      if (value > max) max = value
    }
    mins[column] = min
    maxs[column] = max
  }
  return { mins, maxs, columns }
}

// --- Colormaps -------------------------------------------------------------

const CONTROL_POINTS = {
  viridis: [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
  magma: [[0, 0, 4], [81, 18, 124], [183, 55, 121], [252, 137, 97], [252, 253, 191]],
  inferno: [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
  jet: [[0, 0, 131], [0, 128, 255], [0, 255, 128], [255, 255, 0], [255, 0, 0], [128, 0, 0]],
  // Raven Pro: white paper, dark ink for strong signals.
  grayscale: [[255, 255, 255], [0, 0, 0]],
  grayInverted: [[0, 0, 0], [255, 255, 255]],
}

const lutCache = new Map()

export function colormapLut(name) {
  const points = CONTROL_POINTS[name] || CONTROL_POINTS.grayscale
  if (lutCache.has(name)) return lutCache.get(name)
  const lut = new Uint8Array(256 * 3)
  for (let i = 0; i < 256; i += 1) {
    const scaled = (i / 255) * (points.length - 1)
    const low = Math.floor(scaled)
    const high = Math.min(points.length - 1, low + 1)
    const blend = scaled - low
    for (let channel = 0; channel < 3; channel += 1) {
      lut[i * 3 + channel] = Math.round(
        points[low][channel] * (1 - blend) + points[high][channel] * blend,
      )
    }
  }
  lutCache.set(name, lut)
  return lut
}

// Apply brightness/contrast in LUT space, then paint the tile into an ImageData.
export function renderSpectrogramImage(tile, target, options = {}) {
  const {
    cmap = 'grayscale',
    brightness = 0,
    contrast = 1,
    floorDb = -110,
    ceilingDb = -20,
  } = options
  const lut = colormapLut(cmap)
  const context = typeof target.createImageData === 'function'
    ? target
    : target.getContext('2d')
  const image = context.createImageData(tile.columns, tile.bins)
  const data = image.data
  const span = Math.max(1, ceilingDb - floorDb)
  // Brightness is a display offset in dB; contrast is a linear multiplier
  // around the mid-grey point, so 1.00x is unchanged.
  const gain = Math.max(0.05, contrast)
  const offset = brightness / span
  for (let column = 0; column < tile.columns; column += 1) {
    const source = column * tile.bins
    for (let bin = 0; bin < tile.bins; bin += 1) {
      let normalized = (tile.db[source + bin] - floorDb) / span
      normalized = (normalized - 0.5) * gain + 0.5 + offset
      const index = Math.max(0, Math.min(255, Math.round(normalized * 255)))
      const targetIndex = ((tile.bins - 1 - bin) * tile.columns + column) * 4
      data[targetIndex] = lut[index * 3]
      data[targetIndex + 1] = lut[index * 3 + 1]
      data[targetIndex + 2] = lut[index * 3 + 2]
      data[targetIndex + 3] = 255
    }
  }
  return image
}

export function formatFrequency(hz) {
  if (!Number.isFinite(hz)) return '—'
  return hz >= 1000 ? `${(hz / 1000).toFixed(2)} kHz` : `${hz.toFixed(0)} Hz`
}

export function formatTime(sec) {
  if (!Number.isFinite(sec)) return '—'
  const sign = sec < 0 ? '-' : ''
  const value = Math.abs(sec)
  const minutes = Math.floor(value / 60)
  const seconds = value - minutes * 60
  return `${sign}${minutes}:${seconds.toFixed(3).padStart(6, '0')}`
}
