// Lightweight Praat-style forensic measurements in the browser (F0, jitter,
// shimmer, HNR and F1-F3 by LPC). Used for the forensics inspector; the Python
// Praat pipeline stays the reference implementation for export.

function decimateBy(samples, start, end, factor) {
  const output = new Float32Array(Math.max(1, Math.floor((end - start) / factor)))
  for (let i = 0; i < output.length; i += 1) {
    let sum = 0
    for (let k = 0; k < factor; k += 1) sum += samples[start + i * factor + k] || 0
    output[i] = sum / factor
  }
  return output
}

function autocorrelation(frame, maxLag) {
  const values = new Float64Array(maxLag + 1)
  let energy = 0
  for (let i = 0; i < frame.length; i += 1) energy += frame[i] * frame[i]
  if (energy <= 0) return values
  for (let lag = 0; lag <= maxLag; lag += 1) {
    let sum = 0
    for (let i = 0; i + lag < frame.length; i += 1) sum += frame[i] * frame[i + lag]
    values[lag] = sum / energy
  }
  return values
}

function levinsonLpc(frame, order) {
  const n = frame.length
  const r = new Float64Array(order + 1)
  for (let lag = 0; lag <= order; lag += 1) {
    let sum = 0
    for (let i = 0; i + lag < n; i += 1) sum += frame[i] * frame[i + lag]
    r[lag] = sum
  }
  if (r[0] <= 0) return null
  const a = new Float64Array(order + 1)
  a[0] = 1
  let error = r[0]
  for (let i = 1; i <= order; i += 1) {
    let acc = r[i]
    for (let j = 1; j < i; j += 1) acc += a[j] * r[i - j]
    const k = -acc / error
    const previous = a.slice()
    for (let j = 1; j < i; j += 1) a[j] = previous[j] + k * previous[i - j]
    a[i] = k
    error *= 1 - k * k
    if (error <= 1e-12) break
  }
  return a
}

function lpcFormants(frame, sampleRate, count = 3) {
  const order = 14
  const coefficients = levinsonLpc(frame, order)
  if (!coefficients) return []
  const resolution = 512
  const frequencies = []
  const magnitudes = []
  for (let i = 0; i < resolution; i += 1) {
    const omega = (Math.PI * i) / (resolution - 1)
    let real = 0
    let imag = 0
    for (let k = 0; k <= order; k += 1) {
      real += coefficients[k] * Math.cos(-omega * k)
      imag += coefficients[k] * Math.sin(-omega * k)
    }
    frequencies.push((omega * sampleRate) / (2 * Math.PI))
    magnitudes.push(-20 * Math.log10(Math.hypot(real, imag) + 1e-9))
  }
  const peaks = []
  for (let i = 2; i < resolution - 2; i += 1) {
    if (magnitudes[i] > magnitudes[i - 1] && magnitudes[i] > magnitudes[i + 1]) {
      const frequency = frequencies[i]
      if (frequency > 90 && frequency < sampleRate / 2 - 100) {
        peaks.push({ frequency, magnitude: magnitudes[i] })
      }
    }
  }
  peaks.sort((a, b) => a.frequency - b.frequency)
  return peaks.slice(0, count).map((peak) => peak.frequency)
}

export function praatForensics(samples, sampleRate, beginSec, endSec, options = {}) {
  const { minPitch = 80, maxPitch = 1800 } = options
  if (!samples || samples.length === 0) return null
  const start = Math.max(0, Math.floor(beginSec * sampleRate))
  const end = Math.min(samples.length, Math.ceil(endSec * sampleRate))
  if (end - start < sampleRate * 0.05) return null
  const factor = Math.max(1, Math.floor(sampleRate / 8000))
  const down = decimateBy(samples, start, end, factor)
  const rate = sampleRate / factor
  const frameLength = Math.max(64, Math.round(rate * 0.04))
  const hop = Math.max(16, Math.round(rate * 0.01))
  const minLag = Math.max(2, Math.floor(rate / maxPitch))
  const maxLag = Math.min(frameLength - 1, Math.floor(rate / minPitch))
  const periods = []
  const amplitudes = []
  const pitchTrack = []
  let hnrAcc = 0
  let hnrCount = 0
  for (let offset = 0; offset + frameLength <= down.length; offset += hop) {
    const frame = down.subarray(offset, offset + frameLength)
    let mean = 0
    for (let i = 0; i < frame.length; i += 1) mean += frame[i]
    mean /= frame.length
    let energy = 0
    const centered = new Float32Array(frame.length)
    for (let i = 0; i < frame.length; i += 1) {
      centered[i] = frame[i] - mean
      energy += centered[i] * centered[i]
    }
    if (energy <= 1e-12) continue
    let amplitude = 0
    for (let i = 0; i < frame.length; i += 1) amplitude += Math.abs(centered[i])
    amplitude /= frame.length
    const autocorr = autocorrelation(centered, maxLag)
    let bestLag = -1
    let bestValue = 0
    for (let lag = minLag; lag <= maxLag; lag += 1) {
      if (autocorr[lag] > bestValue) {
        bestValue = autocorr[lag]
        bestLag = lag
      }
    }
    if (bestLag < 0 || bestValue < 0.45) continue
    // Prefer the first local peak close to the global maximum to avoid
    // sub-harmonic (octave-down) pitch errors.
    for (let lag = minLag + 1; lag < maxLag; lag += 1) {
      if (
        autocorr[lag] >= 0.92 * bestValue
        && autocorr[lag] >= autocorr[lag - 1]
        && autocorr[lag] >= autocorr[lag + 1]
      ) {
        bestLag = lag
        bestValue = autocorr[lag]
        break
      }
    }
    const f0 = rate / bestLag
    periods.push(1 / f0)
    amplitudes.push(amplitude)
    hnrAcc += 10 * Math.log10(Math.max(1e-6, bestValue) / Math.max(1e-6, 1 - bestValue))
    hnrCount += 1
    pitchTrack.push({ timeSec: beginSec + (offset + frameLength / 2) / rate, f0 })
  }
  // Median-filter periods to reject residual octave jumps before jitter.
  const sortedPeriods = [...periods].sort((a, b) => a - b)
  const medianPeriod = sortedPeriods.length
    ? sortedPeriods[Math.floor(sortedPeriods.length / 2)]
    : 0
  const stablePeriods = medianPeriod > 0
    ? periods.filter((period) => period >= 0.7 * medianPeriod && period <= 1.4 * medianPeriod)
    : periods
  const sortedAmplitudes = [...amplitudes].sort((a, b) => a - b)
  const medianAmplitude = sortedAmplitudes.length
    ? sortedAmplitudes[Math.floor(sortedAmplitudes.length / 2)]
    : 0
  const stableAmplitudes = medianAmplitude > 0
    ? amplitudes.filter((value) => value >= 0.5 * medianAmplitude && value <= 2 * medianAmplitude)
    : amplitudes
  const formantFrame = down.subarray(
    Math.max(0, Math.floor(down.length / 2) - frameLength),
    Math.max(frameLength, Math.floor(down.length / 2) + frameLength),
  )
  const formants = lpcFormants(formantFrame, rate)
  const mean = (values) => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length)
  const std = (values) => {
    if (values.length < 2) return 0
    const average = mean(values)
    return Math.sqrt(values.reduce((sum, value) => sum + (value - average) ** 2, 0) / (values.length - 1))
  }
  const medianF0 = periods.length ? 1 / mean(periods) : null
  return {
    f0: medianF0,
    f0Min: periods.length ? 1 / Math.max(...periods) : null,
    f0Max: periods.length ? 1 / Math.min(...periods) : null,
    jitterPct: stablePeriods.length > 1 ? (std(stablePeriods) / mean(stablePeriods)) * 100 : null,
    shimmerPct: stableAmplitudes.length > 1 ? (std(stableAmplitudes) / mean(stableAmplitudes)) * 100 : null,
    hnrDb: hnrCount ? hnrAcc / hnrCount : null,
    formants,
    pitchTrack,
    voicedFrames: periods.length,
  }
}
