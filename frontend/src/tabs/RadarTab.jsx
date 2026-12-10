import React, { useEffect, useRef, useState } from 'react'
import { Mic, MicOff } from 'lucide-react'

export default function RadarTab({ taxonId }) {
  const [active, setActive] = useState(false)
  const [status, setStatus] = useState('Standby')
  const [dbThreshold, setDbThreshold] = useState(-35)
  const [telemetry, setTelemetry] = useState({
    frames_received: 0,
    buffer_seconds: 0,
    rms_db: -90,
    peak_hz: 0,
    tkeo_clicks: 0,
  })
  const [detections, setDetections] = useState([])
  const [error, setError] = useState('')

  const wsRef = useRef(null)
  const audioCtxRef = useRef(null)
  const streamRef = useRef(null)
  const processorRef = useRef(null)
  const canvasRef = useRef(null)
  const waterfallRef = useRef(null)

  const drawWave = (samples) => {
    const canvas = canvasRef.current
    if (!canvas || !samples?.length) return
    const ctx = canvas.getContext('2d')
    const { width, height } = canvas
    ctx.fillStyle = '#fafafa'
    ctx.fillRect(0, 0, width, height)

    ctx.strokeStyle = '#e4e4e7'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(0, height / 2)
    ctx.lineTo(width, height / 2)
    ctx.stroke()

    ctx.strokeStyle = '#18181b'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    samples.forEach((v, i) => {
      const x = (i / Math.max(1, samples.length - 1)) * width
      const y = height / 2 - v * (height * 0.45)
      if (i === 0) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    })
    ctx.stroke()
  }

  const drawWaterfallColumn = (specDb) => {
    const canvas = waterfallRef.current
    if (!canvas || !specDb?.length) return
    const ctx = canvas.getContext('2d')
    const { width, height } = canvas
    // Shift existing waterfall 3px left
    const shift = 3
    const img = ctx.getImageData(shift, 0, width - shift, height)
    ctx.putImageData(img, 0, 0)

    const bins = specDb.length
    const binH = height / bins
    for (let i = 0; i < bins; i++) {
      const db = specDb[i]
      // Map [-60, +30] dB to grayscale intensity
      const norm = Math.max(0, Math.min(1, (db + 55) / 80))
      const val = Math.round(255 * (1 - norm))
      ctx.fillStyle = `rgb(${val}, ${val}, ${Math.min(255, val + Math.round(norm * 40))})`
      const y = height - (i + 1) * binH
      ctx.fillRect(width - shift, y, shift, Math.ceil(binH))
    }
  }

  const stopRadar = () => {
    try {
      processorRef.current?.disconnect()
      audioCtxRef.current?.close()
      streamRef.current?.getTracks().forEach((t) => t.stop())
      wsRef.current?.close()
    } catch {
      // ignore
    }
    processorRef.current = null
    audioCtxRef.current = null
    streamRef.current = null
    wsRef.current = null
    setActive(false)
    setStatus('Standby')
  }

  useEffect(() => () => stopRadar(), [])

  useEffect(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'config', db_threshold: dbThreshold, taxon_id: taxonId }))
    }
  }, [dbThreshold, taxonId])

  const startRadar = async () => {
    setError('')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false })
      streamRef.current = stream
      const AudioCtx = window.AudioContext || window.webkitAudioContext
      const audioCtx = new AudioCtx()
      audioCtxRef.current = audioCtx

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/radar`)
      wsRef.current = ws

      ws.onopen = () => {
        setStatus('Streaming')
        setActive(true)
        ws.send(
          JSON.stringify({
            type: 'config',
            taxon_id: taxonId,
            sample_rate: audioCtx.sampleRate,
            db_threshold: dbThreshold,
          })
        )

        const source = audioCtx.createMediaStreamSource(stream)
        const processor = audioCtx.createScriptProcessor(4096, 1, 1)
        processorRef.current = processor

        processor.onaudioprocess = (ev) => {
          if (ws.readyState !== WebSocket.OPEN) return
          const floatData = ev.inputBuffer.getChannelData(0)
          const copy = new Float32Array(floatData.length)
          copy.set(floatData)
          ws.send(copy.buffer)
        }

        source.connect(processor)
        processor.connect(audioCtx.destination)
      }

      ws.onmessage = (ev) => {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'telemetry') {
          setTelemetry(msg)
          drawWave(msg.waveform)
          drawWaterfallColumn(msg.spectrum_db)
        } else if (msg.type === 'detection') {
          setDetections((prev) => [{ ...msg, ts: new Date().toLocaleTimeString() }, ...prev].slice(0, 20))
        }
      }

      ws.onerror = () => {
        setError('WebSocket connection error.')
        stopRadar()
      }
    } catch (err) {
      setError(`Microphone error: ${err.message}`)
      stopRadar()
    }
  }

  const classifyNow = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: 'classify_now' }))
    }
  }

  const dbPercent = Math.max(0, Math.min(100, ((telemetry.rms_db + 80) / 80) * 100))

  return (
    <div className="space-y-5">
      <div className="panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-zinc-900">Live PAMGuard Acoustic Radar ({taxonId})</h2>
          <p className="text-xs text-zinc-500">
            Real-time scrolling waterfall spectrogram, oscilloscope, TKEO click impulse counter, and auto-triggered AI classification over <code className="font-mono">/ws/radar</code>.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          {active && (
            <button type="button" onClick={classifyNow} className="btn-secondary">
              Sample Buffer
            </button>
          )}
          <button
            type="button"
            onClick={active ? stopRadar : startRadar}
            className={
              active
                ? 'inline-flex items-center gap-2 rounded-md bg-red-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-red-700 cursor-pointer'
                : 'btn-primary'
            }
          >
            {active ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
            {active ? 'Stop Stream' : 'Start Microphone'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-300 bg-red-50 p-3 text-xs text-red-800">{error}</div>
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        <div className="panel p-4 lg:col-span-7 space-y-3">
          <div className="flex items-center justify-between">
            <span className="label-caps">Live Waterfall Spectrogram &amp; Oscilloscope</span>
            <span className="font-mono text-[11px] text-zinc-600">{status}</span>
          </div>
          <canvas ref={waterfallRef} width={680} height={130} className="w-full rounded border border-zinc-200 bg-white" />
          <canvas ref={canvasRef} width={680} height={110} className="w-full rounded border border-zinc-200 bg-[#fafafa]" />
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-zinc-600">Trigger Threshold</span>
              <span className="font-mono tabular-nums text-zinc-900">{dbThreshold} dBFS</span>
            </div>
            <input type="range" min="-65" max="-5" value={dbThreshold} onChange={(e) => setDbThreshold(Number(e.target.value))} className="w-full accent-zinc-900" />
          </div>
        </div>

        <div className="panel p-4 lg:col-span-5 space-y-4">
          <div className="label-caps">Real-Time Telemetry</div>
          <div className="grid grid-cols-2 gap-3">
            {[
              ['RMS Level', `${telemetry.rms_db} dB`],
              ['Peak Freq', `${telemetry.peak_hz} Hz`],
              ['TKEO Clicks/Buf', telemetry.tkeo_clicks ?? 0],
              ['Buffer / Frames', `${telemetry.buffer_seconds}s · ${telemetry.frames_received}`],
            ].map(([k, v]) => (
              <div key={k} className="panel-muted p-3">
                <div className="text-[11px] text-zinc-500">{k}</div>
                <div className="mt-0.5 font-mono text-base font-semibold tabular-nums text-zinc-900">{v}</div>
              </div>
            ))}
          </div>

          <div>
            <div className="mb-1 flex justify-between text-[11px] text-zinc-500">
              <span>Signal Energy</span>
              <span className="font-mono tabular-nums">{Math.round(dbPercent)}%</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200">
              <div className="h-full bg-zinc-900 transition-all duration-100" style={{ width: `${dbPercent}%` }} />
            </div>
          </div>
        </div>
      </div>

      <div className="panel p-4">
        <div className="label-caps mb-3">Detections ({detections.length})</div>
        {detections.length === 0 ? (
          <p className="text-xs text-zinc-500">No vocalization triggers captured yet.</p>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {detections.map((d, i) => (
              <div key={i} className="panel-muted p-3 space-y-2">
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span className="text-zinc-500">{d.ts}</span>
                  <span className="font-semibold text-zinc-900">
                    {d.pred_label.toUpperCase()} ({d.pred_conf}%)
                  </span>
                </div>
                {d.spectrogram_b64 && (
                  <img src={d.spectrogram_b64} alt="Live" className="h-24 w-full rounded border border-zinc-200 object-cover" />
                )}
                <div className="text-[11px] text-zinc-600">
                  Match: {d.match_label} ({d.match_conf}%)
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
