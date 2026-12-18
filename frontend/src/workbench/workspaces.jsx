import React, { useMemo, useState } from 'react'
import {
  BTDisplay,
  ClickSpectrum,
  ClickWaveform,
  ConfusionMatrix,
  IciHistogram,
  LtsaPlot,
  SpectrogramPlot,
  SpectrumPlot,
  WaveformPlot,
} from './Plots'
import {
  Field,
  ModuleInspector,
  NumberField,
  PAMGUARD_MODULES,
  PamguardChain,
  SelectField,
  SelectionTable,
  Slider,
  Stat,
  Toggle,
  ToolButton,
} from './panels'
import { exportCanvasPng, exportCanvasSvg } from './engine'
import { formatFrequency, formatTime } from './dsp'

const CMAPS = [
  { value: 'grayscale', label: 'Grayscale (Raven)' },
  { value: 'grayInverted', label: 'Inverted Grayscale' },
  { value: 'viridis', label: 'Viridis' },
  { value: 'magma', label: 'Magma' },
  { value: 'inferno', label: 'Inferno' },
  { value: 'jet', label: 'Jet (Triton)' },
]

export function SpecControls({ wb, compact = false }) {
  return (
    <div className={`wk-controls ${compact ? 'is-compact' : ''}`}>
      <Field label="Colormap">
        <SelectField value={wb.spec.cmap} onChange={(value) => wb.setSpec({ cmap: value })} options={CMAPS} width={148} />
      </Field>
      <Slider label="Brightness" value={wb.spec.brightness} min={-30} max={30} step={1}
        onChange={(value) => wb.setSpec({ brightness: value })}
        display={`${wb.spec.brightness > 0 ? '+' : ''}${wb.spec.brightness.toFixed(0)} dB`} />
      <Slider label="Contrast" value={wb.spec.contrast} min={0.25} max={4} step={0.05}
        onChange={(value) => wb.setSpec({ contrast: value })}
        display={`${wb.spec.contrast.toFixed(2)}×`} />
      <ToolButton title="Reset brightness, contrast and frequency limits" onClick={wb.resetDisplay}>Reset</ToolButton>
      <Field label="FFT">
        <SelectField value={String(wb.spec.fftSize)} onChange={(value) => wb.setSpec({ fftSize: Number(value) })}
          options={['256', '512', '1024', '2048', '4096']} width={72} />
      </Field>
      <Field label="Window">
        <SelectField value={wb.spec.window} onChange={(value) => wb.setSpec({ window: value })}
          options={['hann', 'hamming', 'blackman']} width={92} />
      </Field>
      <Field label="Overlap">
        <SelectField value={String(wb.spec.overlap)} onChange={(value) => wb.setSpec({ overlap: Number(value) })}
          options={[{ value: '50', label: '50%' }, { value: '75', label: '75%' }, { value: '90', label: '90%' }]} width={64} />
      </Field>
      <div className="wk-zoom-group">
        <ToolButton title="Zoom time in (X+)" onClick={() => wb.zoomX(0.75)}>X+</ToolButton>
        <ToolButton title="Zoom time out (X-)" onClick={() => wb.zoomX(1.33)}>X−</ToolButton>
        <ToolButton title="Zoom frequency in (Y+)" onClick={() => wb.zoomY(0.75)}>Y+</ToolButton>
        <ToolButton title="Zoom frequency out (Y-)" onClick={() => wb.zoomY(1.33)}>Y−</ToolButton>
        <ToolButton title="Zoom to selection" onClick={wb.zoomSelection} disabled={wb.activeSelection < 0}>Sel</ToolButton>
        <ToolButton title="Zoom full view" onClick={wb.zoomFull}>Full</ToolButton>
      </div>
    </div>
  )
}

export function OverlayToggles({ wb }) {
  const items = [
    ['selections', 'Raven Selections'],
    ['ai', 'AI Detections'],
    ['whistles', 'PAMGuard Whistle Contours'],
    ['clicks', 'TKEO Clicks'],
    ['pitch', 'Praat Pitch (F0) & Formants'],
  ]
  return (
    <div className="wk-overlays">
      {items.map(([key, label]) => (
        <Toggle key={key} label={label} checked={Boolean(wb.overlays[key])}
          onChange={(value) => wb.setOverlays({ ...wb.overlays, [key]: value })} />
      ))}
    </div>
  )
}

export function PlaybackBar({ wb }) {
  return (
    <div className="wk-playbar">
      <ToolButton variant="primary" onClick={wb.togglePlay} title="Play / stop (Space)">
        {wb.playing ? '■ Stop' : '▶ Play'}
      </ToolButton>
      <Field label="Speed">
        <SelectField value={String(wb.playRate)} onChange={(value) => wb.setPlayRate(Number(value))}
          options={[
            { value: '1', label: '1.0×' },
            { value: '0.5', label: '0.5×' },
            { value: '0.25', label: '0.25×' },
            { value: '0.1', label: '0.1×' },
          ]} width={70} />
      </Field>
      <Toggle label="Loop selection" checked={wb.loopSelection} onChange={wb.setLoopSelection} />
      <Toggle label="Filter to box" checked={wb.filterToBox} onChange={wb.setFilterToBox} />
      <Slider label="Gain" value={wb.gain} min={0} max={2} step={0.05}
        onChange={(value) => wb.setGain(value)} display={`${Math.round(wb.gain * 100)}%`} />
      <span className="wk-mono wk-time">
        {formatTime(wb.playhead ?? wb.view.startSec)} / {formatTime(wb.audio?.durationSec ?? 0)}
      </span>
      <span className="wk-mono wk-hint-inline">
        {wb.audio ? `${(wb.audio.sampleRate / 1000).toFixed(3)} kHz native · ${wb.audio.channels.length} ch` : 'no audio'}
      </span>
    </div>
  )
}

function CursorReadout({ wb }) {
  const cursor = wb.cursor
  return (
    <div className="wk-readout-strip wk-mono">
      <span>t = {cursor ? cursor.timeSec.toFixed(3) : '—'} s</span>
      <span>f = {cursor ? formatFrequency(cursor.freqHz) : '—'}</span>
      <span>{(cursor?.db != null ? cursor.db + wb.spec.calibration : null) != null
        ? `${(cursor.db + wb.spec.calibration).toFixed(1)} dB re 1 µPa`
        : '— dB re 1 µPa'}</span>
      <span className="wk-grow" />
      <span>{wb.selections.length} selections</span>
      <span>{wb.clicks.length} clicks</span>
      <span>{wb.audio ? `${wb.audio.name}` : 'no file'}</span>
    </div>
  )
}

function SpectrogramPanel({ wb, height = 280, showControls = true, canvasRef }) {
  return (
    <div className="wk-panel">
      <div className="wk-panel-head">
        <span className="wk-panel-title">
          Spectrogram · fs {wb.audio ? (wb.audio.sampleRate / 1000).toFixed(1) : '--'} kHz
          {' '}(0–{wb.audio ? (wb.audio.sampleRate / 2000).toFixed(1) : '--'} kHz) · FFT {wb.spec.fftSize}
        </span>
        <span className="wk-mono wk-panel-meta">
          {wb.spec.window} · {wb.spec.overlap}% overlap
        </span>
      </div>
      {showControls && <SpecControls wb={wb} />}
      <SpectrogramPlot
        tile={wb.tile}
        view={wb.view}
        palette={wb.palette}
        cmap={wb.spec.cmap}
        brightness={wb.spec.brightness}
        contrast={wb.spec.contrast}
        floorDb={wb.spec.floorDb}
        ceilingDb={wb.spec.ceilingDb}
        selections={wb.selections}
        hover={wb.cursor}
        playhead={wb.playhead}
        height={height}
        canvasRef={canvasRef || wb.mainCanvasRef}
        showSelections={wb.overlays.selections}
        aiDetections={wb.overlays.ai ? wb.aiDetections : []}
        contours={wb.overlays.whistles ? wb.contours : []}
        clickEvents={wb.overlays.clicks ? wb.clicks : []}
        pitchTrack={wb.overlays.pitch ? wb.forensics?.pitchTrack : null}
        onHover={wb.setCursor}
        onSelect={wb.createSelection}
        onUpdateSelection={wb.focusSelection}
        onZoom={wb.onSpectrogramZoom}
      />
      <OverlayToggles wb={wb} />
      <CursorReadout wb={wb} />
    </div>
  )
}

function ExportRow({ wb, canvasRef, name }) {
  return (
    <div className="wk-export-row">
      <ToolButton onClick={() => exportCanvasPng(canvasRef.current, name, 300)}>Export 300 DPI PNG</ToolButton>
      <ToolButton onClick={() => exportCanvasSvg(canvasRef.current, name)}>Export SVG</ToolButton>
      <span className="wk-hint">Captures axes, colorbar, overlays and scale bars of the active canvas.</span>
    </div>
  )
}

export function RavenWorkspace({ wb }) {
  const specRef = React.useRef(null)
  const spectrumRef = React.useRef(null)
  return (
    <div className="wk-raven">
      <div className="wk-raven-main">
        <div className="wk-panel">
          <div className="wk-panel-head">
            <span className="wk-panel-title">Waveform · Channel 1</span>
            <span className="wk-mono wk-panel-meta">linked time axis</span>
          </div>
          <WaveformPlot
            samples={wb.samples}
            sampleRate={wb.audio?.sampleRate || 1}
            view={wb.view}
            palette={wb.palette}
            playhead={wb.playhead}
            onSeek={wb.seekTo}
            height={84}
          />
        </div>
        <SpectrogramPanel wb={wb} height="fill" canvasRef={specRef} />
      </div>
      <aside className="wk-right-dock">
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Power spectrum</span></div>
          <SpectrumPlot
            samples={wb.samples}
            sampleRate={wb.audio?.sampleRate || 1}
            cursor={wb.cursor}
            view={wb.view}
            palette={wb.palette}
            floorDb={wb.spec.floorDb}
            ceilingDb={wb.spec.ceilingDb}
            fftSize={wb.spec.fftSize}
            windowName={wb.spec.window}
            height={170}
            canvasRef={spectrumRef}
            band={wb.selectionSummary}
          />
        </div>
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Selection inspector</span></div>
          <SelectionSummary wb={wb} />
        </div>
        <PlaybackBar wb={wb} />
        <ExportRow wb={wb} canvasRef={specRef} name="raven_pro_spectrogram" />
        <VideoDrawer wb={wb} />
      </aside>
      <div className="wk-raven-table">
        <div className="wk-panel-head">
          <span className="wk-panel-title">Raven Pro Selection Table</span>
          <span className="wk-mono wk-panel-meta">Space play · A accept · R reject · E relabel</span>
        </div>
        <SelectionTable
          selections={wb.selections}
          activeIndex={wb.activeSelection}
          onFocus={wb.focusSelection}
          onPlay={wb.playSelection}
          onLabel={wb.relabelSelection}
          onStatus={wb.setSelectionStatus}
          onDelete={wb.removeSelection}
          projectMode={Boolean(wb.projectId)}
        />
      </div>
    </div>
  )
}

function SelectionSummary({ wb }) {
  const selection = wb.selections[wb.activeSelection]
  if (!selection) return <p className="wk-note">No active selection. Drag a box on the spectrogram.</p>
  return (
    <div className="wk-stats-grid">
      <Stat label="Begin" value={selection.beginTime.toFixed(3)} unit="s" />
      <Stat label="End" value={selection.endTime.toFixed(3)} unit="s" />
      <Stat label="Low freq" value={(selection.lowFreq / 1000).toFixed(2)} unit="kHz" />
      <Stat label="High freq" value={(selection.highFreq / 1000).toFixed(2)} unit="kHz" />
      <Stat label="Peak freq" value={(selection.peakFreq / 1000).toFixed(2)} unit="kHz" />
      <Stat label="SNR" value={selection.snr?.toFixed(1)} unit="dB" />
      <Stat label="Label" value={selection.label || 'unlabelled'} />
      <Stat label="Status" value={selection.status} tone={selection.status === 'accepted' ? 'ok' : selection.status === 'rejected' ? 'bad' : 'warn'} />
    </div>
  )
}

export function DeploymentTimeline({ wb, canvasRef }) {
  const files = wb.summary?.files || []
  React.useEffect(() => {
    const canvas = canvasRef?.current
    if (!canvas || !files.length) return
    const drawTimeline = () => {
      const rect = canvas.getBoundingClientRect()
      const width = Math.max(320, Math.round(rect.width || 760))
      const height = 128
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      canvas.width = Math.round(width * dpr)
      canvas.height = Math.round(height * dpr)
      const ctx = canvas.getContext('2d')
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      const palette = wb.palette || {}
      ctx.fillStyle = palette.bg || '#ffffff'
      ctx.fillRect(0, 0, width, height)
      const left = 40
      const right = width - 16
      const top = 14
      const bottom = height - 28
      const maxClicks = Math.max(1, ...files.map((file) => file.click_count || 0))
      const slot = (right - left) / Math.max(1, files.length)
      ctx.strokeStyle = palette.grid || '#e4e4e7'
      ctx.lineWidth = 1
      ctx.beginPath()
      ctx.moveTo(left, top)
      ctx.lineTo(left, bottom)
      ctx.lineTo(right, bottom)
      ctx.stroke()
      ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'
      ctx.fillStyle = palette.muted || '#71717a'
      ctx.textAlign = 'right'
      ctx.fillText(String(maxClicks), left - 6, top + 8)
      ctx.fillText('0', left - 6, bottom)
      ctx.textAlign = 'left'
      files.forEach((file, index) => {
        const x = left + index * slot
        const barWidth = Math.min(48, Math.max(2, slot * 0.55))
        const barX = x + (slot - barWidth) / 2
        const clicks = file.click_count || 0
        const barHeight = (clicks / maxClicks) * (bottom - top - 8)
        ctx.fillStyle = palette.accent || '#0f766e'
        ctx.globalAlpha = 0.8
        ctx.fillRect(barX, bottom - barHeight, barWidth, barHeight)
        ctx.globalAlpha = 1
        if (file.buzz_count) {
          ctx.fillStyle = palette.selection || '#b91c1c'
          const capHeight = Math.max(2, Math.min(barHeight, (file.buzz_count / maxClicks) * (bottom - top - 8)))
          ctx.fillRect(barX, bottom - barHeight - capHeight - 1, barWidth, capHeight)
        }
        if (files.length <= 20 || index % Math.ceil(files.length / 20) === 0) {
          ctx.fillStyle = palette.muted || '#71717a'
          ctx.textAlign = 'center'
          const shortLabel = files.length === 1 ? (file.filename || '1') : String(file.order ?? index + 1)
          ctx.fillText(shortLabel, x + slot / 2, bottom + 12)
          ctx.textAlign = 'left'
        }
      })
      const aciValues = files.map((file) => (file.aci == null ? null : file.aci))
      const finiteAci = aciValues.filter((value) => value != null)
      if (finiteAci.length > 1) {
        const aciMax = Math.max(...finiteAci) || 1
        ctx.strokeStyle = palette.ink || '#18181b'
        ctx.globalAlpha = 0.55
        ctx.beginPath()
        let started = false
        aciValues.forEach((value, index) => {
          if (value == null) return
          const x = left + index * slot + slot / 2
          const y = bottom - (value / aciMax) * (bottom - top - 8)
          if (!started) {
            ctx.moveTo(x, y)
            started = true
          } else {
            ctx.lineTo(x, y)
          }
        })
        ctx.stroke()
        ctx.globalAlpha = 1
      }
      ctx.fillStyle = palette.muted || '#71717a'
      ctx.fillText('file order · teal bars = clicks · red = buzz · line = ACI', left, height - 4)
    }
    drawTimeline()
    const observer = new ResizeObserver(drawTimeline)
    observer.observe(canvas)
    return () => observer.disconnect()
  }, [files, wb.palette, canvasRef])
  const totals = wb.summary?.totals
  return (
    <div className="wk-panel">
      <div className="wk-panel-head">
        <span className="wk-panel-title">Deployment Activity Timeline</span>
        <span className="wk-mono wk-panel-meta">
          {wb.summaryBusy
            ? 'summarising…'
            : totals
              ? `${totals.file_count} files · ${totals.click_count} clicks · ${totals.buzz_count} buzz · ${totals.whistle_count} whistles`
              : 'no project summary'}
        </span>
      </div>
      <canvas ref={canvasRef} style={{ width: '100%', height: 128, display: 'block' }} />
      <div className="wk-export-row">
        <ToolButton onClick={() => wb.loadSummary()} disabled={wb.summaryBusy}>Refresh summary</ToolButton>
        <ToolButton onClick={() => exportCanvasPng(canvasRef?.current, 'deployment_activity_timeline', 300)}>
          Export timeline 300 DPI PNG
        </ToolButton>
        {wb.summaryCsvUrl && (
          <a className="wk-tool" href={wb.summaryCsvUrl}>Deployment activity CSV</a>
        )}
        <span className="wk-hint">Per-file clicks, buzzes, whistles and ACI/NDSI from the Python backend.</span>
      </div>
    </div>
  )
}

export function TritonWorkspace({ wb }) {
  const ltsaRef = React.useRef(null)
  const specRef = React.useRef(null)
  const timelineRef = React.useRef(null)
  return (
    <div className="wk-triton">
      <div className="wk-panel">
        <div className="wk-panel-head">
          <span className="wk-panel-title">Deployment LTSA · Triton</span>
          <span className="wk-mono wk-panel-meta">
            {wb.ltsa ? `${wb.ltsa.columns} columns · ${wb.ltsa.taveSec}s × ${wb.ltsa.dfreqHz}Hz` : 'single-file mode'}
          </span>
        </div>
        <div className="wk-controls">
          <Field label="Time span">
            <NumberField value={wb.sliceDuration} onChange={wb.setSliceDuration} min={1} max={60} step={1} suffix="s" />
          </Field>
          <Slider label="Brightness" value={wb.spec.brightness} min={-30} max={30} step={1}
            onChange={(value) => wb.setSpec({ brightness: value })}
            display={`${wb.spec.brightness > 0 ? '+' : ''}${wb.spec.brightness.toFixed(0)} dB`} />
          <Slider label="Contrast" value={wb.spec.contrast} min={0.25} max={4} step={0.05}
            onChange={(value) => wb.setSpec({ contrast: value })}
            display={`${wb.spec.contrast.toFixed(2)}×`} />
          <Field label="tave">
            <NumberField value={wb.settings.tave} onChange={(value) => wb.setSettings({ tave: value })} min={0.5} suffix="s" width={64} />
          </Field>
          <Field label="dfreq">
            <NumberField value={wb.settings.dfreq} onChange={(value) => wb.setSettings({ dfreq: value })} min={20} suffix="Hz" width={64} />
          </Field>
          <Field label="Colormap">
            <SelectField value={wb.spec.cmap} onChange={(value) => wb.setSpec({ cmap: value })} options={CMAPS} width={140} />
          </Field>
          <ToolButton onClick={wb.rebuildLtsa} disabled={wb.ltsaBusy}>
            {wb.ltsaBusy ? 'Building…' : 'Rebuild LTSA'}
          </ToolButton>
          <ToolButton onClick={() => exportCanvasPng(ltsaRef.current, 'triton_ltsa', 300)}>LTSA PNG</ToolButton>
        </div>
        <LtsaPlot
          ltsa={wb.ltsa}
          palette={wb.palette}
          viewport={{ startSec: wb.view.startSec, durationSec: wb.view.durationSec }}
          onPick={wb.pickLtsa}
          onViewportChange={(viewport) => {
            wb.pickLtsa(viewport.startSec)
            wb.setView((view) => ({ ...view, durationSec: Math.max(1, viewport.durationSec) }))
          }}
          cmap={wb.spec.cmap}
          brightness={wb.spec.brightness}
          contrast={wb.spec.contrast}
          height={230}
          canvasRef={ltsaRef}
        />
        <div className="wk-hint">Click the LTSA to lazy-load that slice. Shift-drag draws a viewport box.</div>
      </div>
      {wb.projectId && <DeploymentTimeline wb={wb} canvasRef={timelineRef} />}
      <div className="wk-triton-bottom">
        <SpectrogramPanel wb={wb} height={260} canvasRef={specRef} />
        <aside className="wk-right-dock">
          <div className="wk-panel">
            <div className="wk-panel-head"><span className="wk-panel-title">Triton control panel</span></div>
            <div className="wk-inspector-body">
              <Field label="Time window">
                <NumberField value={wb.view.startSec} onChange={(value) => wb.setView((view) => ({ ...view, startSec: value }))} min={0} step={0.5} suffix="s" />
              </Field>
              <Field label="Span">
                <NumberField value={wb.view.durationSec} onChange={(value) => wb.setView((view) => ({ ...view, durationSec: value }))} min={0.5} max={600} step={0.5} suffix="s" />
              </Field>
              <Field label="Freq max">
                <NumberField value={Math.round(wb.view.highFreq)} onChange={(value) => wb.setView((view) => ({ ...view, highFreq: value }))} min={200} suffix="Hz" width={84} />
              </Field>
              <Field label="Freq min">
                <NumberField value={Math.round(wb.view.lowFreq)} onChange={(value) => wb.setView((view) => ({ ...view, lowFreq: value }))} min={0} suffix="Hz" width={84} />
              </Field>
              <div className="wk-divider" />
              <div className="wk-label">Effort / species quick-logger</div>
              <div className="wk-logger">
                {['Delphinid', 'NBHF Porpoise', 'Sperm Whale', 'Buzz', 'Unidentified'].map((label) => (
                  <ToolButton key={label} onClick={() => wb.logSpecies(label)}>{label}</ToolButton>
                ))}
              </div>
              <div className="wk-mono wk-table-like">
                {wb.loggerEntries.length === 0 && <span className="wk-note">No effort entries yet.</span>}
                {wb.loggerEntries.map((entry) => (
                  <div key={entry.id}>
                    <span>{entry.time.toFixed(2)}s</span> <span>{entry.label}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
          <PlaybackBar wb={wb} />
          <VideoDrawer wb={wb} />
        </aside>
      </div>
    </div>
  )
}

export function PamguardWorkspace({ wb }) {
  const btRef = React.useRef(null)
  const [module, setModule] = useState('click')
  const specRef = React.useRef(null)
  return (
    <div className="wk-pamguard">
      <aside className="wk-left-dock">
        <div className="wk-panel-head">
          <span className="wk-panel-title">PAMGuard data model</span>
          <span className="wk-mono wk-panel-meta">processing chain</span>
        </div>
        <PamguardChain
          modules={PAMGUARD_MODULES.map((item) => item.id)}
          enabled={wb.moduleEnabled}
          onToggle={(id, value) => wb.setModuleEnabled({ ...wb.moduleEnabled, [id]: value })}
          onSelect={setModule}
          selected={module}
          statuses={{
            acquisition: wb.audio ? 'ok' : 'idle',
            fft: wb.tile ? 'ok' : 'idle',
            ltsa: wb.ltsa ? 'ok' : 'warn',
            click: wb.clicks.length ? 'ok' : 'warn',
            classifier: wb.clicks.length ? 'ok' : 'warn',
            whistle: wb.contours.length ? 'ok' : 'warn',
            ai: wb.training ? 'warn' : 'idle',
            store: wb.projectId ? 'ok' : 'idle',
          }}
        />
      </aside>
      <div className="wk-pamguard-main">
        <div className="wk-panel">
          <div className="wk-panel-head">
            <span className="wk-panel-title">BTDisplay · Bearing–Time</span>
            <span className="wk-mono wk-panel-meta">
              {wb.audio && wb.audio.channels.length > 1 ? 'stereo TDOA bearing' : 'mono · peak amplitude'}
            </span>
          </div>
          <div className="wk-controls">
            <Field label="Display">
              <SelectField
                value={wb.bearingMode}
                onChange={wb.setBearingMode}
                options={[
                  { value: 'tdoa', label: 'Bearing 0–180°' },
                  { value: 'amplitude', label: 'Peak amplitude' },
                ]}
                width={130}
              />
            </Field>
            <Field label="Threshold σ">
              <NumberField value={wb.settings.thresholdSigma} onChange={(value) => wb.setSettings({ thresholdSigma: value })} step={0.5} />
            </Field>
            <Field label="Min ICI">
              <NumberField value={wb.settings.minIciMs} onChange={(value) => wb.setSettings({ minIciMs: value })} step={0.5} suffix="ms" />
            </Field>
            <ToolButton onClick={() => wb.runDetectors()} disabled={wb.analysisBusy}>
              {wb.analysisBusy ? 'Running…' : 'Re-run'}
            </ToolButton>
            <Stat label="Clicks" value={wb.clicks.length} />
            <Stat label="Buzz zone" value={wb.clicks.filter((click) => click.buzz).length} tone="warn" />
            <Stat label="GPL events" value={wb.analysis?.gpl_analysis?.event_count ?? '—'} />
            <Stat label="Whistles" value={wb.analysis?.whistles_analysis?.whistle_count ?? '—'} />
          </div>
          {wb.analysisError && (
            <div className="wk-hint" style={{ color: '#b91c1c', padding: '0 6px' }}>
              Backend detector error: {wb.analysisError}
            </div>
          )}
          <div className="wk-export-row">
            {wb.analysisExportUrl('raven') && (
              <a className="wk-tool" href={wb.analysisExportUrl('raven')}>Raven .txt + manifest</a>
            )}
            {wb.analysisExportUrl('textgrid') && (
              <a className="wk-tool" href={wb.analysisExportUrl('textgrid')}>Praat .TextGrid + manifest</a>
            )}
            {wb.analysisExportUrl('clicks.csv') && (
              <a className="wk-tool" href={wb.analysisExportUrl('clicks.csv')}>Clicks CSV + manifest</a>
            )}
          </div>
          <BTDisplay
            clicks={wb.clicks}
            palette={wb.palette}
            durationSec={wb.audio?.durationSec || wb.view.durationSec}
            bearingMode={wb.bearingMode}
            selectedClick={wb.selectedClick}
            onSelectClick={wb.selectClick}
            playhead={wb.playhead}
            height={230}
            canvasRef={btRef}
          />
          <div className="wk-export-row">
            <ToolButton onClick={() => exportCanvasPng(btRef.current, 'pamguard_bt_display', 300)}>Export BTDisplay 300 DPI</ToolButton>
          </div>
        </div>
        <SpectrogramPanel wb={wb} height={270} canvasRef={specRef} />
      </div>
      <aside className="wk-right-dock">
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Zoomed click inspector</span></div>
          {wb.selectedClick ? (
            <div className="wk-inspector-body">
              <div className="wk-stats-grid">
                <Stat label="Time" value={wb.selectedClick.timeSec.toFixed(4)} unit="s" />
                <Stat label="Peak freq" value={(wb.selectedClick.peakFreqHz / 1000).toFixed(1)} unit="kHz" />
                <Stat label="Band" value={wb.selectedClick.band} />
                <Stat label="ICI" value={wb.selectedClick.iciMs != null ? wb.selectedClick.iciMs.toFixed(1) : '—'} unit="ms" />
                <Stat label="Bearing" value={wb.selectedClick.bearingDeg != null ? wb.selectedClick.bearingDeg.toFixed(0) : '—'} unit="deg" />
              </div>
              <ClickWaveform samples={wb.samples} sampleRate={wb.audio?.sampleRate || 1} click={wb.selectedClick} palette={wb.palette} />
              <ClickSpectrum click={wb.selectedClick} palette={wb.palette} sampleRate={wb.audio?.sampleRate || 1} />
            </div>
          ) : (
            <p className="wk-note">Click a detection on the BTDisplay to inspect its waveform and spectrum.</p>
          )}
        </div>
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">ICI histogram</span></div>
          <IciHistogram clicks={wb.clicks} palette={wb.palette} />
        </div>
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Module parameters</span></div>
          <ModuleInspector
            module={module}
            settings={{
              ...wb.settings,
              sampleRate: wb.audio?.sampleRate,
              channelOptions: (wb.audio?.channels || []).map((_, index) => ({
                value: String(index), label: `Channel ${index + 1}`,
              })).concat([{ value: 'mix', label: 'Mix' }]),
            }}
            onChange={wb.setSettings}
          />
        </div>
        <PlaybackBar wb={wb} />
        <VideoDrawer wb={wb} />
      </aside>
    </div>
  )
}

export function AiForensicsWorkspace({ wb }) {
  const specRef = React.useRef(null)
  const matrixRef = React.useRef(null)
  const [queueFilter, setQueueFilter] = useState('pending')
  const queue = useMemo(() => {
    const ordered = [...wb.annotations].sort((a, b) => (a.confidence ?? 0) - (b.confidence ?? 0))
    if (queueFilter === 'all') return ordered
    return ordered.filter((item) => (item.verified_status || 'pending') === queueFilter)
  }, [wb.annotations, queueFilter])
  const labels = useMemo(() => wb.training?.metrics?.labels || [], [wb.training])
  return (
    <div className="wk-ai">
      <div className="wk-ai-main">
        <SpectrogramPanel wb={wb} height={300} canvasRef={specRef} />
        <div className="wk-panel">
          <div className="wk-panel-head">
            <span className="wk-panel-title">APLOSE active learning review queue</span>
            <span className="wk-mono wk-panel-meta">lowest confidence first</span>
          </div>
          <div className="wk-controls">
            <SelectField value={queueFilter} onChange={setQueueFilter} width={120} options={[
              { value: 'pending', label: 'Pending' },
              { value: 'accepted', label: 'Accepted' },
              { value: 'rejected', label: 'Rejected' },
              { value: 'relabeled', label: 'Relabeled' },
              { value: 'all', label: 'All' },
            ]} />
            <span className="wk-hint">{queue.length} items</span>
          </div>
          <div className="wk-queue">
            {queue.length === 0 && <p className="wk-note">No annotations yet. Open a deployment project and create selections.</p>}
            {queue.map((item) => (
              <div key={item.id} className="wk-queue-row">
                <span className="wk-mono">{item.start_sec?.toFixed(2)}s</span>
                <span className="wk-mono">{(item.min_hz / 1000).toFixed(1)}–{(item.max_hz / 1000).toFixed(1)} kHz</span>
                <span className="wk-queue-label">{item.label}</span>
                <span className="wk-mono">{item.confidence != null ? item.confidence.toFixed(2) : '—'}</span>
                <button type="button" onClick={() => wb.setAnnotationStatus(item, 'accepted')}>A</button>
                <button type="button" onClick={() => wb.setAnnotationStatus(item, 'rejected')}>R</button>
                <button type="button" onClick={() => wb.focusAnnotation(item)}>Go</button>
              </div>
            ))}
          </div>
        </div>
      </div>
      <aside className="wk-right-dock">
        <div className="wk-panel">
                <div className="wk-panel-head">
          <span className="wk-panel-title">Praat forensics · Python</span>
          <button type="button" className="wk-tool" onClick={wb.runForensics} disabled={wb.forensicsBusy}>
            {wb.forensicsBusy ? 'Running…' : 'Run on selection'}
          </button>
        </div>
          {wb.forensics ? (
            <div className="wk-inspector-body">
              <div className="wk-stats-grid">
                <Stat label="F0" value={wb.forensics.f0 ? wb.forensics.f0.toFixed(1) : '—'} unit="Hz" />
                <Stat label="Jitter" value={wb.forensics.jitterPct?.toFixed(2) ?? '—'} unit="%" />
                <Stat label="Shimmer" value={wb.forensics.shimmerPct?.toFixed(2) ?? '—'} unit="%" />
                <Stat label="HNR" value={wb.forensics.hnrDb?.toFixed(1) ?? '—'} unit="dB" />
                <Stat label="F1" value={wb.forensics.formants[0]?.toFixed(0) ?? '—'} unit="Hz" />
                <Stat label="F2" value={wb.forensics.formants[1]?.toFixed(0) ?? '—'} unit="Hz" />
                <Stat label="F3" value={wb.forensics.formants[2]?.toFixed(0) ?? '—'} unit="Hz" />
                <Stat label="Voiced" value={wb.forensics.voicedFrames?.toFixed?.(1) ?? wb.forensics.voicedFrames ?? '—'} unit="%" />
              </div>
              <span className="wk-hint">Measured by parselmouth. Exported TextGrid comes from the same Python job.</span>
              {wb.forensicsJobId && (
                <a className="wk-tool" href={`/api/project-analyses/${wb.forensicsJobId}/textgrid`}>Export Praat .TextGrid + manifest</a>
              )}
            </div>
          ) : <p className="wk-note">Run forensics on the active selection to measure F0, jitter, shimmer, HNR and F1–F3.</p>}
        </div>
        <div className="wk-panel">
          <div className="wk-panel-head">
            <span className="wk-panel-title">Acoustic diversity indices</span>
            <button type="button" className="wk-tool" onClick={wb.runIndices} disabled={wb.indicesBusy}>
              {wb.indicesBusy ? 'Computing…' : 'Run 60 s'}
            </button>
          </div>
          {wb.indices ? (
            <div className="wk-stats-grid">
              <Stat label="ACI" value={wb.indices.aci?.toFixed(3)} />
              <Stat label="ADI" value={wb.indices.adi?.toFixed(3)} />
              <Stat label="AEI" value={wb.indices.aei?.toFixed(3)} />
              <Stat label="BIO" value={wb.indices.bio?.toFixed(0)} />
              <Stat label="NDSI" value={wb.indices.ndsi?.toFixed(3)} tone={wb.indices.ndsi > 0 ? 'ok' : 'warn'} />
              <Stat label="Band" value={`${(wb.indices.band_hz?.[0] / 1000).toFixed(1)}–${(wb.indices.band_hz?.[1] / 1000).toFixed(1)}`} unit="kHz" />
            </div>
          ) : (
            <p className="wk-note">ACI, ADI, AEI, BIO and NDSI from the Python backend (SciPy STFT).</p>
          )}
        </div>
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">AI Studio</span></div>
          <div className="wk-inspector-body">
            <Field label="Backbone">
              <SelectField value={wb.settings.backbone} onChange={(value) => wb.setSettings({ backbone: value })} options={[
                { value: 'resnet18', label: 'ResNet-18' },
                { value: 'convnext_tiny', label: 'ConvNeXt-Tiny' },
                { value: 'efficientnet_b0', label: 'EfficientNet-B0' },
                { value: 'mobilenet_v3', label: 'MobileNetV3' },
                { value: 'resnet50', label: 'ResNet-50' },
              ]} width={132} />
            </Field>
            <Field label="Seed">
              <NumberField value={wb.settings.seed} onChange={(value) => wb.setSettings({ seed: value })} />
            </Field>
            <Field label="Mode">
              <SelectField value={wb.settings.retrainMode} onChange={(value) => wb.setSettings({ retrainMode: value })} options={[
                { value: 'probe', label: 'Few-shot probe' },
                { value: 'cnn', label: 'Torch CNN' },
              ]} width={116} />
            </Field>
            <Field label="Epochs">
              <NumberField value={wb.settings.epochs} onChange={(value) => wb.setSettings({ epochs: value })} min={1} max={50} />
            </Field>
            <ToolButton variant="primary" onClick={wb.retrain} disabled={wb.trainingBusy || !wb.projectId}>
              {wb.trainingBusy ? 'Training…' : '1-Click Active Learning Retrain'}
            </ToolButton>
            {!wb.projectId && <span className="wk-hint">Open a deployment project to retrain on verified selections.</span>}
            {wb.training?.metrics && (
              <>
                <div className="wk-stats-grid">
                  <Stat label="Macro-F1" value={wb.training.metrics.macro_f1?.toFixed(3)} />
                  <Stat label="PR-AUC" value={wb.training.metrics.pr_auc != null ? wb.training.metrics.pr_auc.toFixed(3) : '—'} />
                  <Stat label="Accuracy" value={wb.training.metrics.accuracy != null ? wb.training.metrics.accuracy.toFixed(3) : '—'} />
                  <Stat label="Round" value={wb.training.round} />
                  <Stat label="Backend" value={wb.training.metrics.backend || '—'} />
                </div>
                <ConfusionMatrix matrix={wb.training.metrics.confusion_matrix} labels={labels} palette={wb.palette} canvasRef={matrixRef} />
                <ToolButton onClick={() => exportCanvasPng(matrixRef.current, 'confusion_matrix', 300)}>Export matrix 300 DPI</ToolButton>
                <div className="wk-mono wk-table-like">
                  {wb.training.history?.map((run) => (
                    <div key={run.id}>
                      <span>#{run.id.slice(0, 4)}</span> <span>{run.architecture}</span>{' '}
                      <span>F1 {run.metrics?.macro_f1?.toFixed(3) ?? '—'}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
          </div>
        </div>
        <PlaybackBar wb={wb} />
        <VideoDrawer wb={wb} />
      </aside>
    </div>
  )
}

export function FullStudioWorkspace({ wb }) {
  const specRef = React.useRef(null)
  const [panes, setPanes] = useState({ ltsa: true, waveform: true, bt: true, table: true })
  return (
    <div className="wk-full">
      <div className="wk-controls">
        {Object.keys(panes).map((key) => (
          <Toggle key={key} label={key.toUpperCase()} checked={panes[key]}
            onChange={(value) => setPanes((current) => ({ ...current, [key]: value }))} />
        ))}
        <ToolButton onClick={() => exportCanvasPng(specRef.current, 'full_studio', 300)}>Export 300 DPI PNG</ToolButton>
      </div>
      <div className="wk-full-grid">
        {panes.ltsa && (
          <div className="wk-panel">
            <div className="wk-panel-head"><span className="wk-panel-title">LTSA</span></div>
            <LtsaPlot ltsa={wb.ltsa} palette={wb.palette}
              viewport={{ startSec: wb.view.startSec, durationSec: wb.view.durationSec }}
              onPick={wb.pickLtsa} height={160} />
          </div>
        )}
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Inspector</span></div>
          <SelectionSummary wb={wb} />
          <PlaybackBar wb={wb} />
          <VideoDrawer wb={wb} />
        </div>
        {panes.waveform && (
          <div className="wk-panel">
            <div className="wk-panel-head"><span className="wk-panel-title">Waveform</span></div>
            <WaveformPlot samples={wb.samples} sampleRate={wb.audio?.sampleRate || 1}
              view={wb.view} palette={wb.palette} playhead={wb.playhead} onSeek={wb.seekTo} height={130} />
          </div>
        )}
        {panes.bt && (
          <div className="wk-panel">
            <div className="wk-panel-head"><span className="wk-panel-title">BTDisplay</span></div>
            <BTDisplay clicks={wb.clicks} palette={wb.palette}
              durationSec={wb.audio?.durationSec || wb.view.durationSec}
              bearingMode={wb.bearingMode} selectedClick={wb.selectedClick}
              onSelectClick={wb.selectClick} height={160} />
          </div>
        )}
      </div>
      <SpectrogramPanel wb={wb} height={280} canvasRef={specRef} />
      {panes.table && (
        <div className="wk-panel">
          <div className="wk-panel-head"><span className="wk-panel-title">Selection table</span></div>
          <SelectionTable selections={wb.selections} activeIndex={wb.activeSelection}
            onFocus={wb.focusSelection} onPlay={wb.playSelection} onLabel={wb.relabelSelection}
            onStatus={wb.setSelectionStatus} onDelete={wb.removeSelection} projectMode={Boolean(wb.projectId)} />
        </div>
      )}
    </div>
  )
}

export function VideoDrawer({ wb }) {
  const [open, setOpen] = useState(false)
  const video = wb.video
  return (
    <div className={`wk-video ${open ? 'is-open' : ''}`}>
      <button type="button" className="wk-video-toggle" onClick={() => setOpen((value) => !value)}>
        {open ? '▾' : '▸'} Optional Multimodal Video Sync {video.url ? '· attached' : ''}
      </button>
      {open && (
        <div className="wk-video-body">
          {!wb.projectId && (
            <p className="wk-note">Open a deployment project to attach a video file with a time offset.</p>
          )}
          {wb.projectId && (
            <>
              <Field label="Video file">
                <input type="file" accept="video/*" className="wk-input"
                  onChange={(event) => wb.attachVideo(event.target.files?.[0])} />
              </Field>
              <Field label="Offset">
                <NumberField value={wb.videoOffset} onChange={wb.setVideoOffset} step={0.1} suffix="s" />
              </Field>
              {video.url && (
                <video
                  ref={wb.videoRef}
                  src={video.url}
                  controls
                  muted
                  style={{ width: '100%', borderRadius: 4, border: '1px solid var(--wk-border)' }}
                />
              )}
              {video.tracks?.length > 0 && (
                <div className="wk-mono wk-table-like">
                  {video.tracks.slice(0, 8).map((track) => (
                    <div key={track.id ?? `${track.t}-${track.frame}`}>
                      <span>{track.t?.toFixed(2)}s</span> <span>{track.label}</span>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}
