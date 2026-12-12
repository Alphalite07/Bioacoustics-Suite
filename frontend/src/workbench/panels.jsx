import React, { useMemo, useState } from 'react'

export function Field({ label, children, hint }) {
  return (
    <label className="wk-field">
      <span className="wk-field-label">{label}</span>
      {children}
      {hint && <span className="wk-hint">{hint}</span>}
    </label>
  )
}

export function NumberField({ value, onChange, min, max, step = 1, suffix, width = 76 }) {
  return (
    <span className="wk-number">
      <input
        type="number"
        className="wk-input wk-mono"
        style={{ width }}
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(event) => {
          const next = Number(event.target.value)
          if (Number.isFinite(next)) onChange(Math.min(max ?? Infinity, Math.max(min ?? -Infinity, next)))
        }}
      />
      {suffix && <span className="wk-suffix">{suffix}</span>}
    </span>
  )
}

export function SelectField({ value, onChange, options, width = 96 }) {
  return (
    <select
      className="wk-input wk-mono"
      style={{ width }}
      value={value}
      onChange={(event) => onChange(event.target.value)}
    >
      {options.map((option) => {
        const item = typeof option === 'string' ? { value: option, label: option } : option
        return <option key={item.value} value={item.value}>{item.label}</option>
      })}
    </select>
  )
}

export function Slider({ label, value, onChange, min = 0, max = 1, step = 0.01, display }) {
  return (
    <label className="wk-slider">
      <span className="wk-field-label">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      <span className="wk-mono wk-value">{display ?? value.toFixed(2)}</span>
    </label>
  )
}

export function Toggle({ checked, onChange, label }) {
  return (
    <label className="wk-toggle">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span>{label}</span>
    </label>
  )
}

export function ToolButton({ children, active, onClick, title, disabled, variant = 'default' }) {
  return (
    <button
      type="button"
      className={`wk-tool ${active ? 'is-active' : ''} ${variant === 'primary' ? 'is-primary' : ''}`}
      onClick={onClick}
      title={title}
      disabled={disabled}
    >
      {children}
    </button>
  )
}

const COLUMNS = [
  { key: 'selection', label: 'Selection', width: 62, editable: false },
  { key: 'view', label: 'View', width: 52, editable: false },
  { key: 'channel', label: 'Ch', width: 34, editable: false },
  { key: 'beginTime', label: 'Begin Time (s)', width: 96, digits: 3, editable: false },
  { key: 'endTime', label: 'End Time (s)', width: 92, digits: 3, editable: false },
  { key: 'lowFreq', label: 'Low Freq (Hz)', width: 88, digits: 0, editable: false },
  { key: 'highFreq', label: 'High Freq (Hz)', width: 90, digits: 0, editable: false },
  { key: 'deltaTime', label: 'Delta Time (s)', width: 92, digits: 3 },
  { key: 'deltaFreq', label: 'Delta Freq (Hz)', width: 96, digits: 0 },
  { key: 'peakFreq', label: 'Peak Freq (Hz)', width: 92, digits: 0 },
  { key: 'peakPower', label: 'Peak Power (dB)', width: 98, digits: 1 },
  { key: 'snr', label: 'SNR (dB)', width: 74, digits: 1 },
  { key: 'label', label: 'Label', width: 116, editable: true },
  { key: 'confidence', label: 'Confidence', width: 86, digits: 2 },
  { key: 'status', label: 'Status (APLOSE)', width: 116 },
]

export function SelectionTable({
  selections, activeIndex, onFocus, onPlay, onLabel, onStatus, onDelete, projectMode,
}) {
  const [sort, setSort] = useState({ key: null, direction: 1 })
  const rows = useMemo(() => {
    const indexed = selections.map((selection, index) => ({ ...selection, index }))
    if (!sort.key) return indexed
    return [...indexed].sort((a, b) => {
      const left = a[sort.key] ?? 0
      const right = b[sort.key] ?? 0
      if (typeof left === 'string' || typeof right === 'string') {
        return String(left).localeCompare(String(right)) * sort.direction
      }
      return (left - right) * sort.direction
    })
  }, [selections, sort])

  let totalDelta = 0
  return (
    <div className="wk-table-wrap">
      <table className="wk-table">
        <thead>
          <tr>
            {COLUMNS.map((column) => (
              <th
                key={column.key}
                style={{ minWidth: column.width }}
                onClick={() => column.key !== 'selection' && setSort((current) => ({
                  key: column.key,
                  direction: current.key === column.key ? -current.direction : 1,
                }))}
              >
                {column.label}
                {sort.key === column.key ? (sort.direction > 0 ? ' ▲' : ' ▼') : ''}
              </th>
            ))}
            <th style={{ minWidth: 44 }}>Act</th>
          </tr>
        </thead>
        <tbody>
          {rows.length === 0 && (
            <tr>
              <td colSpan={COLUMNS.length + 1} className="wk-empty">
                Drag on the spectrogram to create a Raven selection box.
              </td>
            </tr>
          )}
          {rows.map((selection) => {
            totalDelta += selection.deltaTime ?? 0
            return (
              <tr
                key={selection.id ?? selection.index}
                className={selection.index === activeIndex ? 'is-active' : ''}
                onClick={() => onFocus?.(selection.index)}
                onDoubleClick={() => onPlay?.(selection.index)}
              >
                {COLUMNS.map((column) => {
                  if (column.key === 'selection') {
                    return <td key={column.key} className="wk-mono">#{selection.index + 1}</td>
                  }
                  if (column.key === 'status') {
                    const status = selection.status || 'pending'
                    return (
                      <td key={column.key} className="wk-mono">
                        <span className={`wk-status is-${status}`}>{status}</span>
                      </td>
                    )
                  }
                  if (column.key === 'label') {
                    return (
                      <td key={column.key}>
                        <input
                          className="wk-cell-input"
                          value={selection.label ?? ''}
                          onClick={(event) => event.stopPropagation()}
                          onChange={(event) => onLabel?.(selection.index, event.target.value)}
                        />
                      </td>
                    )
                  }
                  if (column.key === 'confidence') {
                    const confidence = selection.confidence
                    return (
                      <td key={column.key} className="wk-mono">
                        {confidence == null ? '—' : confidence.toFixed(column.digits)}
                      </td>
                    )
                  }
                  const value = selection[column.key]
                  const digits = column.digits ?? 0
                  return (
                    <td key={column.key} className="wk-mono">
                      {typeof value === 'number' ? value.toFixed(digits) : (value ?? '—')}
                    </td>
                  )
                })}
                <td>
                  <div className="wk-row-actions">
                    {projectMode && (
                      <>
                        <button type="button" title="Accept (A)" onClick={(event) => { event.stopPropagation(); onStatus?.(selection.index, 'accepted') }}>✓</button>
                        <button type="button" title="Reject (R)" onClick={(event) => { event.stopPropagation(); onStatus?.(selection.index, 'rejected') }}>✕</button>
                      </>
                    )}
                    <button type="button" title="Play selection (Space)" onClick={(event) => { event.stopPropagation(); onPlay?.(selection.index) }}>▷</button>
                    <button type="button" title="Delete selection" onClick={(event) => { event.stopPropagation(); onDelete?.(selection.index) }}>⌫</button>
                  </div>
                </td>
              </tr>
            )
          })}
        </tbody>
        <tfoot>
          <tr>
            <td colSpan={COLUMNS.length} className="wk-mono">
              {selections.length} selections · total delta time {totalDelta.toFixed(3)} s
            </td>
            <td />
          </tr>
        </tfoot>
      </table>
    </div>
  )
}

export const HYDROPHONE_PRESETS = [
  { id: 'uncalibrated', label: 'Uncalibrated (0 dB)', sensitivity: 0 },
  { id: 'soundtrap', label: 'SoundTrap ST300/ST600 (-176 dB)', sensitivity: -176 },
  { id: 'harp', label: 'HARP (-168 dB)', sensitivity: -168 },
  { id: 'c57', label: 'C57 Hydrophone (-165 dB)', sensitivity: -165 },
  { id: 'custom', label: 'Custom', sensitivity: null },
]

export function HydrophonePresetField({ value, onChange }) {
  const match = HYDROPHONE_PRESETS.find((preset) => preset.sensitivity !== null && preset.sensitivity === value)
  const selected = match ? match.id : 'custom'
  return (
    <span className="wk-inline wk-inline-stacked">
      <SelectField
        value={selected}
        onChange={(id) => {
          const preset = HYDROPHONE_PRESETS.find((item) => item.id === id)
          if (preset && preset.sensitivity !== null) onChange(preset.sensitivity)
        }}
        options={HYDROPHONE_PRESETS.map((preset) => ({ value: preset.id, label: preset.label }))}
        width="100%"
      />
      <NumberField value={value} onChange={onChange} suffix="dB re 1 µPa" width={58} />
    </span>
  )
}

export const PAMGUARD_MODULES = [
  { id: 'acquisition', label: 'Sound Acquisition / Deployment', detail: '96–500 kHz native stream, hydrophone calibration', params: ['sampleRate', 'sensitivity', 'channels'] },
  { id: 'fft', label: 'FFT & Conditioning (HPF / Noise Sub)', detail: 'Hann window, DC removal, spectral subtraction', params: ['fftSize', 'highpassHz', 'noiseSub'] },
  { id: 'ltsa', label: 'LTSA Engine', detail: 'Triton tave / dfreq long-term spectral average', params: ['tave', 'dfreq'] },
  { id: 'click', label: 'Click Detector (TKEO)', detail: 'Energy-ratio transient detector with adaptive MAD threshold', params: ['thresholdSigma', 'minIciMs'] },
  { id: 'classifier', label: 'Click Classifier (Delphinid / NBHF / Sperm)', detail: 'Peak-frequency band assignment', params: ['delphinidHz', 'nbhfHz', 'spermHz'] },
  { id: 'whistle', label: 'Whistle & Moan + DTW', detail: 'Ridge contour tracking in the whistle band', params: ['whistleMinHz', 'whistleMaxHz'] },
  { id: 'gpl', label: 'GPL Energy Detector', detail: 'Generalised power-law low-frequency detector', params: ['gplNu', 'windowSec'] },
  { id: 'praat', label: 'Praat Forensics', detail: 'F0, jitter, shimmer, HNR, formants F1–F3', params: ['minPitch', 'maxPitch'] },
  { id: 'ai', label: 'PyTorch / Few-Shot AI', detail: 'CNN + frozen-embedding linear probe', params: ['backbone', 'seed'] },
  { id: 'store', label: 'SQLite & Exports', detail: 'Annotations, model runs and run manifests', params: ['database', 'manifest'] },
]

export function PamguardChain({ modules, enabled, onToggle, onSelect, selected, statuses }) {
  return (
    <div className="wk-chain">
      {PAMGUARD_MODULES.map((module, index) => {
        const status = statuses?.[module.id] || (modules.includes(module.id) ? 'ok' : 'idle')
        return (
          <div key={module.id} className={`wk-chain-item ${selected === module.id ? 'is-selected' : ''}`}>
            <button
              type="button"
              className="wk-chain-main"
              onClick={() => onSelect(module.id)}
              title={module.detail}
            >
              <span className={`wk-led is-${status}`} />
              <span className="wk-chain-index wk-mono">{String(index + 1).padStart(2, '0')}</span>
              <span className="wk-chain-label">{module.label}</span>
            </button>
            <input
              type="checkbox"
              checked={enabled[module.id] !== false}
              onChange={(event) => onToggle(module.id, event.target.checked)}
              onMouseDown={(event) => event.stopPropagation()}
              aria-label={`Enable ${module.label}`}
            />
          </div>
        )
      })}
      <div className="wk-chain-flow wk-mono">→ SQLite annotations → APLOSE review → export</div>
    </div>
  )
}

export function ModuleInspector({ module, settings, onChange }) {
  if (!module) {
    return <p className="wk-note">Select a module in the PAMGuard chain to edit its parameters.</p>
  }
  const controls = {
    acquisition: (
      <>
        <Field label="Sample rate" hint="Native rate is never resampled">
          <span className="wk-mono wk-readout">{settings.sampleRate ? `${(settings.sampleRate / 1000).toFixed(3)} kHz` : '—'}</span>
        </Field>
        <Field label="Hydrophone sensitivity">
          <HydrophonePresetField
            value={settings.sensitivity}
            onChange={(value) => onChange({ sensitivity: value })}
          />
        </Field>
        <Field label="Channel">
          <SelectField value={settingChannel(settings)} onChange={(value) => onChange({ channelMode: value })} options={settings.channelOptions} />
        </Field>
      </>
    ),
    fft: (
      <>
        <Field label="FFT size">
          <SelectField value={String(settings.fftSize)} onChange={(value) => onChange({ fftSize: Number(value) })} options={['256', '512', '1024', '2048', '4096']} />
        </Field>
        <Field label="Window">
          <SelectField value={settings.window} onChange={(value) => onChange({ window: value })} options={['hann', 'hamming', 'blackman']} />
        </Field>
        <Field label="Overlap">
          <SelectField value={String(settings.overlap)} onChange={(value) => onChange({ overlap: Number(value) })} options={['50', '75', '90']} width={70} />
        </Field>
        <Field label="High-pass">
          <NumberField value={settings.highpassHz} onChange={(value) => onChange({ highpassHz: value })} suffix="Hz" />
        </Field>
      </>
    ),
    ltsa: (
      <>
        <Field label="Time average (tave)">
          <NumberField value={settings.tave} onChange={(value) => onChange({ tave: value })} min={0.5} suffix="s" />
        </Field>
        <Field label="Frequency bin (dfreq)">
          <NumberField value={settings.dfreq} onChange={(value) => onChange({ dfreq: value })} min={20} suffix="Hz" />
        </Field>
      </>
    ),
    click: (
      <>
        <Field label="Threshold">
          <NumberField value={settings.thresholdSigma} onChange={(value) => onChange({ thresholdSigma: value })} step={0.5} suffix="σ" />
        </Field>
        <Field label="Minimum ICI">
          <NumberField value={settings.minIciMs} onChange={(value) => onChange({ minIciMs: value })} step={0.5} suffix="ms" />
        </Field>
        <Field label="Buzz cut-off">
          <NumberField value={12} onChange={() => {}} suffix="ms" />
        </Field>
      </>
    ),
    classifier: (
      <ul className="wk-list wk-mono">
        <li>Delphinid 20–80 kHz</li>
        <li>NBHF Porpoise &gt; 100 kHz</li>
        <li>Sperm Whale &lt; 15 kHz</li>
        <li>Buzz · ICI ≤ 12 ms</li>
      </ul>
    ),
    whistle: (
      <>
        <Field label="Whistle min">
          <NumberField value={settings.whistleMinHz} onChange={(value) => onChange({ whistleMinHz: value })} suffix="Hz" width={84} />
        </Field>
        <Field label="Whistle max">
          <NumberField value={settings.whistleMaxHz} onChange={(value) => onChange({ whistleMaxHz: value })} suffix="Hz" width={84} />
        </Field>
      </>
    ),
    gpl: (
      <Field label="Power-law exponent ν">
        <NumberField value={settings.gplNu} onChange={(value) => onChange({ gplNu: value })} step={0.1} />
      </Field>
    ),
    praat: (
      <>
        <Field label="Pitch floor">
          <NumberField value={settings.minPitch} onChange={(value) => onChange({ minPitch: value })} suffix="Hz" />
        </Field>
        <Field label="Pitch ceiling">
          <NumberField value={settings.maxPitch} onChange={(value) => onChange({ maxPitch: value })} suffix="Hz" />
        </Field>
      </>
    ),
    ai: (
      <>
        <Field label="Backbone">
          <SelectField value={settings.backbone} onChange={(value) => onChange({ backbone: value })} options={[
            { value: 'resnet18', label: 'ResNet-18' },
            { value: 'convnext_tiny', label: 'ConvNeXt-Tiny' },
            { value: 'efficientnet_b0', label: 'EfficientNet-B0' },
            { value: 'mobilenet_v3', label: 'MobileNetV3' },
            { value: 'resnet50', label: 'ResNet-50' },
          ]} width={130} />
        </Field>
        <Field label="Random seed">
          <NumberField value={settings.seed} onChange={(value) => onChange({ seed: value })} />
        </Field>
      </>
    ),
    store: (
      <p className="wk-note">
        Every export writes a <code>run_manifest.json</code> with the git commit, audio SHA-256,
        native sample rate, DSP parameters and UTC timestamp.
      </p>
    ),
  }
  return (
    <div className="wk-inspector-body">
      <div className="wk-module-title">{module}</div>
      {controls[module] || <p className="wk-note">No editable parameters.</p>}
    </div>
  )
}

function settingChannel(settings) {
  return settings.channelMode
}

export function Stat({ label, value, unit, tone }) {
  return (
    <div className="wk-stat">
      <span className="wk-stat-label">{label}</span>
      <span className={`wk-stat-value wk-mono ${tone ? `is-${tone}` : ''}`}>{value}</span>
      {unit && <span className="wk-stat-unit">{unit}</span>}
    </div>
  )
}
