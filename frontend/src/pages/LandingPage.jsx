import React, { useState } from 'react'
import { PROJECT_BIBTEX, PROJECT_DOI, PROJECT_DOI_URL, PROJECT_ORCID, PROJECT_VERSION } from '../workbench/citations'

const BASE_URL = import.meta.env.BASE_URL || '/'

const PRESET_SHOWCASE = [
  {
    id: 'raven',
    title: 'Raven Pro',
    subtitle: 'Synchronized waveform, 60 fps Canvas 2D spectrogram, power spectrum slice & selection table',
    image: `${BASE_URL}images/workbench_raven_pro.png`,
    alt: 'Bioacoustics Suite v1.0 Raven Pro workbench with 96 kHz spectrogram and selection table',
  },
  {
    id: 'triton',
    title: 'Triton LTSA',
    subtitle: 'Constant-memory multi-hour LTSA pick-and-zoom, transfer function calibration & deployment timeline',
    image: `${BASE_URL}images/workbench_triton.png`,
    alt: 'Bioacoustics Suite v1.0 Triton LTSA pick-and-zoom workspace',
  },
  {
    id: 'pamguard',
    title: 'PAMGuard',
    subtitle: 'Modular chain, TKEO clicks by band, feeding buzz ICI (<= 12 ms), whistle contours & [-90°, +90°] BTDisplay',
    image: `${BASE_URL}images/workbench_pamguard.png`,
    alt: 'Bioacoustics Suite v1.0 PAMGuard module chain, BTDisplay and click inspector',
  },
  {
    id: 'ai',
    title: 'AI & Forensics',
    subtitle: 'OSmOSE APLOSE uncertainty-first review, Praat voice physics (F0, Jitter, Shimmer, HNR, F1-F3) & indices',
    image: `${BASE_URL}images/workbench_ai_forensics.png`,
    alt: 'Bioacoustics Suite v1.0 AI and Forensics workspace with Praat metrics and acoustic indices',
  },
]

const VALIDATION_ROWS = [
  { check: 'Hydrophone SPL calibration', caseLabel: '0.01 / 0.1 / 1 Pa RMS (-165 dBV)', expected: '80 / 100 / 120 dB', measured: '80.000 / 100.000 / 120.000 dB', error: '0.0000 dB', tolerance: '±0.050 dB' },
  { check: 'Ultrasonic Nyquist integrity', caseLabel: '40 kHz @ 96 kHz & 85 kHz @ 192 kHz', expected: '40000 / 85000 Hz', measured: '40000.155 / 84999.675 Hz', error: '≤ 0.325 Hz', tolerance: '±50.000 Hz' },
  { check: 'Stereo TDOA bearing (GCC-PHAT)', caseLabel: '30°, 60°, 90°, 135° (45° equiv.)', expected: '30°, 60°, 90°, 45°', measured: '30.00°, 61.04°, 90.00°, 45.95°', error: '≤ 1.040°', tolerance: '±2.000°' },
  { check: 'Click timing & feeding buzz ICI', caseLabel: '50 ms search train / 6 ms buzz', expected: '50.000 / 6.000 ms', measured: '49.990 / 5.990 ms', error: '-0.010 ms', tolerance: '±1.000 ms' },
  { check: 'Praat harmonic ground truth', caseLabel: '250 Hz 10-harmonic series (44.1 kHz)', expected: '250.000 Hz', measured: '250.000 Hz', error: '0.0000 Hz', tolerance: '±1.000 Hz' },
  { check: 'Deployment throughput & memory', caseLabel: '6 × 30 s @ 96 kHz (180 s audio)', expected: '6 files, 180 s', measured: '37.55× RTF · 122.44 MB peak', error: '1452 clicks', tolerance: 'Audited' },
]

const SANCTSOUND_ROWS = [
  { file: 'sanctsound_hi01_01_20181115T000002Z.flac', rate: '96.0 kHz', clicks: '18', whistles: '1', gpl: '3', adi: '0.741', ndsi: '-0.617' },
  { file: 'sanctsound_hi01_01_20181115T003002Z.flac', rate: '96.0 kHz', clicks: '22', whistles: '1', gpl: '13', adi: '0.741', ndsi: '-0.618' },
  { file: 'sanctsound_pm01_01_200331103927.flac', rate: '48.0 kHz', clicks: '36', whistles: '119', gpl: '22', adi: '0.710', ndsi: '-0.813' },
  { file: 'sanctsound_pm01_01_200331110927.flac', rate: '48.0 kHz', clicks: '38', whistles: '121', gpl: '23', adi: '0.728', ndsi: '-0.805' },
]

export default function LandingPage({ onLaunchWorkbench }) {
  const [copied, setCopied] = useState(false)

  const handleCopyBibtex = async () => {
    try {
      await navigator.clipboard.writeText(PROJECT_BIBTEX)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className="lp-root">
      <header className="lp-nav">
        <div className="lp-container lp-nav-inner">
          <div className="lp-brand">
            <span className="lp-brand-mark">BS</span>
            <span className="lp-brand-title">Bioacoustics Suite</span>
            <span className="lp-version">{PROJECT_VERSION}</span>
          </div>
          <nav className="lp-nav-links" aria-label="Primary navigation">
            <a href="#presets">Workbench</a>
            <a href="#validation">Scientific Proof</a>
            <a href="#citation">Cite</a>
            <a href="https://github.com/Alphalite07/Bioacoustics-Suite" target="_blank" rel="noreferrer">GitHub</a>
            <button type="button" className="lp-btn lp-btn-primary lp-btn-sm" onClick={() => onLaunchWorkbench('raven')}>
              Launch Live Demo
            </button>
          </nav>
        </div>
      </header>

      <main>
        <section className="lp-hero">
          <div className="lp-container lp-hero-grid">
            <div className="lp-hero-copy">
              <div className="lp-eyebrow">Passive Acoustic Monitoring · Native 96–500 kHz · MIT License</div>
              <h1 className="lp-h1">Bioacoustics Suite <span>{PROJECT_VERSION}</span></h1>
              <p className="lp-lead">
                A local, MATLAB-free scientific workbench uniting Raven Pro selection tables,
                Triton LTSA pick-and-zoom, PAMGuard click/whistle/GPL detectors, Praat voice physics,
                and OSmOSE APLOSE active learning in one native-sample-rate platform.
              </p>
              <p className="lp-author">
                Created and maintained by <strong>Anbu Saravanan</strong> (<code>Alphalite07</code> ·{' '}
                <a href={PROJECT_ORCID} target="_blank" rel="noreferrer">ORCID: 0009-0009-1770-7700</a>)
              </p>
              <div className="lp-cta-row">
                <button
                  type="button"
                  className="lp-btn lp-btn-primary"
                  onClick={() => onLaunchWorkbench('raven')}
                >
                  Launch Live Workbench Demo
                </button>
                <a
                  className="lp-btn lp-btn-secondary"
                  href="https://github.com/Alphalite07/Bioacoustics-Suite/releases/tag/v1.0"
                  target="_blank"
                  rel="noreferrer"
                >
                  Download Windows .exe (v1.0)
                </a>
                <a
                  className="lp-btn lp-btn-ghost"
                  href="https://github.com/Alphalite07/Bioacoustics-Suite"
                  target="_blank"
                  rel="noreferrer"
                >
                  View on GitHub
                </a>
              </div>
              <div className="lp-pill-row">
                <span>Zero MATLAB Required</span>
                <span>Native <code>sr=None</code> Ultrasonic</span>
                <span>6/6 Analytical Proofs Passed</span>
                <span>Reproducible SHA-256 Manifests</span>
              </div>
            </div>
            <div className="lp-hero-figure">
              <img
                src={`${BASE_URL}images/workbench_raven_pro.png`}
                alt="Bioacoustics Suite v1.0 Raven Pro 96 kHz Workbench"
              />
              <div className="lp-caption">
                Interactive 5-preset Canvas 2D workbench running 96 kHz dolphin echolocation analysis with real Python DSP outputs.
              </div>
            </div>
          </div>
        </section>

        <section id="presets" className="lp-section">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2>Five-Preset Scientific Workbench</h2>
              <p>
                Upload a recording once (44.1–500 kHz) and switch between Raven Pro, Triton LTSA, PAMGuard,
                AI &amp; Forensics, and Full Studio without re-uploading or downsampling.
              </p>
            </div>
            <div className="lp-gallery">
              {PRESET_SHOWCASE.map((item) => (
                <article key={item.id} className="lp-card">
                  <div className="lp-card-media">
                    <img src={item.image} alt={item.alt} loading="lazy" />
                  </div>
                  <div className="lp-card-body">
                    <div className="lp-card-head">
                      <h3>{item.title}</h3>
                      <button
                        type="button"
                        className="lp-link-btn"
                        onClick={() => onLaunchWorkbench(item.id)}
                      >
                        Try preset →
                      </button>
                    </div>
                    <p>{item.subtitle}</p>
                  </div>
                </article>
              ))}
            </div>
            <div className="lp-fullstudio-banner">
              <div>
                <strong>Full Studio Preset</strong> — Combine LTSA, synchronized waveform, spectrogram,
                Bearing–Time display, click inspector, and Raven selection table into a single layout with 300 DPI PNG/SVG thesis figure export.
              </div>
              <button type="button" className="lp-btn lp-btn-secondary lp-btn-sm" onClick={() => onLaunchWorkbench('full')}>
                Open Full Studio
              </button>
            </div>
          </div>
        </section>

        <section id="validation" className="lp-section lp-section-alt">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2>Verification &amp; Scientific Proof</h2>
              <p>
                Every physical unit, ultrasonic Nyquist boundary, TDOA bearing, click/buzz interval, and Praat harmonic
                tracker is verified offline via <code>biosuite validate</code> and benchmarked with <code>biosuite benchmark</code>.
              </p>
            </div>

            <div className="lp-metrics-strip">
              <div className="lp-metric">
                <div className="lp-metric-val">0.0000 dB</div>
                <div className="lp-metric-label">Hydrophone SPL calibration error (80–120 dB re 1 µPa)</div>
              </div>
              <div className="lp-metric">
                <div className="lp-metric-val">≤ 0.33 Hz</div>
                <div className="lp-metric-label">Ultrasonic Nyquist accuracy up to 85 kHz @ 192 kHz</div>
              </div>
              <div className="lp-metric">
                <div className="lp-metric-val">37.5× RTF</div>
                <div className="lp-metric-label">Deployment throughput (180 s @ 96 kHz in 4.8 s, 122 MB peak)</div>
              </div>
              <div className="lp-metric">
                <div className="lp-metric-val">6 / 6 PASS</div>
                <div className="lp-metric-label">Deterministic offline physical &amp; DSP proof suite</div>
              </div>
            </div>

            <div className="lp-table-wrap">
              <h3>Analytical Validation Table (<code>biosuite validate</code>)</h3>
              <table className="lp-table">
                <thead>
                  <tr>
                    <th>Check</th>
                    <th>Test Case</th>
                    <th>Expected</th>
                    <th>Measured</th>
                    <th>Error</th>
                    <th>Tolerance</th>
                  </tr>
                </thead>
                <tbody>
                  {VALIDATION_ROWS.map((row) => (
                    <tr key={row.check}>
                      <td><strong>{row.check}</strong></td>
                      <td>{row.caseLabel}</td>
                      <td className="lp-mono">{row.expected}</td>
                      <td className="lp-mono">{row.measured}</td>
                      <td className="lp-mono lp-pass">{row.error}</td>
                      <td className="lp-mono">{row.tolerance}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="lp-proof-grid">
              <div className="lp-table-wrap">
                <h3>NOAA SanctSound Real-Data Sanity Check</h3>
                <p className="lp-note">
                  Four 15-minute recordings (60 s analyzed per file) from NOAA SanctSound (<code>doi:10.25921/saca-sp25</code>).
                  Native 96 kHz and 48 kHz rates preserved; all ecoacoustic index bounds passed.
                </p>
                <table className="lp-table lp-table-compact">
                  <thead>
                    <tr>
                      <th>Recording</th>
                      <th>Rate</th>
                      <th>Clicks</th>
                      <th>Whistles</th>
                      <th>GPL</th>
                      <th>ADI</th>
                      <th>NDSI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {SANCTSOUND_ROWS.map((row) => (
                      <tr key={row.file}>
                        <td className="lp-mono">{row.file}</td>
                        <td className="lp-mono">{row.rate}</td>
                        <td className="lp-mono">{row.clicks}</td>
                        <td className="lp-mono">{row.whistles}</td>
                        <td className="lp-mono">{row.gpl}</td>
                        <td className="lp-mono">{row.adi}</td>
                        <td className="lp-mono">{row.ndsi}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="lp-plot-card">
                <h3>Synthetic SNR Degradation Curve</h3>
                <p className="lp-note">
                  Deterministic 96 kHz mixed click, feeding-buzz, and whistle scenes over 1/f² ocean noise
                  with broadband transients (seed 42).
                </p>
                <img
                  src={`${BASE_URL}images/snr_degradation.png`}
                  alt="Synthetic SNR degradation curve for TKEO click detector from 20 dB to -10 dB"
                  loading="lazy"
                />
              </div>
            </div>
          </div>
        </section>

        <section id="citation" className="lp-section">
          <div className="lp-container">
            <div className="lp-section-head">
              <h2>Citation &amp; Reproducibility</h2>
              <p>
                If you use Bioacoustics Suite in a thesis, paper, or passive acoustic monitoring study,
                please cite the software release and the peer-reviewed methods documented in{' '}
                <a href="https://github.com/Alphalite07/Bioacoustics-Suite/blob/main/docs/METHODS.md" target="_blank" rel="noreferrer">
                  docs/METHODS.md
                </a>.
              </p>
            </div>
            <div className="lp-citation-box">
              <div className="lp-citation-bar">
                <span>
                  Saravanan, A. (2026). <em>Bioacoustics Suite</em> (Version 1.0.0) [Computer software]. Zenodo.{' '}
                  <a href={PROJECT_DOI_URL} target="_blank" rel="noreferrer">doi:{PROJECT_DOI}</a>
                </span>
                <button type="button" className="lp-btn lp-btn-primary lp-btn-sm" onClick={handleCopyBibtex}>
                  {copied ? 'Copied BibTeX ✓' : 'Copy BibTeX'}
                </button>
              </div>
              <pre className="lp-bib"><code>{`@software{saravanan2026bioacoustics,
  author  = {Saravanan, Anbu},
  title   = {Bioacoustics Suite},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25373271},
  url     = {https://doi.org/10.5281/zenodo.25373271},
  note    = {GitHub: https://github.com/Alphalite07/Bioacoustics-Suite. ORCID: https://orcid.org/0009-0009-1770-7700. MIT license. Marine and ultrasonic passive acoustic monitoring workbench.}
}`}</code></pre>
            </div>
          </div>
        </section>
      </main>

      <footer className="lp-footer">
        <div className="lp-container lp-footer-inner">
          <span>
            © 2026 Anbu Saravanan (Alphalite07 ·{' '}
            <a href={PROJECT_ORCID} target="_blank" rel="noreferrer">ORCID</a>) · Bioacoustics Suite v1.0 · MIT License
          </span>
          <div className="lp-footer-links">
            <a href="https://github.com/Alphalite07/Bioacoustics-Suite/blob/main/docs/METHODS.md" target="_blank" rel="noreferrer">Methods</a>
            <a href="https://github.com/Alphalite07/Bioacoustics-Suite/blob/main/docs/REPRODUCIBILITY.md" target="_blank" rel="noreferrer">Reproducibility</a>
            <a href="https://github.com/Alphalite07/Bioacoustics-Suite/blob/main/CITATION.cff" target="_blank" rel="noreferrer">CITATION.cff</a>
            <a href="https://github.com/Alphalite07/Bioacoustics-Suite/releases/tag/v1.0" target="_blank" rel="noreferrer">Releases</a>
          </div>
        </div>
      </footer>
    </div>
  )
}
