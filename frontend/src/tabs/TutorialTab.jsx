import React, { useMemo, useState } from 'react'
import { ArrowRight, BookOpen, HelpCircle, Keyboard, Play, Search, Terminal } from 'lucide-react'

const WORKFLOW_MODULES = [
  {
    id: 'pipeline',
    step: '00',
    title: 'Upload Audio Once & PAMGuard Data Model Pipeline',
    targetTab: 'pipeline',
    targetLabel: 'Open Data Model & Pipeline',
    summary: 'Upload ONE audio file once and automatically populate LTSA, PAMGuard, APLOSE, Praat Forensics, and Slicer in a single pass.',
    steps: [
      'Click "Upload Audio Once" in the top bar (or open Data Model & Pipeline) to load a recording once across the entire studio.',
      'Wire the 5 PAMGuard-style stages: Acquisition (Stereo TDOA / SPL calibration), Conditioning & LTSA, Detectors & Click Classifier Band Rules (Delphinid 20-80 kHz, NBHF Porpoise >100 kHz, Sperm Whale <15 kHz), Model Mapping, and APLOSE auto-import.',
      'Click "Run Wired Pipeline" — every enabled tab fills automatically with cached charts and tables so you can switch freely without re-uploading.',
    ],
  },
  {
    id: 'overview',
    step: '01',
    title: '5-Minute Quick Start (No Dataset Needed)',
    targetTab: 'overview',
    targetLabel: 'Open Overview',
    summary: 'Test the entire suite immediately using the built-in 96 kHz Dolphin or 44.1 kHz Avian encounter generator.',
    steps: [
      'Go to Overview & Demo and click "Demo Dolphin Encounter (96 kHz)".',
      'The suite generates a clean multi-signal WAV with 40 kHz clicks, a terminal feeding buzz, two whistles, and a 55 Hz baleen moan.',
      'It automatically loads into PAMGuard Workbench and switches Taxon to Marine — Odontocetes.',
      'From there, click "Verify in APLOSE" to send all detections straight into the box-annotation editor.',
    ],
  },
  {
    id: 'ltsa',
    step: '02',
    title: 'Triton LTSA & Logger Remora (Long Deployments)',
    targetTab: 'ltsa',
    targetLabel: 'Open Triton LTSA',
    summary: 'Scan hours or days of hydrophone recordings in constant memory, inspect soundscape percentiles, and Zoom-to-Raw.',
    steps: [
      'Select multiple .wav/.flac/.ogg files, enter a local folder path, or open an existing .ltsa.npz archive.',
      'Click "Build LTSA". Vertical orange dashed lines show file boundaries across your deployment.',
      'Toggle "Log Freq Axis" or open "Resolution & Contrast" to adjust dB color limits (zmin/zmax).',
      'Click any hotspot or drag a box on the LTSA to Zoom-to-Raw (up to 30 s), listen at 0.2x speed, log it in the Logger Remora, or send the slice directly to PAMGuard / APLOSE.',
    ],
  },
  {
    id: 'dolphin',
    step: '03',
    title: 'PAMGuard Workbench (Clicks, Whistles, BTD & GPL)',
    targetTab: 'dolphin',
    targetLabel: 'Open PAMGuard Workbench',
    summary: 'Detect broadband clicks, feeding buzzes, whistle contours, DTW clusters, baleen calls, and stereo bearings.',
    steps: [
      'Choose a Quick Preset ("Dolphin Clicks & Whistles", "Feeding Buzz Hunt", or "Baleen Whale & GPL Detector").',
      'Click any blue/red dot in the Click Waveform chart to inspect that individual pulse\'s ±1.2 ms waveform and power spectrum.',
      'If your recording is stereo/multi-channel, the Bearing-Time Display (BTD) plots each click\'s estimated azimuth angle (-90° to +90°) over time.',
      'Export Raven Pro selection tables (.txt), Praat .TextGrid files, Clicks/Whistles CSVs, or click "Verify in APLOSE".',
    ],
  },
  {
    id: 'aplose',
    step: '04',
    title: 'OSmOSE APLOSE Studio (Annotate, Verify & Train)',
    targetTab: 'aplose',
    targetLabel: 'Open APLOSE Studio',
    summary: 'Collaborative spectrogram box annotation, verification queue, Raven/TextGrid import-export, and 1-click dataset cropping.',
    steps: [
      'Load a recording or import an existing Raven Pro .txt / APLOSE .csv table.',
      'Pick a Quick-Label chip (e.g., signature_whistle) and drag a rectangle on the spectrogram to create a box.',
      'In Verification mode, use keyboard shortcuts A (Accept) and R (Reject) to review pending AI boxes quickly, or click "AI Priority Sort" to review the most uncertain calls first.',
      'Click "Crop to Training" to automatically slice verified boxes into grayscale spectrograms and WAV clips under raw_images/ ready for ResNet-18.',
    ],
  },
  {
    id: 'forensics',
    step: '05',
    title: 'Praat Forensics & Batch Actograms',
    targetTab: 'forensics',
    targetLabel: 'Open Praat Forensics',
    summary: 'Extract fundamental frequency (F0), Jitter, Shimmer, HNR, Burg Formants (F1–F3), LTAS slope, and diel actograms.',
    steps: [
      'Set the global Taxon dropdown in the top bar first (e.g., Marine — Baleen Whales calibrates F0 down to 15 Hz).',
      'Upload any audio, video, or *_omni.npz archive in Praat Forensics to inspect pitch, HNR, formants, MFCCs, and download .TextGrid / .npz.',
      'Use Batch & Actograms to scan entire folders of Wildlife Acoustics / AudioMoth / SoundTrap files and generate 24-hour × date diel & lunar activity heatmaps.',
    ],
  },
  {
    id: 'lab',
    step: '06',
    title: 'Universal AI Studio (Audio, Dolphin Photos, HuggingFace, CSV)',
    targetTab: 'lab',
    targetLabel: 'Open AI Studio',
    summary: 'Teach the software from any data source: sounds, dolphin dorsal fin photos, HuggingFace Hub, ZIPs, or behavior CSVs.',
    steps: [
      'Acoustic Signals: Create classes (clicks, whistles, songs), upload audio/spectrograms, pick a backbone (ResNet-18, ConvNeXt-Tiny, EfficientNet-B0, MobileNetV3, ResNet-50), and train with Confusion Matrix & Macro F1.',
      'Dolphin & Wildlife Photos: Upload dorsal fin or species photos by class to train visual_classifier.pth and identify new photos via your selected vision backbone or zero-shot matching.',
      'HuggingFace & ZIP Import: Stream samples directly from any HuggingFace dataset ID (Audio, Images, or Tabular) or drop a labeled .zip archive.',
      'Tabular & Behavior ML: Upload any CSV (Praat features, sensor/tag data, click/whistle tables), pick a target column, and train a Random Forest / Gradient Boosting classifier.',
    ],
  },
]

const GLOSSARY = [
  { term: 'Nyquist Frequency', def: 'Half of the recording sample rate (sr / 2). A 96 kHz hydrophone captures frequencies up to 48 kHz; standard 44.1 kHz mic audio caps at 22.05 kHz.' },
  { term: 'TKEO (Teager-Kaiser Energy Operator)', def: 'Measures instantaneous signal energy (x[n]^2 - x[n-1]*x[n+1]), making sharp echolocation clicks pop cleanly above ocean background noise.' },
  { term: 'ICI & Terminal Feeding Buzz', def: 'Inter-Click Interval (ms) is the time between consecutive clicks. When dolphins close in on prey, ICI drops <= 12 ms into a rapid terminal feeding buzz.' },
  { term: 'GPL (Generalised Power Law)', def: 'PAMGuard algorithm that whitens each frequency bin by its background noise floor and raises energy to power nu (e.g. 2.5) to detect faint baleen calls.' },
  { term: 'BTD (Bearing-Time Display)', def: 'Plots each click\'s estimated arrival azimuth (-90° to +90°) over time from stereo/multi-channel recordings via GCC-PHAT TDOA.' },
  { term: 'DTW Whistle Clustering', def: 'Dynamic Time Warping compares signature whistle pitch contours regardless of slight speed differences, grouping repeated individual whistles.' },
  { term: 'HNR (Harmonics-to-Noise Ratio)', def: 'Praat metric in dB: high positive HNR indicates tonal whistles/songs; negative HNR indicates broadband clicks or noisy burst pulses.' },
  { term: 'Jitter & Shimmer', def: 'Praat voice-report micro-perturbations measuring cycle-to-cycle frequency variation (Jitter %) and amplitude variation (Shimmer %).' },
  { term: 'NDSI / ACI / ADI / AEI', def: 'Ecoacoustic soundscape indices measuring biophony vs. anthrophony (NDSI), spectral complexity over time (ACI), diversity (ADI), and evenness (AEI).' },
  { term: 'Time Expansion (0.2x / 0.1x)', def: 'Slows down ultrasonic recordings (e.g., 5x or 10x slower) so high-frequency dolphin clicks and whistles drop into the human audible range.' },
]

export default function TutorialTab({ onNavigate, onLoadDemo }) {
  const [query, setQuery] = useState('')

  const filteredGlossary = useMemo(() => {
    const q = query.trim().toLowerCase()
    if (!q) return GLOSSARY
    return GLOSSARY.filter(
      (g) => g.term.toLowerCase().includes(q) || g.def.toLowerCase().includes(q),
    )
  }, [query])

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="panel p-6 flex flex-wrap items-center justify-between gap-4">
        <div className="max-w-2xl space-y-1">
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-zinc-900">
            <BookOpen className="h-4 w-4" /> Bioacoustics Suite — Full Tutorial &amp; User Field Guide
          </div>
          <p className="text-xs leading-relaxed text-zinc-600">
            Everything you need to go from raw hydrophone/field recordings, dolphin photos, or HuggingFace datasets to verified annotations, calibrated acoustics, and trained AI models.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onLoadDemo('hydrophone')}
          className="btn-primary"
        >
          <Play className="h-3.5 w-3.5" /> Try Demo Dolphin Encounter
        </button>
      </div>

      {/* Step-by-Step Walkthrough Cards */}
      <div className="grid gap-4 lg:grid-cols-2">
        {WORKFLOW_MODULES.map((m) => (
          <div key={m.id} className="panel p-5 flex flex-col justify-between space-y-4">
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="rounded bg-zinc-100 px-2 py-0.5 font-mono text-[11px] font-semibold text-zinc-700">
                  STEP {m.step}
                </span>
                <button
                  type="button"
                  onClick={() => onNavigate(m.targetTab)}
                  className="inline-flex items-center gap-1 text-xs font-medium text-zinc-700 hover:text-zinc-900 cursor-pointer"
                >
                  {m.targetLabel} <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
              <h3 className="text-sm font-semibold text-zinc-900">{m.title}</h3>
              <p className="text-xs text-zinc-500">{m.summary}</p>
              <ol className="list-decimal space-y-1.5 pl-4 text-xs text-zinc-700">
                {m.steps.map((st, idx) => (
                  <li key={idx} className="leading-relaxed">{st}</li>
                ))}
              </ol>
            </div>
          </div>
        ))}
      </div>

      {/* Searchable Glossary */}
      <div className="panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-100 pb-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900">
            <HelpCircle className="h-4 w-4 text-zinc-500" /> Plain-English Bioacoustics Glossary
          </div>
          <div className="relative w-full sm:w-72">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-zinc-400" />
            <input
              type="text"
              placeholder="Search terms (e.g. TKEO, ICI, GPL, HNR)..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="input-field w-full pl-8"
            />
          </div>
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          {filteredGlossary.map((g) => (
            <div key={g.term} className="panel-muted p-3 space-y-1">
              <div className="text-xs font-semibold text-zinc-900">{g.term}</div>
              <p className="text-[11px] leading-relaxed text-zinc-600">{g.def}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Shortcuts + Building Windows EXE Guide */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="panel p-5 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900">
            <Keyboard className="h-4 w-4 text-zinc-500" /> Keyboard Shortcuts &amp; Tips
          </div>
          <div className="space-y-2 text-xs text-zinc-600">
            <div className="flex justify-between border-b border-zinc-100 pb-1.5">
              <span>Accept first pending box (APLOSE Studio)</span>
              <kbd className="rounded border border-zinc-300 px-1.5 py-0.5 font-mono text-[11px]">A</kbd>
            </div>
            <div className="flex justify-between border-b border-zinc-100 pb-1.5">
              <span>Reject first pending box (APLOSE Studio)</span>
              <kbd className="rounded border border-zinc-300 px-1.5 py-0.5 font-mono text-[11px]">R</kbd>
            </div>
            <div className="flex justify-between border-b border-zinc-100 pb-1.5">
              <span>Draw annotation / Zoom region</span>
              <span className="font-mono text-[11px]">Click + Drag on Spectrogram</span>
            </div>
            <div className="flex justify-between">
              <span>Edit box label inline (APLOSE table)</span>
              <span className="font-mono text-[11px]">Click label text &amp; blur</span>
            </div>
          </div>
        </div>

        <div className="panel p-5 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900">
            <Terminal className="h-4 w-4 text-zinc-500" /> Running as Server, Desktop App, or Windows .EXE
          </div>
          <div className="space-y-2 text-xs text-zinc-600">
            <p>
              <strong>Web Server:</strong> Double-click <code className="font-mono">Run_Server.bat</code> or run <code className="font-mono">python server.py --open</code>.
            </p>
            <p>
              <strong>Desktop Window:</strong> Double-click <code className="font-mono">Run_Desktop.bat</code> or run <code className="font-mono">python launch_desktop.py</code>.
            </p>
            <p>
              <strong>Standalone Windows .EXE:</strong> Run <code className="font-mono">Build_EXE.bat</code> (or <code className="font-mono">python build_exe.py --mode both</code>) to output <code className="font-mono">dist/BioacousticsSuite_Desktop/BioacousticsSuite_Desktop.exe</code> and <code className="font-mono">dist/BioacousticsSuite_Server/BioacousticsSuite_Server.exe</code>.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
