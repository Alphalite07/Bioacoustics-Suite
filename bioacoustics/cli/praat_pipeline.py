"""Automated multi-taxa Praat (parselmouth) batch extraction pipeline."""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime

import soundfile as sf
from bioacoustics.praat import (
    DATA_DICTIONARY_MARKDOWN,
    extract_praat_features,
    format_bioacoustic_report,
    save_omni_npz,
)
from bioacoustics.taxa import TAXA_PROFILES, get_taxon_profile
from bioacoustics.manifest import sha256_file, write_run_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run automated multi-taxa Praat bioacoustics extraction (.npz, CSV, report, dictionary)."
    )
    parser.add_argument("--input-dir", default="raw_audio", help="Folder containing audio files")
    parser.add_argument("--out-dir", default="praat_output", help="Output folder for matrices and reports")
    parser.add_argument(
        "--taxon",
        default="universal",
        choices=list(TAXA_PROFILES.keys()),
        help="Taxon acoustic calibration profile",
    )
    parser.add_argument("--recursive", action="store_true", help="Scan subfolders recursively")
    args = parser.parse_args(argv)

    if not os.path.exists(args.input_dir):
        raise SystemExit(f"Input directory '{args.input_dir}' does not exist.")

    profile = get_taxon_profile(args.taxon)
    npz_dir = os.path.join(args.out_dir, "extracted_features")
    csv_file = os.path.join(args.out_dir, "bioacoustics_dataset.csv")
    report_file = os.path.join(args.out_dir, "batch_analysis_report.txt")
    dict_file = os.path.join(args.out_dir, "README_Data_Dictionary.md")
    os.makedirs(npz_dir, exist_ok=True)

    with open(dict_file, "w", encoding="utf-8") as f:
        f.write(DATA_DICTIONARY_MARKDOWN)

    audio_files: list[str] = []
    exts = (".wav", ".mp3", ".flac", ".ogg")
    if args.recursive:
        for root, _, files in os.walk(args.input_dir):
            for fname in sorted(files):
                if fname.lower().endswith(exts):
                    audio_files.append(os.path.join(root, fname))
    else:
        for fname in sorted(os.listdir(args.input_dir)):
            if fname.lower().endswith(exts):
                audio_files.append(os.path.join(args.input_dir, fname))

    if not audio_files:
        raise SystemExit(f"No audio files found in '{args.input_dir}'.")

    headers = [
        "Filename",
        "Taxon",
        "Classification",
        "Avg_Pitch_Hz",
        "Peak_Pitch_Hz",
        "Voiced_Percentage",
        "Peak_Intensity_dB",
        "Avg_Harmonicity_HNR",
        "Avg_F1_Hz",
    ]

    reports: list[str] = [
        f"BATCH BIOACOUSTICS REPORT ({profile.name})",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total files analyzed: {len(audio_files)}",
        "",
    ]

    with open(csv_file, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(headers)

        for file_path in audio_files:
            base = os.path.splitext(os.path.basename(file_path))[0]
            print(f"Processing {base} [{profile.id}]...")
            feat = extract_praat_features(audio_path=file_path, taxon_id=profile.id)
            save_omni_npz(
                feat["raw_arrays"],
                os.path.join(npz_dir, f"{base}_omni.npz"),
                input_audio_path=file_path,
            )

            s = feat["summary"]
            writer.writerow(
                [
                    base,
                    profile.id,
                    s["hnr_classification"],
                    s["avg_pitch_hz"],
                    s["peak_pitch_hz"],
                    s["voiced_percentage"],
                    s["peak_intensity_db"],
                    s["avg_hnr_db"],
                    s["avg_f1_hz"],
                ]
            )
            reports.append(
                format_bioacoustic_report(
                    os.path.basename(file_path), s, feat["spectrogram_shape"], taxon_id=profile.id
                )
            )

    with open(report_file, "w", encoding="utf-8") as rf:
        rf.write("\n\n".join(reports))

    write_run_manifest(
        csv_file,
        extra={
            "taxon": profile.id,
            "input_audio_files": [
                {
                    "path": os.path.realpath(path),
                    "sha256": sha256_file(path),
                    "sample_rate": int(sf.info(path).samplerate),
                }
                for path in audio_files
            ],
        },
    )
    print(f"Complete! Matrices: {npz_dir} | CSV: {csv_file} | Report: {report_file}")


if __name__ == "__main__":
    main()
