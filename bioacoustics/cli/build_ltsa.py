"""CLI builder for MATLAB-free Triton-style Long-Term Spectral Averages (.ltsa.npz)."""

from __future__ import annotations

import argparse
import os

from bioacoustics.triton_ltsa import compute_ltsa_from_files, save_ltsa_npz


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a Long-Term Spectral Average (.ltsa.npz) from hydrophone audio files."
    )
    parser.add_argument("--input-dir", required=True, help="Directory of .wav/.flac recordings")
    parser.add_argument("--out", default="deployment.ltsa.npz", help="Output .ltsa.npz path")
    parser.add_argument("--time-bin", type=float, default=5.0, help="Averaging window in seconds (default: 5.0)")
    parser.add_argument("--freq-bin", type=float, default=200.0, help="Frequency resolution in Hz (default: 200.0)")
    parser.add_argument("--max-freq", type=float, default=None, help="Optional upper frequency bound in Hz")
    parser.add_argument("--recursive", action="store_true", help="Scan subdirectories recursively")
    args = parser.parse_args(argv)

    if not os.path.isdir(args.input_dir):
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    exts = (".wav", ".flac", ".ogg")
    files: list[str] = []
    if args.recursive:
        for root, _, fnames in os.walk(args.input_dir):
            for f in sorted(fnames):
                if f.lower().endswith(exts):
                    files.append(os.path.join(root, f))
    else:
        for f in sorted(os.listdir(args.input_dir)):
            if f.lower().endswith(exts):
                files.append(os.path.join(args.input_dir, f))

    if not files:
        raise SystemExit(f"No audio files found in {args.input_dir}")

    print(f"Building LTSA from {len(files)} file(s)...")
    res = compute_ltsa_from_files(
        file_paths=files,
        time_bin_sec=args.time_bin,
        freq_bin_hz=args.freq_bin,
        max_freq_hz=args.max_freq,
    )
    save_ltsa_npz(res, args.out)
    print(
        f"Saved '{args.out}' ({res['num_time_bins']} time bins x {res['num_freq_bins']} freq bins, "
        f"duration={res['total_duration_sec']}s @ {res['sample_rate']} Hz)"
    )


if __name__ == "__main__":
    main()
