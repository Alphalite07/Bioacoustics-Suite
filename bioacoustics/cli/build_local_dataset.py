"""Compile local raw_audio/<class>/*.wav (or <taxon>/<class>/) into grayscale spectrogram train/val splits."""

import argparse
import os
import random

import librosa

from bioacoustics.audio import save_spectrogram_image
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build grayscale spectrogram dataset from local audio files.")
    parser.add_argument("--raw-dir", default="raw_audio")
    parser.add_argument("--out-dir", default="dataset")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not os.path.exists(args.raw_dir):
        raise SystemExit(f"ERROR: Cannot find '{args.raw_dir}' directory.")

    rng = random.Random(args.seed)
    counters = {"train": 0, "val": 0}
    exts = (".wav", ".mp3", ".flac", ".ogg")

    for root, _, files in os.walk(args.raw_dir):
        rel = os.path.relpath(root, args.raw_dir)
        if rel == ".":
            continue
        parts = rel.split(os.sep)
        class_name = os.path.basename(root).lower()
        effective_taxon = parts[0].lower() if len(parts) >= 2 and parts[0].lower() in TAXA_PROFILES else args.taxon
        if args.taxon != "universal" and len(parts) >= 2 and parts[0].lower() != args.taxon:
            continue

        audio_files = [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(exts)]
        if not audio_files:
            continue

        print(f"Found {len(audio_files)} files in '{class_name}' [{effective_taxon}]...")
        rng.shuffle(audio_files)
        n_val = 0 if len(audio_files) <= 1 else max(1, int(round(len(audio_files) * args.val_ratio)))
        val_set = set(audio_files[:n_val])

        for i, audio_path in enumerate(audio_files):
            split = "val" if audio_path in val_set else "train"
            out_file = os.path.join(args.out_dir, split, class_name, f"custom_{class_name}_{i:03d}.png")
            y, sr = librosa.load(audio_path, sr=None)
            save_spectrogram_image(y, int(sr), out_file, cmap="gray", taxon_id=effective_taxon)
            counters[split] += 1

    print(f"Matrix Compilation Complete (Train: {counters['train']} | Val: {counters['val']})")


if __name__ == "__main__":
    main()
