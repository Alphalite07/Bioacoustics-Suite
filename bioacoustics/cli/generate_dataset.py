"""Convert a folder of raw audio files into taxon-calibrated grayscale Mel-spectrogram PNGs."""

import argparse
import os

import librosa

from bioacoustics.audio import save_spectrogram_image
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert audio files to grayscale Mel-spectrograms.")
    parser.add_argument("--input", default="raw_audio", help="Input directory containing audio files")
    parser.add_argument("--output", default="ai_images", help="Output directory for .png spectrograms")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    args = parser.parse_args(argv)

    if not os.path.exists(args.input):
        raise SystemExit(f"Input directory '{args.input}' does not exist.")

    os.makedirs(args.output, exist_ok=True)
    count = 0
    for filename in sorted(os.listdir(args.input)):
        if filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
            audio_path = os.path.join(args.input, filename)
            out_name = os.path.splitext(filename)[0] + ".png"
            out_path = os.path.join(args.output, out_name)
            y, sr = librosa.load(audio_path, sr=None)
            save_spectrogram_image(y, int(sr), out_path, cmap="gray", taxon_id=args.taxon)
            count += 1
            print(f"Converted {filename} -> {out_name}")

    print(f"Processed {count} files into '{args.output}'.")


if __name__ == "__main__":
    main()
