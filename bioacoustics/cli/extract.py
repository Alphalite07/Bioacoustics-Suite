"""Extract non-silent vocalizations from an audio recording using taxon-calibrated filtering."""

import argparse

from bioacoustics.audio import extract_vocalizations
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Extract active vocalization clips from an audio file.")
    parser.add_argument("audio_path", help="Input audio file path (.wav, .mp3, .flac)")
    parser.add_argument("--output-dir", default="extracted_clips", help="Output folder for clips")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()), help="Taxon calibration profile")
    parser.add_argument("--cutoff", type=float, default=None, help="Override high-pass cutoff Hz")
    parser.add_argument("--silence-thresh", type=float, default=None, help="Override silence threshold dB")
    parser.add_argument("--min-length", type=float, default=None, help="Override minimum clip length (sec)")
    args = parser.parse_args(argv)

    clips = extract_vocalizations(
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        cutoff=args.cutoff,
        silence_thresh=args.silence_thresh,
        min_length=args.min_length,
        taxon_id=args.taxon,
    )
    print(f"Extracted {len(clips)} vocalization clips into '{args.output_dir}'.")


if __name__ == "__main__":
    main()
