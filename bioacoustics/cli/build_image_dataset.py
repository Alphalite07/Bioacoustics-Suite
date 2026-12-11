"""Compile raw_images/ into a stratified train/val ImageFolder dataset for any taxon."""

import argparse

from bioacoustics.dataset import compile_image_dataset
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compile spectrogram images into train/val dataset.")
    parser.add_argument("--raw-dir", default="raw_images")
    parser.add_argument("--out-dir", default="dataset")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args(argv)

    result = compile_image_dataset(
        raw_dir=args.raw_dir,
        base_out_dir=args.out_dir,
        taxon_id=args.taxon,
        val_ratio=args.val_ratio,
    )
    print(result["message"])
    if not result["success"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
