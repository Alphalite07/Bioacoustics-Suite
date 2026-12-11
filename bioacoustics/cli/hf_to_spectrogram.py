"""Ingest a HuggingFace audio dataset into taxon-calibrated grayscale spectrograms."""

import argparse
import os
import random

import numpy as np

from bioacoustics.audio import save_spectrogram_image
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download a HuggingFace audio dataset and render grayscale spectrograms.")
    parser.add_argument("--dataset", required=True, help="HuggingFace dataset ID (e.g. DBD-research-group/BirdSet)")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--label-col", default="label", help="Column name containing class labels")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    parser.add_argument("--out-dir", default="dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    from datasets import load_dataset

    print(f"Loading HuggingFace dataset {args.dataset} ({args.split})...")
    dataset = load_dataset(args.dataset, split=args.split)

    rng = random.Random(args.seed)
    counters = {"train": 0, "val": 0}

    for i, item in enumerate(dataset):
        audio_array = np.array(item["audio"]["array"], dtype=np.float32)
        sr = int(item["audio"]["sampling_rate"])
        raw_label = item.get(args.label_col, "unlabeled")
        label_name = str(raw_label if raw_label is not None else "unlabeled").strip().replace(" ", "_")

        split = "val" if rng.random() < args.val_ratio else "train"
        output_path = os.path.join(args.out_dir, split, label_name, f"hf_clip_{i:05d}.png")
        save_spectrogram_image(audio_array, sr, output_path, cmap="gray", taxon_id=args.taxon)
        counters[split] += 1

        if i > 0 and i % 25 == 0:
            print(f"Processed {i}/{len(dataset)} clips (Train: {counters['train']} | Val: {counters['val']})")

    print(f"Extraction Complete (Train: {counters['train']} | Val: {counters['val']})")


if __name__ == "__main__":
    main()
