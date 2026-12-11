"""Generate a synthetic grayscale spectrogram dataset for smoke-testing."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bioacoustics.taxa import TAXA_PROFILES, get_taxon_profile


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create synthetic grayscale spectrograms for any classes.")
    parser.add_argument("--out-dir", default="dataset")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    parser.add_argument("--classes", nargs="+", default=None, help="Custom class names (e.g. clicks notes whistles)")
    parser.add_argument("--count", type=int, default=8, help="Images per split per class")
    args = parser.parse_args(argv)

    classes = args.classes or list(get_taxon_profile(args.taxon).suggested_classes)
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        for cls_idx, cls_name in enumerate(classes):
            folder = os.path.join(args.out_dir, split, cls_name)
            os.makedirs(folder, exist_ok=True)
            for i in range(args.count):
                fig = plt.figure(figsize=(3, 3), frameon=False)
                ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
                ax.set_axis_off()
                fig.add_axes(ax)

                img = rng.normal(0.15, 0.08, (128, 128)).clip(0, 1)
                band_start = 10 + (cls_idx * 14) % 95
                img[band_start : band_start + 16, :] += 0.65
                ax.imshow(img, cmap="gray", aspect="auto", vmin=0, vmax=1)
                plt.savefig(os.path.join(folder, f"dummy_{i:03d}.png"), format="png", bbox_inches="tight", pad_inches=0)
                plt.close(fig)

    print(f"Generated synthetic dataset ({classes}) under '{args.out_dir}'.")


if __name__ == "__main__":
    main()
