"""Train the multi-taxa ResNet-18 bioacoustics spectrogram classifier."""

import argparse

from bioacoustics.config import get_model_path_for_taxon
from bioacoustics.dataset import train_acoustic_model
from bioacoustics.taxa import TAXA_PROFILES


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train ResNet-18 acoustic spectrogram classifier.")
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--taxon", default="universal", choices=list(TAXA_PROFILES.keys()))
    parser.add_argument("--out", default=None, help="Output checkpoint path")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    def _log(m: dict) -> None:
        val_part = f" | Val Loss {m['val_loss']:.4f} Acc {m['val_acc']:.4f}" if "val_loss" in m else ""
        print(f"Epoch {m['epoch']:02d}/{m['total_epochs']} | Train Loss {m['train_loss']:.4f} Acc {m['train_acc']:.4f}{val_part}")

    result = train_acoustic_model(
        data_dir=args.data_dir,
        model_path=args.out or get_model_path_for_taxon(args.taxon),
        taxon_id=args.taxon,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        progress_cb=_log,
    )
    print(f"Saved weights to '{result['model_path']}' (Taxon: {result['taxon']} | Classes: {result['classes']})")


if __name__ == "__main__":
    main()
