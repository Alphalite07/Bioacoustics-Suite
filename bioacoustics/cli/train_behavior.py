"""Train the BehaviorLSTM temporal behavioral model from skeletal .npy trajectories."""

import argparse

from bioacoustics.config import BEHAVIOR_MODEL_PATH, SEQUENCE_LENGTH
from bioacoustics.multimodal.behavior import train_behavior_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train BehaviorLSTM on skeletal trajectories.")
    parser.add_argument("--behavior-dir", default="behavior_data")
    parser.add_argument("--out", default=BEHAVIOR_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seq-len", type=int, default=SEQUENCE_LENGTH)
    args = parser.parse_args(argv)

    def _log(m: dict) -> None:
        print(f"Epoch {m['epoch']:03d}/{m['total_epochs']} | Loss {m['loss']:.4f} | Acc {m['acc']:.2%}")

    result = train_behavior_model(
        behavior_dir=args.behavior_dir,
        model_path=args.out,
        epochs=args.epochs,
        lr=args.lr,
        sequence_length=args.seq_len,
        progress_cb=_log,
    )
    print(
        f"Training complete! Saved '{result['model_path']}' "
        f"({result['chunks']} sequences, counts={result['counts_by_class']})"
    )


if __name__ == "__main__":
    main()
