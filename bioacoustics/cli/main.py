"""Unified command-line entry point for Bioacoustics Suite."""

from __future__ import annotations

import argparse
import json
from typing import Sequence


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", default="dataset")
    parser.add_argument("--taxon", default="universal")
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=8)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="biosuite", description="Bioacoustics Suite workbench tools")
    commands = parser.add_subparsers(dest="command", required=True)

    serve_parser = commands.add_parser("serve", help="Start the FastAPI workbench")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--open", action="store_true")
    serve_parser.add_argument("--reload", action="store_true")

    commands.add_parser("desktop", help="Start the desktop workbench")

    ltsa_parser = commands.add_parser("ltsa", help="Build an LTSA from a recording directory")
    ltsa_parser.add_argument("input_dir")
    ltsa_parser.add_argument("--out", default="deployment.ltsa.npz")
    ltsa_parser.add_argument("--time-bin", type=float, default=5.0)
    ltsa_parser.add_argument("--freq-bin", type=float, default=200.0)
    ltsa_parser.add_argument("--max-freq", type=float, default=None)
    ltsa_parser.add_argument("--recursive", action="store_true")

    praat_parser = commands.add_parser("praat", help="Extract Praat features from one audio file")
    praat_parser.add_argument("audio_file")
    praat_parser.add_argument("--taxon", default="universal")

    dataset_parser = commands.add_parser("dataset", help="Dataset utilities")
    dataset_commands = dataset_parser.add_subparsers(dest="dataset_command", required=True)
    dataset_build = dataset_commands.add_parser("build", help="Build a spectrogram image dataset")
    dataset_build.add_argument("--raw-dir", default="raw_images")
    dataset_build.add_argument("--out-dir", default="dataset")
    dataset_build.add_argument("--taxon", default="universal")
    dataset_build.add_argument("--val-ratio", type=float, default=0.2)

    train_parser = commands.add_parser("train", help="Train the acoustic CNN classifier")
    _add_train_arguments(train_parser)

    benchmark_parser = commands.add_parser("benchmark", help="Run real-data or synthetic SNR benchmarks")
    benchmark_parser.add_argument("--mode", choices=["snr", "real"], default="snr")
    benchmark_parser.add_argument("--input-dir")
    benchmark_parser.add_argument("--ground-truth")
    benchmark_parser.add_argument("--output-dir", default="benchmarks")
    benchmark_parser.add_argument("--seed", type=int, default=42)
    benchmark_parser.add_argument("--snr-levels", nargs="+", type=float, default=[20, 10, 5, 0, -5])
    benchmark_parser.add_argument("--duration-sec", type=float, default=3.0)
    benchmark_parser.add_argument("--iou-threshold", type=float, default=0.1)
    benchmark_parser.add_argument("--chunk-seconds", type=float, default=30.0)
    benchmark_parser.add_argument("--chunk-overlap-seconds", type=float, default=0.25)

    package_parser = commands.add_parser("build-exe", help=argparse.SUPPRESS)
    package_parser.add_argument("--mode", choices=["desktop", "server", "both"], default="both")
    package_parser.add_argument("--onefile", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "serve":
        from .serve import main as serve_main

        serve_args = ["--host", args.host, "--port", str(args.port)]
        if args.open:
            serve_args.append("--open")
        if args.reload:
            serve_args.append("--reload")
        serve_main(serve_args)
    elif args.command == "desktop":
        from .desktop import main as desktop_main

        desktop_main()
    elif args.command == "ltsa":
        from .build_ltsa import main as ltsa_main

        ltsa_args = [
            "--input-dir", args.input_dir,
            "--out", args.out,
            "--time-bin", str(args.time_bin),
            "--freq-bin", str(args.freq_bin),
        ]
        if args.max_freq is not None:
            ltsa_args.extend(["--max-freq", str(args.max_freq)])
        if args.recursive:
            ltsa_args.append("--recursive")
        ltsa_main(ltsa_args)
    elif args.command == "praat":
        from ..praat import extract_praat_features

        result = extract_praat_features(audio_path=args.audio_file, taxon_id=args.taxon)
        print(json.dumps(result["summary"], indent=2))
    elif args.command == "dataset":
        from .build_image_dataset import main as dataset_main

        dataset_main(
            [
                "--raw-dir", args.raw_dir,
                "--out-dir", args.out_dir,
                "--taxon", args.taxon,
                "--val-ratio", str(args.val_ratio),
            ]
        )
    elif args.command == "train":
        from .train_ai import main as train_main

        train_args = [
            "--data-dir", args.data_dir,
            "--taxon", args.taxon,
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch-size", str(args.batch_size),
        ]
        if args.out:
            train_args.extend(["--out", args.out])
        train_main(train_args)
    elif args.command == "benchmark":
        from ..benchmark import main as benchmark_main

        benchmark_args = [
            "--mode", args.mode,
            "--output-dir", args.output_dir,
            "--seed", str(args.seed),
            "--duration-sec", str(args.duration_sec),
            "--iou-threshold", str(args.iou_threshold),
            "--chunk-seconds", str(args.chunk_seconds),
            "--chunk-overlap-seconds", str(args.chunk_overlap_seconds),
            "--snr-levels", *[str(level) for level in args.snr_levels],
        ]
        if args.input_dir:
            benchmark_args.extend(["--input-dir", args.input_dir])
        if args.ground_truth:
            benchmark_args.extend(["--ground-truth", args.ground_truth])
        benchmark_main(benchmark_args)
    elif args.command == "build-exe":
        from importlib import import_module

        build_exe_main = import_module("build_exe").main
        build_exe_main(["--mode", args.mode] + (["--onefile"] if args.onefile else []))


if __name__ == "__main__":
    main()
