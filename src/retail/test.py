"""Inference entrypoint for retail predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail import core_predict


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_ROOT / "configs/student_dinov2_vits14_reg4_retail_lowlr_364_ema_distill.yaml"
DEFAULT_CHECKPOINT = "outputs/dinov2_vits14_reg4_retail_lowlr_364_ema_distill/best_ema.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retail inference and write predictions.csv.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--subset", default="test")
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile for inference acceleration (default: disabled).",
    )
    parser.add_argument(
        "--set",
        nargs="*",
        default=["infer.csv_header=true", "infer.zip=false"],
        help="Config overrides passed to the prediction runner.",
    )
    return parser.parse_args()


def main() -> None:
    """Run multi-branch fusion inference on Kaputt 2 test data."""
    args = parse_args()
    argv = [
        "--config",
        args.config,
        "--checkpoint",
        args.checkpoint,
        "--subset",
        args.subset,
        "--output",
        args.output,
        "--compile" if args.compile else "--no-compile",
        "--set",
        *args.set,
    ]
    if args.limit is not None:
        argv.extend(["--limit", str(args.limit)])
    core_predict.main(argv)


if __name__ == "__main__":
    main()
