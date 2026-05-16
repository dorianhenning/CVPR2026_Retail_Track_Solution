"""Training entrypoint for the retail track.

The submitted recipe trains a DINOv2 ViT-B/14 teacher first, then trains a
DINOv2 ViT-S/14 student with online distillation from the teacher checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from retail import core_train


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_TEACHER_CONFIG = PACKAGE_ROOT / "configs/teacher_dinov2_vitb14_reg4_retail_lowlr_364_ema.yaml"
DEFAULT_STUDENT_CONFIG = PACKAGE_ROOT / "configs/student_dinov2_vits14_reg4_retail_lowlr_364_ema_distill.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the VAND retail teacher and distilled student.")
    parser.add_argument("--teacher-config", default=str(DEFAULT_TEACHER_CONFIG))
    parser.add_argument("--student-config", default=str(DEFAULT_STUDENT_CONFIG))
    parser.add_argument("--skip-teacher", action="store_true", help="Only train the distilled student.")
    parser.add_argument("--skip-student", action="store_true", help="Only train the teacher.")
    parser.add_argument("--set", nargs="*", default=[], help="Shared config overrides for both stages.")
    parser.add_argument(
        "--student-set",
        nargs="*",
        default=[],
        help="Extra overrides applied only to the student stage.",
    )
    return parser.parse_args()


def main() -> None:
    """Train the teacher and student models and save checkpoints."""
    args = parse_args()
    if args.skip_teacher and args.skip_student:
        raise ValueError("At least one training stage must be enabled")

    if not args.skip_teacher:
        core_train.main(args.teacher_config, args.set)
    if not args.skip_student:
        core_train.main(args.student_config, [*args.set, *args.student_set])


if __name__ == "__main__":
    main()
