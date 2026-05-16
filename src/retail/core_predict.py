from __future__ import annotations

import argparse
import copy
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from retail.config import load_config
from retail.data import KaputtRetailDataset
from retail.model import Dinov2RetailClassifier
from retail.transforms import build_transform


def get_any_logits(outputs: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
    if isinstance(outputs, dict):
        return outputs["any"]
    return outputs


def strip_backbone_checkpoint_refs(cfg: dict) -> dict:
    """Avoid requiring original pretrain files when loading a trained checkpoint."""
    cfg = copy.deepcopy(cfg)
    model_cfg = cfg.get("model", {})
    if not isinstance(model_cfg, dict):
        return cfg

    model_cfg.pop("checkpoint", None)
    choices = model_cfg.get("choices", {})
    if isinstance(choices, dict):
        for choice_cfg in choices.values():
            if isinstance(choice_cfg, dict):
                choice_cfg.pop("checkpoint", None)
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict VAND Retail defect probabilities")
    parser.add_argument("--config", default="configs/dinov2_vitb14_retail.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--subset", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile for inference acceleration (default: disabled).",
    )
    parser.add_argument("--set", nargs="*", default=[])
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    checkpoint_path = args.checkpoint or cfg["infer"]["checkpoint"]
    subset = args.subset or cfg["data"].get("test_subset", "test")
    output_csv = Path(args.output or cfg["infer"]["output_csv"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = strip_backbone_checkpoint_refs(ckpt.get("cfg", cfg))
    model = Dinov2RetailClassifier(model_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    if args.compile:
        if hasattr(torch, "compile"):
            print("using torch.compile for inference")
            model = torch.compile(model, mode="max-autotune", fullgraph=False)
        else:
            print("torch.compile is unavailable in this PyTorch version; continuing without compile")

    infer_image_size = int(model_cfg.get("data", {}).get("image_size", cfg["data"]["image_size"]))
    use_references = bool(model_cfg.get("data", {}).get("use_references", cfg["data"].get("use_references", False)))
    transform = build_transform(infer_image_size, train=False, aug_cfg={})
    dataset = KaputtRetailDataset(
        root=cfg["data"]["root"],
        subset=subset,
        transform=transform,
        image_key=cfg["data"].get("image_key", "query_image"),
        reference_key=cfg["data"].get("reference_key", "reference_image"),
        use_references=use_references,
        max_references=int(cfg["data"].get("max_references", 3)),
        labeled=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["infer"].get("batch_size", cfg["train"].get("val_batch_size", 1))),
        shuffle=False,
        num_workers=int(cfg["data"].get("num_workers", 4)),
        pin_memory=True,
        persistent_workers=int(cfg["data"].get("num_workers", 4)) > 0,
    )

    rows = []
    seen = 0
    for batch in tqdm(loader, desc=f"predict:{subset}"):
        image = batch["image"].to(device, non_blocking=True)
        references = batch["references"].to(device, non_blocking=True) if use_references else None
        reference_mask = batch["reference_mask"].to(device, non_blocking=True) if use_references else None
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(cfg["train"].get("bf16", True)) and device.type == "cuda"):
            outputs = model(image, references, reference_mask)
            any_logits = get_any_logits(outputs)
            defect_type_logits = outputs["defect_type"]
            severity_logits = outputs["severity"]

        any_prob = torch.sigmoid(any_logits.float())
        defect_type_prob = torch.sigmoid(defect_type_logits.float())
        defect_type_noisy_or = 1.0 - torch.prod(1.0 - defect_type_prob, dim=1)
        severity_prob = torch.softmax(severity_logits.float(), dim=1)
        any_from_severity = severity_prob[:, 1] + severity_prob[:, 2]
        pred = ((any_prob + defect_type_noisy_or + any_from_severity) / 3.0).cpu().numpy().tolist()
        rows.extend(zip(batch["capture_id"], pred))
        seen += len(pred)
        if args.limit is not None and seen >= args.limit:
            rows = rows[: args.limit]
            break

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["capture_id", "pred"])
    df["pred"] = df["pred"].clip(0.0, 1.0)
    df.to_csv(output_csv, index=False, header=bool(cfg["infer"].get("csv_header", False)))
    print(f"wrote {len(df)} predictions to {output_csv}")
    if bool(cfg["infer"].get("zip", True)):
        zip_path = output_csv.with_suffix(output_csv.suffix + ".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(output_csv, arcname=output_csv.name)
        print(f"wrote {zip_path}")


if __name__ == "__main__":
    main()
