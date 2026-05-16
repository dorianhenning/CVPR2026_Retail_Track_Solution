from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path
from time import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from timm.utils import ModelEmaV2
from sklearn.metrics import average_precision_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler
from tqdm import tqdm

from retail.config import load_config, save_config
from retail.data import KaputtRetailDataset
from retail.model import Dinov2RetailClassifier
from retail.transforms import build_transform


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DINOv2 for VAND 4.0 Retail Track")
    parser.add_argument("--config", default="configs/dinov2_vitb14_retail.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="Override config values, e.g. train.epochs=2")
    return parser.parse_args(argv)


def setup_distributed() -> tuple[bool, int, int, int]:
    if "RANK" not in os.environ:
        return False, 0, 0, 1
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _normalize_subsets(subsets: str | list[str] | tuple[str, ...]) -> list[str]:
    if isinstance(subsets, str):
        return [subsets]
    normalized = [str(subset) for subset in subsets]
    if not normalized:
        raise ValueError("At least one dataset subset is required")
    return normalized


def build_dataset(cfg: dict, subsets: str | list[str] | tuple[str, ...], train: bool):
    data_cfg = cfg["data"]
    transform = build_transform(data_cfg["image_size"], train=train, aug_cfg=cfg.get("augment", {}))
    datasets = [
        KaputtRetailDataset(
            root=data_cfg["root"],
            subset=subset,
            transform=transform,
            image_key=data_cfg.get("image_key", "query_image"),
            reference_key=data_cfg.get("reference_key", "reference_image"),
            use_references=bool(data_cfg.get("use_references", False)),
            max_references=int(data_cfg.get("max_references", 3)),
            labeled=True,
        )
        for subset in _normalize_subsets(subsets)
    ]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def build_loader(cfg: dict, subsets: str | list[str] | tuple[str, ...], train: bool, distributed: bool) -> DataLoader:
    data_cfg = cfg["data"]
    dataset = build_dataset(cfg, subsets, train=train)
    sampler = DistributedSampler(dataset, shuffle=train) if distributed else None
    batch_size = int(cfg["train"]["batch_size"] if train else cfg["train"].get("val_batch_size", cfg["train"]["batch_size"]))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
        drop_last=train,
        persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
    )


def _collect_targets(dataset) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        parts = [_collect_targets(child) for child in dataset.datasets]
        return np.concatenate(parts) if parts else np.array([], dtype=bool)
    query = getattr(dataset, "query", None)
    if query is None or "defect" not in query:
        raise ValueError("Cannot compute automatic pos_weight without a labeled 'defect' column")
    return query["defect"].astype(bool).to_numpy()


def compute_pos_weight(cfg: dict, train_loader: DataLoader, device: torch.device) -> torch.Tensor | None:
    any_loss_cfg = cfg["train"].get("losses", {}).get("any_defect", {})
    value = any_loss_cfg.get("pos_weight", cfg["train"].get("pos_weight", None)) if isinstance(any_loss_cfg, dict) else cfg["train"].get("pos_weight", None)
    if value is None:
        return None
    if value != "auto":
        return torch.tensor(float(value), device=device)
    targets = _collect_targets(train_loader.dataset)
    pos = float(targets.sum())
    neg = float(len(targets) - targets.sum())
    return torch.tensor(neg / max(pos, 1.0), device=device)


def get_any_logits(outputs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    return outputs["any"] if isinstance(outputs, dict) else outputs


def loss_weight(loss_cfg: dict, name: str, default: float) -> float:
    section = loss_cfg.get(name, {"weight": default})
    if isinstance(section, dict):
        if not bool(section.get("enabled", True)):
            return 0.0
        return float(section.get("weight", default))
    return float(section)


def resolve_checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_dir():
        for name in ("best_ema.pt", "best.pt"):
            candidate = path / name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No best_ema.pt or best.pt found in teacher directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {path}")
    return path


def pairwise_ranking_loss(logits: torch.Tensor, target: torch.Tensor, margin: float) -> torch.Tensor:
    pos = logits[target > 0.5]
    neg = logits[target <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.sum() * 0.0
    return F.softplus(margin - (pos[:, None] - neg[None, :])).mean()


class MultiTaskCriterion:
    def __init__(self, cfg: dict, pos_weight: torch.Tensor | None = None) -> None:
        self.loss_cfg = cfg["train"].get("losses", {})
        self.distill_cfg = cfg["train"].get("distillation", {})
        self.pos_weight = pos_weight

    def __call__(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        teacher_outputs: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        any_logits = get_any_logits(outputs)
        target = batch["target"].to(any_logits.device)
        if isinstance(outputs, dict):
            total = sum(output.sum() * 0.0 for output in outputs.values())
        else:
            total = any_logits.sum() * 0.0

        any_weight = loss_weight(self.loss_cfg, "any_defect", 1.0)
        if any_weight:
            total = total + any_weight * F.binary_cross_entropy_with_logits(any_logits, target, pos_weight=self.pos_weight)

        severity_weight = loss_weight(self.loss_cfg, "severity", 0.0)
        if severity_weight and isinstance(outputs, dict) and "severity" in outputs:
            severity = batch["severity"].to(any_logits.device)
            total = total + severity_weight * F.cross_entropy(outputs["severity"], severity)

        defect_type_weight = loss_weight(self.loss_cfg, "defect_type", 0.0)
        if defect_type_weight and isinstance(outputs, dict) and "defect_type" in outputs:
            defect_types = batch["defect_types"].to(any_logits.device)
            total = total + defect_type_weight * F.binary_cross_entropy_with_logits(outputs["defect_type"], defect_types)

        ranking_weight = loss_weight(self.loss_cfg, "ranking", 0.0)
        if ranking_weight:
            ranking_cfg = self.loss_cfg.get("ranking", {})
            margin = float(ranking_cfg.get("margin", 0.2)) if isinstance(ranking_cfg, dict) else 0.2
            total = total + ranking_weight * pairwise_ranking_loss(any_logits, target, margin)
        if teacher_outputs is not None:
            total = total + self.distillation_loss(outputs, teacher_outputs)
        return float(self.distill_cfg.get("weight", 1.0)) * total

    def distillation_loss(
        self,
        outputs: dict[str, torch.Tensor],
        teacher_outputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if not isinstance(self.distill_cfg, dict) or not bool(self.distill_cfg.get("enabled", False)):
            return get_any_logits(outputs).sum() * 0.0

        temperature = float(self.distill_cfg.get("temperature", 1.0))
        temperature = max(temperature, 1e-6)
        losses_cfg = self.distill_cfg.get("losses", {})
        total = get_any_logits(outputs).sum() * 0.0

        any_weight = loss_weight(losses_cfg, "any_defect", float(self.distill_cfg.get("any_weight", 1.0)))
        if any_weight:
            student_any = get_any_logits(outputs) / temperature
            teacher_any = torch.sigmoid(get_any_logits(teacher_outputs).detach() / temperature)
            total = total + any_weight * F.binary_cross_entropy_with_logits(student_any, teacher_any) * (temperature**2)

        severity_weight = loss_weight(losses_cfg, "severity", float(self.distill_cfg.get("severity_weight", 0.0)))
        if severity_weight and "severity" in outputs and "severity" in teacher_outputs:
            student_log_prob = F.log_softmax(outputs["severity"] / temperature, dim=1)
            teacher_prob = F.softmax(teacher_outputs["severity"].detach() / temperature, dim=1)
            total = total + severity_weight * F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temperature**2)

        defect_type_weight = loss_weight(losses_cfg, "defect_type", float(self.distill_cfg.get("defect_type_weight", 0.0)))
        if defect_type_weight and "defect_type" in outputs and "defect_type" in teacher_outputs:
            student_type = outputs["defect_type"] / temperature
            teacher_type = torch.sigmoid(teacher_outputs["defect_type"].detach() / temperature)
            total = total + defect_type_weight * F.binary_cross_entropy_with_logits(student_type, teacher_type) * (temperature**2)

        return total


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    while isinstance(model, DDP):
        model = model.module
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    return model


def maybe_compile_model(model: torch.nn.Module, cfg: dict, rank: int) -> torch.nn.Module:
    compile_cfg = cfg["train"].get("compile", False)
    if isinstance(compile_cfg, dict):
        enabled = bool(compile_cfg.get("enabled", False))
        mode = compile_cfg.get("mode", "default")
        backend = compile_cfg.get("backend")
        fullgraph = bool(compile_cfg.get("fullgraph", False))
        dynamic = compile_cfg.get("dynamic")
    else:
        enabled = bool(compile_cfg)
        mode = cfg["train"].get("compile_mode", "default")
        backend = cfg["train"].get("compile_backend")
        fullgraph = bool(cfg["train"].get("compile_fullgraph", False))
        dynamic = cfg["train"].get("compile_dynamic")
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        if rank == 0:
            print("torch.compile requested but unavailable in this PyTorch version; continuing without compile")
        return model

    kwargs = {"mode": mode, "fullgraph": fullgraph}
    if backend:
        kwargs["backend"] = backend
    if dynamic is not None:
        kwargs["dynamic"] = bool(dynamic)
    if rank == 0:
        print(f"Compiling model with torch.compile(mode={mode}, fullgraph={fullgraph})")
    return torch.compile(model, **kwargs)


def get_lrs(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    lrs = {}
    for idx, group in enumerate(optimizer.param_groups):
        name = group.get("name", f"group_{idx}")
        lrs[f"lr_{name}"] = float(group["lr"])
    return lrs


def build_model_ema(model: torch.nn.Module, cfg: dict, rank: int) -> ModelEmaV2 | None:
    ema_cfg = cfg["train"].get("ema", False)
    if isinstance(ema_cfg, dict):
        enabled = bool(ema_cfg.get("enabled", False))
        decay = float(ema_cfg.get("decay", 0.9999))
    else:
        enabled = bool(ema_cfg)
        decay = float(cfg["train"].get("ema_decay", 0.9999))
    if not enabled:
        return None
    if rank == 0:
        print(f"Using timm ModelEmaV2(decay={decay})")
    return ModelEmaV2(model, decay=decay)


def build_teacher_model(cfg: dict, device: torch.device, rank: int) -> torch.nn.Module | None:
    distill_cfg = cfg["train"].get("distillation", {})
    if not isinstance(distill_cfg, dict) or not bool(distill_cfg.get("enabled", False)):
        return None

    teacher_config_path = distill_cfg.get("config")
    teacher_checkpoint_path = distill_cfg.get("checkpoint") or distill_cfg.get("teacher")
    if not teacher_config_path:
        raise ValueError("train.distillation.config is required when distillation is enabled")
    if not teacher_checkpoint_path:
        raise ValueError("train.distillation.checkpoint is required when distillation is enabled")

    teacher_cfg = load_config(teacher_config_path)
    student_image_size = int(cfg["data"]["image_size"])
    teacher_image_size = int(teacher_cfg["data"]["image_size"])
    if teacher_image_size != student_image_size:
        raise ValueError(
            "Teacher and student image_size must match for online distillation: "
            f"teacher={teacher_image_size}, student={student_image_size}"
        )
    if bool(teacher_cfg["data"].get("use_references", False)) != bool(cfg["data"].get("use_references", False)):
        raise ValueError("Teacher and student data.use_references must match for online distillation")

    checkpoint_path = resolve_checkpoint_path(teacher_checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    teacher = Dinov2RetailClassifier(teacher_cfg)
    teacher.load_state_dict(checkpoint["model"], strict=True)
    teacher.to(device)
    if cfg["train"].get("channels_last", True):
        teacher = teacher.to(memory_format=torch.channels_last)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    if rank == 0:
        print(f"Using distillation teacher: config={teacher_config_path} checkpoint={checkpoint_path}")
    return teacher


def model_ema_state_dict(model_ema: ModelEmaV2 | None) -> dict[str, torch.Tensor] | None:
    return model_ema.module.state_dict() if model_ema is not None else None


def save_checkpoint_pair(ckpt: dict, raw_path: Path, ema_path: Path | None = None) -> None:
    torch.save(ckpt, raw_path)
    if ema_path is None or "model_ema" not in ckpt:
        return
    save_ema_checkpoint(ckpt, ema_path)


def save_ema_checkpoint(ckpt: dict, path: Path) -> None:
    if "model_ema" not in ckpt:
        return
    ema_ckpt = dict(ckpt)
    ema_ckpt["model_raw"] = ckpt["model"]
    ema_ckpt["model"] = ckpt["model_ema"]
    ema_ckpt["metrics"] = ckpt.get("ema_metrics", ckpt.get("metrics", {}))
    ema_ckpt["checkpoint_type"] = "ema"
    torch.save(ema_ckpt, path)


def append_train_logs(out_dir: Path, row: dict) -> None:
    csv_path = out_dir / "metrics.csv"
    jsonl_path = out_dir / "metrics.jsonl"
    log_path = out_dir / "train.log"

    fieldnames = list(row.keys())
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    with open(log_path, "a", encoding="utf-8") as f:
        parts = [
            f"epoch={row['epoch']}",
            f"train_loss={row['train_loss']:.6f}",
            f"val_loss={row['val_loss']:.6f}",
            f"val_ap_any={row['val_ap_any']:.6f}",
            f"best_ap_any={row['best_ap_any']:.6f}",
            f"is_best={row['is_best']}",
        ]
        if "ema_val_loss" in row:
            parts.extend(
                [
                    f"ema_val_loss={row['ema_val_loss']:.6f}",
                    f"ema_val_ap_any={row['ema_val_ap_any']:.6f}",
                    f"ema_best_ap_any={row['ema_best_ap_any']:.6f}",
                    f"ema_is_best={row['ema_is_best']}",
                ]
            )
        parts.extend(f"{key}={value:.8g}" for key, value in row.items() if key.startswith("lr_"))
        f.write(" ".join(parts) + "\n")


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, model_ema, teacher_model, device, cfg, epoch, rank) -> float:
    model.train()
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.set_epoch(epoch)
    accum = int(cfg["train"].get("grad_accum_steps", 1))
    amp = bool(cfg["train"].get("amp", True))
    bf16 = bool(cfg["train"].get("bf16", True))
    dtype = torch.bfloat16 if bf16 else torch.float16
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    iterator = tqdm(loader, disable=rank != 0, desc=f"epoch {epoch}")
    max_steps = cfg["train"].get("max_train_steps")
    seen_steps = 0
    for step, batch in enumerate(iterator, start=1):
        seen_steps = step
        image = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        use_references = bool(cfg["data"].get("use_references", False))
        references = batch["references"].to(device, non_blocking=True) if use_references else None
        reference_mask = batch["reference_mask"].to(device, non_blocking=True) if use_references else None
        if cfg["train"].get("channels_last", True):
            image = image.contiguous(memory_format=torch.channels_last)
            if references is not None:
                references = references.contiguous()

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp and device.type == "cuda"):
            teacher_outputs = None
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_outputs = teacher_model(image, references, reference_mask)
            outputs = model(image, references, reference_mask)
            loss = criterion(outputs, batch, teacher_outputs=teacher_outputs) / accum
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        is_last_batch = step == len(loader) or (max_steps and step >= int(max_steps))
        if step % accum == 0 or is_last_batch:
            clip = cfg["train"].get("clip_grad_norm")
            if scaler is not None:
                scaler.unscale_(optimizer)
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if model_ema is not None:
                model_ema.update(unwrap(model))
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu()) * accum
        if rank == 0 and step % int(cfg["train"].get("log_every", 50)) == 0:
            iterator.set_postfix(loss=total_loss / step)
        if max_steps and step >= int(max_steps):
            break
    return total_loss / max(seen_steps, 1)


def build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer, train_loader: DataLoader):
    scheduler_name = str(cfg["train"].get("scheduler", "cosine")).lower()
    if scheduler_name in {"", "none", "null"}:
        return None
    if scheduler_name != "cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    max_train_steps = cfg["train"].get("max_train_steps")
    batches_per_epoch = min(len(train_loader), int(max_train_steps)) if max_train_steps else len(train_loader)
    accum = int(cfg["train"].get("grad_accum_steps", 1))
    steps_per_epoch = max(1, int(np.ceil(batches_per_epoch / accum)))
    total_steps = max(1, steps_per_epoch * int(cfg["train"]["epochs"]))
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=float(cfg["train"].get("min_lr", 0.0)),
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device, cfg, desc: str = "valid") -> dict[str, float]:
    model.eval()
    amp = bool(cfg["train"].get("amp", True))
    bf16 = bool(cfg["train"].get("bf16", True))
    dtype = torch.bfloat16 if bf16 else torch.float16
    losses, preds, targets = [], [], []
    max_batches = cfg["train"].get("max_val_batches")
    for step, batch in enumerate(tqdm(loader, desc=desc, leave=False), start=1):
        image = batch["image"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        use_references = bool(cfg["data"].get("use_references", False))
        references = batch["references"].to(device, non_blocking=True) if use_references else None
        reference_mask = batch["reference_mask"].to(device, non_blocking=True) if use_references else None
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp and device.type == "cuda"):
            outputs = model(image, references, reference_mask)
            loss = criterion(outputs, batch)
            logits = get_any_logits(outputs)
        losses.append(float(loss.detach().cpu()))
        preds.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
        targets.extend(target.float().cpu().numpy().tolist())
        if max_batches and step >= int(max_batches):
            break
    ap = average_precision_score(targets, preds) if len(set(targets)) > 1 else 0.0
    return {"loss": float(np.mean(losses)), "ap_any": float(ap)}


def main(config: str | Path | None = None, overrides: list[str] | None = None) -> None:
    args = parse_args([] if config is not None else None)
    config_path = config or args.config
    cfg = load_config(config_path, overrides if overrides is not None else args.set)
    distributed, rank, local_rank, _ = setup_distributed()
    seed_everything(int(cfg.get("seed", 42)) + rank)

    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, out_dir / "config.yaml")

    train_subsets = cfg["data"].get("train_subsets", cfg["data"].get("train_subset", "train"))
    train_loader = build_loader(cfg, train_subsets, train=True, distributed=distributed)
    val_loader = build_loader(cfg, cfg["data"].get("val_subset", "validation"), train=False, distributed=False)

    model = Dinov2RetailClassifier(cfg).to(device)
    if cfg["train"].get("channels_last", True):
        model = model.to(memory_format=torch.channels_last)
    backbone_params, head_params = [], []
    for name, param in unwrap(model).named_parameters():
        if not param.requires_grad:
            continue
        (backbone_params if name.startswith("backbone.") else head_params).append(param)
    optimizer_name = str(cfg["train"].get("optimizer", "adamw")).lower()
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["train"].get("backbone_lr", cfg["train"]["lr"])), "name": "backbone"},
            {"params": head_params, "lr": float(cfg["train"]["lr"]), "name": "head"},
        ],
        weight_decay=float(cfg["train"].get("weight_decay", 0.0)),
    )
    scheduler = build_scheduler(cfg, optimizer, train_loader)
    pos_weight = compute_pos_weight(cfg, train_loader, device)
    criterion = MultiTaskCriterion(cfg, pos_weight=pos_weight)
    use_fp16_scaler = bool(cfg["train"].get("amp", True)) and not bool(cfg["train"].get("bf16", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)
    teacher_model = build_teacher_model(cfg, device, rank)
    model_ema = build_model_ema(model, cfg, rank)

    model = maybe_compile_model(model, cfg, rank)
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    best_ap = -1.0
    ema_best_ap = -1.0
    start_time = time()
    for epoch in range(1, int(cfg["train"]["epochs"]) + 1):
        loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, model_ema, teacher_model, device, cfg, epoch, rank)
        if distributed:
            dist.barrier()
        if rank == 0:
            metrics = evaluate(unwrap(model), val_loader, criterion, device, cfg, desc="valid")
            ema_metrics = evaluate(model_ema.module, val_loader, criterion, device, cfg, desc="valid_ema") if model_ema is not None else None
            message = f"epoch={epoch} train_loss={loss:.5f} val_loss={metrics['loss']:.5f} val_ap_any={metrics['ap_any']:.6f}"
            if ema_metrics is not None:
                message += f" ema_val_loss={ema_metrics['loss']:.5f} ema_val_ap_any={ema_metrics['ap_any']:.6f}"
            print(message)
            is_best = metrics["ap_any"] > best_ap
            current_best_ap = max(best_ap, metrics["ap_any"])
            ema_is_best = bool(ema_metrics is not None and ema_metrics["ap_any"] > ema_best_ap)
            ema_current_best_ap = max(ema_best_ap, ema_metrics["ap_any"]) if ema_metrics is not None else ema_best_ap
            ema_state = model_ema_state_dict(model_ema)
            ckpt = {
                "model": unwrap(model).state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "cfg": cfg,
                "epoch": epoch,
                "metrics": metrics,
            }
            if ema_state is not None:
                ckpt["model_ema"] = ema_state
                ckpt["ema_metrics"] = ema_metrics
            save_every = cfg["train"].get("save_every", 1)
            if save_every and epoch % int(save_every) == 0:
                save_checkpoint_pair(ckpt, out_dir / f"epoch_{epoch}.pt", out_dir / f"epoch_{epoch}_ema.pt" if ema_state is not None else None)
            if is_best:
                best_ap = metrics["ap_any"]
                save_checkpoint_pair(ckpt, out_dir / "best.pt")
            if ema_is_best:
                ema_best_ap = ema_metrics["ap_any"]
                save_ema_checkpoint(ckpt, out_dir / "best_ema.pt")
            if bool(cfg["train"].get("save_logs", True)):
                log_row = {
                    "epoch": epoch,
                    "train_loss": float(loss),
                    "val_loss": float(metrics["loss"]),
                    "val_ap_any": float(metrics["ap_any"]),
                    "best_ap_any": float(current_best_ap),
                    "is_best": bool(is_best),
                    "elapsed_sec": float(time() - start_time),
                }
                if ema_metrics is not None:
                    log_row.update(
                        {
                            "ema_val_loss": float(ema_metrics["loss"]),
                            "ema_val_ap_any": float(ema_metrics["ap_any"]),
                            "ema_best_ap_any": float(ema_current_best_ap),
                            "ema_is_best": bool(ema_is_best),
                        }
                    )
                log_row.update(get_lrs(optimizer))
                append_train_logs(out_dir, log_row)
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
