from __future__ import annotations

from pathlib import Path

import timm
import numpy as np
import torch
from safetensors.torch import load_file as load_safetensors
from torch import nn
from timm.models.vision_transformer import resample_abs_pos_embed

from .data import DEFECT_TYPES


def _resolve_model_cfg(model_cfg: dict) -> dict:
    resolved = dict(model_cfg)
    selected = resolved.get("backbone") or resolved.get("variant")
    if not selected:
        return resolved

    choices = resolved.get("choices", {})
    if selected not in choices:
        available = ", ".join(sorted(choices)) or "none"
        raise ValueError(f"Unknown model backbone '{selected}'. Available backbones: {available}")

    for key, value in choices[selected].items():
        resolved.setdefault(key, value)
    return resolved


class Dinov2RetailClassifier(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        model_cfg = _resolve_model_cfg(cfg["model"])
        image_size = int(cfg["data"]["image_size"])
        checkpoint = model_cfg.get("checkpoint")
        create_kwargs = {
            "pretrained": bool(model_cfg.get("pretrained", False)) and not checkpoint,
            "num_classes": 0,
        }
        if bool(model_cfg.get("pass_img_size", True)):
            create_kwargs["img_size"] = image_size
        self.backbone = timm.create_model(model_cfg["name"], **create_kwargs)
        if checkpoint:
            self._load_backbone_checkpoint(checkpoint)

        feature_dim = int(getattr(self.backbone, "num_features", 768))
        hidden_dim = int(model_cfg.get("hidden_dim", 512))
        dropout = float(model_cfg.get("dropout", 0.0))
        self.use_references = bool(cfg.get("data", {}).get("use_references", False))
        input_dim = feature_dim * 4 if self.use_references else feature_dim
        self.neck = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.any_head = nn.Linear(hidden_dim, 1)
        self.severity_head = nn.Linear(hidden_dim, 3)
        self.defect_type_head = nn.Linear(hidden_dim, len(DEFECT_TYPES))

        if bool(model_cfg.get("freeze_backbone", False)):
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def forward(
        self,
        image: torch.Tensor,
        references: torch.Tensor | None = None,
        reference_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_feat = self.encode(image)
        if not self.use_references:
            return self.classify(query_feat)

        if references is None or reference_mask is None:
            raise ValueError("references and reference_mask are required when data.use_references is true")
        bsz, nref = references.shape[:2]
        if nref > 0 and bool(reference_mask.any()):
            flat_refs = references.flatten(0, 1)
            ref_feat = self.encode(flat_refs).view(bsz, nref, -1)
            weights = reference_mask.to(ref_feat.dtype).unsqueeze(-1)
            denom = weights.sum(dim=1).clamp_min(1.0)
            ref_mean = (ref_feat * weights).sum(dim=1) / denom
        else:
            ref_mean = torch.zeros_like(query_feat)
        # If references are unavailable, this becomes a query-only classifier with zero difference terms.
        has_ref = reference_mask.any(dim=1, keepdim=True).to(query_feat.dtype)
        ref_mean = ref_mean * has_ref
        diff = torch.abs(query_feat - ref_mean) * has_ref
        prod = query_feat * ref_mean * has_ref
        features = torch.cat([query_feat, ref_mean, diff, prod], dim=1)
        return self.classify(features)

    def classify(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.neck(features)
        return {
            "any": self.any_head(hidden).squeeze(1),
            "severity": self.severity_head(hidden),
            "defect_type": self.defect_type_head(hidden),
        }

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.forward_features(x)
        if isinstance(tokens, dict):
            if "x_norm_clstoken" in tokens:
                return tokens["x_norm_clstoken"]
            tokens = tokens.get("x", tokens.get("last_hidden_state"))
        if hasattr(self.backbone, "forward_head"):
            return self.backbone.forward_head(tokens, pre_logits=True)
        if tokens.ndim == 2:
            return tokens
        return tokens[:, 0]

    def _load_backbone_checkpoint(self, checkpoint: str | Path) -> None:
        checkpoint = Path(checkpoint)
        if checkpoint.suffix == ".safetensors":
            state = load_safetensors(str(checkpoint), device="cpu")
        else:
            state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        cleaned = {}
        for key, value in state.items():
            key = key.removeprefix("module.").removeprefix("backbone.")
            if key == "register_tokens":
                key = "reg_token"
            cleaned[key] = value
        if "pos_embed" in cleaned and cleaned["pos_embed"].shape != self.backbone.pos_embed.shape:
            src = cleaned["pos_embed"]
            dst = self.backbone.pos_embed
            src_tokens = int(src.shape[1])
            dst_tokens = int(dst.shape[1])
            src_grid_tokens = int(src_tokens**0.5) ** 2
            dst_grid_tokens = int(np.prod(self.backbone.patch_embed.grid_size))
            src_prefix_tokens = src_tokens - src_grid_tokens
            dst_prefix_tokens = dst_tokens - dst_grid_tokens
            if src_prefix_tokens == 1 and dst_prefix_tokens == 0 and getattr(self.backbone, "no_embed_class", False):
                src = src[:, 1:]
                src_prefix_tokens = 0
            cleaned["pos_embed"] = resample_abs_pos_embed(
                src,
                new_size=list(self.backbone.patch_embed.grid_size),
                num_prefix_tokens=max(src_prefix_tokens, dst_prefix_tokens, 0),
            )
        incompatible = self.backbone.load_state_dict(cleaned, strict=False)
        missing = [k for k in incompatible.missing_keys if not k.startswith("head.")]
        if missing:
            print(f"Backbone checkpoint missing {len(missing)} keys; first keys: {missing[:5]}")
        if incompatible.unexpected_keys:
            print(f"Backbone checkpoint unexpected {len(incompatible.unexpected_keys)} keys; first keys: {incompatible.unexpected_keys[:5]}")
