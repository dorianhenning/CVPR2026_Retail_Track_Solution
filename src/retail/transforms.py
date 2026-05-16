from __future__ import annotations

from timm.data.auto_augment import rand_augment_transform
from torchvision import transforms


def build_transform(image_size: int, train: bool, aug_cfg: dict) -> transforms.Compose:
    ops = [transforms.Resize((image_size, image_size), antialias=True)]
    if train:
        hflip = float(aug_cfg.get("hflip", 0.0))
        vflip = float(aug_cfg.get("vflip", 0.0))
        if hflip > 0:
            ops.append(transforms.RandomHorizontalFlip(p=hflip))
        if vflip > 0:
            ops.append(transforms.RandomVerticalFlip(p=vflip))
        auto_augment = aug_cfg.get("auto_augment")
        if auto_augment:
            aa_params = {"translate_const": int(image_size * 0.45), "img_mean": (124, 116, 104)}
            ops.append(rand_augment_transform(auto_augment, aa_params))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transforms.Compose(ops)
