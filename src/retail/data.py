from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


DEFECT_TYPES = [
    "penetration",
    "deformation",
    "actuation",
    "deconstruction",
    "spillage",
    "superficial",
    "missing_unit",
]
DEFECT_TYPE_TO_ID = {name: idx for idx, name in enumerate(DEFECT_TYPES)}
DEFECT_TYPE_TO_ID["missing unit"] = DEFECT_TYPE_TO_ID["missing_unit"]


class KaputtRetailDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        subset: str,
        transform,
        image_key: str = "query_image",
        reference_key: str = "reference_image",
        use_references: bool = False,
        max_references: int = 3,
        labeled: bool = True,
    ) -> None:
        self.root = Path(root)
        self.subset = subset
        self.transform = transform
        self.image_key = image_key
        self.reference_key = reference_key
        self.use_references = use_references
        self.max_references = max_references
        self.labeled = labeled

        self.query = pd.read_parquet(self.root / f"query-{subset}.parquet").reset_index(drop=True)
        ref_path = self.root / f"reference-{subset}.parquet"
        if self.use_references and ref_path.exists():
            ref = pd.read_parquet(ref_path)
            self.references = {
                item_id: group[reference_key].astype(str).tolist()
                for item_id, group in ref.groupby("item_identifier", sort=False)
                if reference_key in group
            }
        else:
            self.references = {}

    def __len__(self) -> int:
        return len(self.query)

    def __getitem__(self, idx: int) -> dict:
        row = self.query.iloc[idx]
        image = self._load_image(row[self.image_key])

        label = float(bool(row.defect)) if self.labeled and "defect" in row else 0.0
        severity = self._severity_label(row) if self.labeled else 0
        defect_types = self._defect_type_labels(row) if self.labeled else torch.zeros(len(DEFECT_TYPES), dtype=torch.float32)
        sample = {
            "image": image,
            "target": torch.tensor(label, dtype=torch.float32),
            "severity": torch.tensor(severity, dtype=torch.long),
            "defect_types": defect_types,
            "capture_id": str(row.capture_id),
        }
        if self.use_references:
            refs, ref_mask = self._load_references(str(row.item_identifier), image.shape)
            sample["references"] = refs
            sample["reference_mask"] = ref_mask
        return sample

    def _load_image(self, rel_path: str) -> torch.Tensor:
        path = self.root / str(rel_path)
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))

    def _severity_label(self, row) -> int:
        if not bool(getattr(row, "defect", False)):
            return 0
        return 2 if bool(getattr(row, "major_defect", False)) else 1

    def _defect_type_labels(self, row) -> torch.Tensor:
        labels = torch.zeros(len(DEFECT_TYPES), dtype=torch.float32)
        raw_types = str(getattr(row, "defect_types", "") or "")
        for defect_type in raw_types.split(","):
            defect_type = defect_type.strip()
            if defect_type in DEFECT_TYPE_TO_ID:
                labels[DEFECT_TYPE_TO_ID[defect_type]] = 1.0
        return labels

    def _load_references(self, item_identifier: str, image_shape: torch.Size) -> tuple[torch.Tensor, torch.Tensor]:
        refs = torch.zeros((self.max_references, *image_shape), dtype=torch.float32)
        mask = torch.zeros(self.max_references, dtype=torch.bool)

        rel_paths = self.references.get(item_identifier, [])[: self.max_references]
        loaded = []
        for rel_path in rel_paths:
            path = self.root / str(rel_path)
            if path.exists():
                loaded.append(self._load_image(str(rel_path)))
        if loaded:
            n = min(len(loaded), self.max_references)
            refs[:n] = torch.stack(loaded[:n])
            mask[:n] = True
        return refs, mask
