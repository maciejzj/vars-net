from pathlib import Path
from typing import Callable, Optional

import numpy as np
import skimage
import torch
from skimage import io
from sr_base.builtin.super_resolution.transforms import RegisterLrToHr
from sr_base.core.data import ALL_SPLITS, DiskCacheBackend, GenericDataModule, Split
from sr_base.core.transforms.array import RescaleIntensity
from sr_base.core.transforms.pipelining import Apply, ForEach, TransformsPipeline
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor


class Sen2VenusDemo(Dataset):
    def __init__(self):
        self._root = Path("data/sen2venus")

    def __len__(self) -> int:
        return 1

    def __getitem__(self, idx: int):
        scene_dir = self._root / "SUDOUE-2_31TCH_349705_4793600"
        lrs_dir = scene_dir / "LR"
        hr_path = scene_dir / "HR.tif"

        lrs = np.stack([np.expand_dims(io.imread(lr_path), -1) for lr_path in sorted(list(lrs_dir.glob("*.tif")))], axis=0)
        hr = np.expand_dims(io.imread(hr_path), -1)
        scene_name = scene_dir.name
        hr = skimage.transform.resize(hr, (384, 384), preserve_range=True, order=0).astype(np.float32)
        return {
            "lrs": lrs,
            "hr": hr,
            "scene_name": scene_name,
        }


class Sen2VenusDemoDataModule(GenericDataModule):
    def __init__(self):
        super().__init__(
            dataset=Sen2VenusDemo(),
            batch_size=1,
            splits={
                Split.TRAIN: 0,
                Split.VALIDATE: 0,
                Split.TEST: 1,
            },
            transforms=dict.fromkeys(
                ALL_SPLITS,
                TransformsPipeline(
                    Apply(RescaleIntensity(in_range=(0, 10_000), out_range=np.float32), to="lrs"),
                    Apply(RescaleIntensity(in_range=(0, 10_000), out_range=np.float32), to="hr"),
                    Apply(RegisterLrToHr(domain="lr", multiple_lrs=True), to_specified={("lrs", "hr"): "lrs"}),
                    Apply(ForEach(ToTensor(), reduction=torch.stack), to="lrs"),
                    Apply(ToTensor(), to="hr"),
                ),
            ),
            cache_backends=dict.fromkeys(ALL_SPLITS, DiskCacheBackend("sen2venus_demo_cache")),
            num_workers=0,
            warmup=True,
        )
