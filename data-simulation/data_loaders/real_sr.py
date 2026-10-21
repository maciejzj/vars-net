from collections.abc import Callable
from os import PathLike
from pathlib import Path
from typing import Literal, override

import numpy as np
import torch
from skimage import io
from skimage.transform import downscale_local_mean
from skimage.util import img_as_float32
from sr_base import logger
from sr_base.core.caching import DiskCacheBackend
from sr_base.core.data import (
    ALL_SPLITS,
    GenericDataModule,
    Split,
    make_random_subset_splits,
)
from sr_base.core.transforms.pipelining import (
    Apply,
    Enable,
    ForEach,
    TransformsPipeline,
)
from sr_base.core.utils.array import expect_img_array
from sr_base.core.utils.common import tensor_img_to_np_img
from torch.utils.data import Dataset
from torchvision.transforms import Grayscale, ToTensor


class RealSrDataset(Dataset):
    def __init__(
        self,
        data_root_path: str | PathLike,
        subset: Literal["Train", "Test"] = "Train",
        scale: Literal[2, 3, 4] = 3,
        transform: Callable | None = None,
    ):
        self._data_root_path = Path(data_root_path)
        self._subset = subset
        self._scale = scale
        self._transform = transform

        self.lr_img_paths: list[Path] = list(self._data_root_path.glob(f"*/{subset}/{scale}/*LR{scale}.png"))
        self.lr_img_paths.sort()

        if len(self.lr_img_paths) == 0:
            logger.warning("No samples found in the provided ProbaV dataset directory")
        else:
            logger.info(f"Found {len(self.lr_img_paths)} scenes in ProbaV dataset at {self._data_root_path}")

    def __len__(self) -> int:
        return len(self.lr_img_paths)

    @override
    def __getitem__(self, idx: int):
        lr_path = self.lr_img_paths[idx]
        hr_path = lr_path.parent / lr_path.name.replace(f"LR{self._scale}", f"HR")

        scene_name = hr_path.stem

        sample = {
            "lrs": io.imread(lr_path),
            "hr": io.imread(hr_path),
            "scene_name": scene_name,
        }

        if self._transform is not None:
            return self._transform(sample)
        return sample


class DownscaleLocalMean:
    def __init__(self, scale: int):
        self.scale = scale

    def __call__(self, img: np.ndarray) -> np.ndarray:
        expect_img_array(img, channels=3)
        return downscale_local_mean(img, (self.scale, self.scale, 1))


class Repeat:
    def __init__(self, repeats):
        self.repeats = repeats

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return torch.stack([tensor] * self.repeats, dim=0)


class RealSrDataModule(GenericDataModule):
    def __init__(self, batch_size_train: int = 8, repeat_lr: bool = False, simulator: Callable | None = None):
        fit_splits = make_random_subset_splits(
            RealSrDataset("./data/real_sr", subset="Train", scale=3),
            splits={Split.TRAIN: 0.8, Split.VALIDATE: 0.2},
        )
        test_split = RealSrDataset("./data/real_sr", subset="Test", scale=3)

        super().__init__(
            dataset={
                Split.TRAIN: fit_splits[Split.TRAIN],
                Split.VALIDATE: fit_splits[Split.VALIDATE],
                Split.TEST: test_split,
            },
            batch_size={
                Split.TRAIN: batch_size_train,
                Split.VALIDATE: 8,
                Split.TEST: 8,
            },
            transforms=dict.fromkeys(
                ALL_SPLITS,
                TransformsPipeline(
                    Apply(img_as_float32, to_each=("lrs", "hr")),
                    Apply(DownscaleLocalMean(scale=3), to="lrs"),
                    Apply(ToTensor(), to_each=("lrs", "hr")),
                    Apply(Grayscale(), to_each=("lrs", "hr")),
                    Enable(Apply(Repeat(repeats=9), to="lrs"), when=repeat_lr),
                ),
            ),
            patch_sizes=dict.fromkeys(
                ALL_SPLITS,
                {"lrs": (128, 128), "hr": (384, 384)},
            ),
            patch_transforms=dict.fromkeys(
                ALL_SPLITS,
                TransformsPipeline(
                    Enable(
                        TransformsPipeline(
                            Apply(tensor_img_to_np_img, to="hr"),
                            Apply(ForEach(tensor_img_to_np_img, reduction=np.stack), to="lrs"),
                            Apply(simulator, to_specified={("hr", "lrs"): "lrs"}),
                            Apply(ToTensor(), to="hr"),
                            Apply(ForEach(ToTensor(), reduction=torch.stack), to="lrs"),
                        ),
                        when=simulator is not None,
                    ),
                ),
            ),
            cache_backends=dict.fromkeys(ALL_SPLITS, DiskCacheBackend("real_sr_cache")),
            num_workers=0,
            warmup=True,
        )
