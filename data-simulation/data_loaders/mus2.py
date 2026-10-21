"""Constants, datasets, and lightning data modules for MuS2 dataset."""

from enum import Enum
from pathlib import Path
from typing import Any, Callable, TypeAlias

import numpy as np
from sr_base.builtin.super_resolution.transforms import RegisterLrToHr
from sr_base.core.caching import DiskCacheBackend
from sr_base.core.data import ALL_SPLITS, GenericDataModule, Split
from sr_base.core.transforms.array import RescaleIntensity
from sr_base.core.transforms.common import TakeFirstN
from sr_base.core.transforms.pipelining import Apply, Breakpoint, ForEach, TransformsPipeline
import torch
from skimage import io
from sr_base.core.utils.array import NP_NDIMG_CH_IDX
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

MUS2_LR_S2_BIT_DEPTH = 14
MUS2_HR_WV2_BIT_DEPTH = 8

MUS2_LR_S2_MAX_VAL = 2**MUS2_LR_S2_BIT_DEPTH - 1
MUS2_HR_WV2_MAX_VAL = 2**MUS2_HR_WV2_BIT_DEPTH - 1

MUS2_LR_S2_NATIVE_DTYPE = np.uint16
MUS2_HR_WV2_NATIVE_DTYPE = np.uint8

MUS2_MIN_NUM_LRS = 14
MUS2_NUM_CHANNELS = 1


class Sentinel2Band(Enum):
    B1 = "b1"
    B2 = "b2"
    B3 = "b3"
    B4 = "b4"
    B5 = "b5"
    B6 = "b6"
    B7 = "b7"
    B8 = "b8"
    B8A = "b8a"
    B9 = "b9"
    B10 = "b10"
    B11 = "b11"
    B12 = "b12"


class WorldView2Band(Enum):
    B0 = "mul_band_0"
    B1 = "mul_band_1"
    B2 = "mul_band_2"
    B3 = "mul_band_3"
    B4 = "mul_band_4"
    B5 = "mul_band_5"
    B6 = "mul_band_6"
    B7 = "mul_band_7"


SENTINEL2_WORLD_VIEW2_BAND_PAIRS: dict[Sentinel2Band, WorldView2Band] = {
    Sentinel2Band.B2: WorldView2Band.B1,
    Sentinel2Band.B3: WorldView2Band.B2,
    Sentinel2Band.B4: WorldView2Band.B4,
    Sentinel2Band.B8: WorldView2Band.B6,
}

MUS2_SENTINEL2_LR_GSD_M: dict[Sentinel2Band, int] = {
    Sentinel2Band.B1: 60,
    Sentinel2Band.B2: 10,
    Sentinel2Band.B3: 10,
    Sentinel2Band.B4: 10,
    Sentinel2Band.B5: 20,
    Sentinel2Band.B6: 20,
    Sentinel2Band.B7: 20,
    Sentinel2Band.B8: 10,
    Sentinel2Band.B8A: 20,
    Sentinel2Band.B9: 60,
    Sentinel2Band.B10: 60,
    Sentinel2Band.B11: 20,
    Sentinel2Band.B12: 20,
}

# MuS2 version of WorldView-2 is downsized
MUS2_WORLD_VIEW2_HR_GSD_M = 3.3


RawMuS2SampleT: TypeAlias = dict[str, np.ndarray | str]


class MuS2Dataset(Dataset):
    def __init__(
        self,
        data_root_path: Path,
        bandset: Sentinel2Band,
        transform: Callable[[RawMuS2SampleT], dict[str, Any]] | None = None,
    ):
        if bandset not in SENTINEL2_WORLD_VIEW2_BAND_PAIRS:
            raise ValueError(
                f"Selected Sentinel 2 band: {bandset} has no matching WorldView-2 band, "
                f"choose from: {SENTINEL2_WORLD_VIEW2_BAND_PAIRS.keys()}"
            )

        self._data_root_path = data_root_path
        self._sentinel_bandset = bandset
        self._transform = transform
        self._scene_names = sorted(path.stem for path in self._data_root_path.glob("*2AS*"))

    def __len__(self):
        return len(self._scene_names)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        scene_name = self._scene_names[idx]
        lrs_paths = self.get_path_to_lrs(scene_name)
        hr_path = self.get_path_to_hr(scene_name)

        assert all(lr_path.is_file() for lr_path in lrs_paths), lrs_paths
        assert hr_path.is_file(), hr_path

        sample: dict[str, Any] = {"scene_name": scene_name}
        sample["lrs"] = np.stack([np.expand_dims(io.imread(path), NP_NDIMG_CH_IDX) for path in lrs_paths])
        sample["hr"] = np.expand_dims(io.imread(hr_path), NP_NDIMG_CH_IDX)

        if self._transform is not None:
            sample = self._transform(sample)

        return sample

    @property
    def scene_names(self) -> list[str]:
        return self._scene_names

    def get_path_to_lrs(self, scene_name: str) -> list[Path]:
        """Get the list of paths to LR imgs in a scene in alphabetical order."""
        lrs_dir = self._data_root_path / scene_name / self._sentinel_bandset.value / "lrs"
        return sorted(list(lrs_dir.glob("S2*.jp2")))

    def get_path_to_hr(self, scene_name: str) -> Path:
        hr_dir = self._data_root_path / scene_name / "hr_resized"
        return hr_dir / f"{SENTINEL2_WORLD_VIEW2_BAND_PAIRS[self._sentinel_bandset].value}.tiff"


class MuS2DataModule(GenericDataModule):
    def __init__(
        self,
        bandset: Sentinel2Band = Sentinel2Band.B8,
        batch_size_train: int = 8,
    ):
        super().__init__(
            dataset=MuS2Dataset(Path("data/mus2"), bandset=bandset),
            batch_size=batch_size_train,
            splits={
                Split.TRAIN: 0.7,
                Split.VALIDATE: 0.15,
                Split.TEST: 0.15,
            },
            transforms=dict.fromkeys(
                ALL_SPLITS,
                TransformsPipeline(
                    Apply(TakeFirstN(9), to="lrs"),
                    Apply(RescaleIntensity(in_range=(0, MUS2_LR_S2_MAX_VAL), out_range=np.float32), to="lrs"),
                    Apply(RescaleIntensity(in_range=(0, MUS2_HR_WV2_MAX_VAL), out_range=np.float32), to="hr"),
                    Apply(RegisterLrToHr(domain="lr", multiple_lrs=True), to_specified={("lrs", "hr"): "lrs"}),
                    Apply(ForEach(ToTensor(), reduction=torch.stack), to="lrs"),
                    Apply(ToTensor(), to="hr"),
                ),
            ),
            patch_sizes=dict.fromkeys(
                ALL_SPLITS,
                {"lrs": (128, 128), "hr": (384, 384)},
            ),
            cache_backends=dict.fromkeys(ALL_SPLITS, DiskCacheBackend("mus2_cache")),
            num_workers=0,
            warmup=True,
        )

