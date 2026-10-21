from functools import partial
from os import PathLike
from pathlib import Path
from typing import Callable, Literal, override

import cv2
import numpy as np
import opensr_degradation
from sr_base.core.transforms.tensor import Shuffle
import torch
from skimage import io
from sr_base.core.caching import DiskCacheBackend
from sr_base.core.data import ALL_SPLITS, GenericDataModule, Split
from sr_base.core.transforms.array import RescaleIntensity, crop_to_size, register_img
from sr_base.core.transforms.common import Pick
from sr_base.core.transforms.pipelining import (
    Apply,
    Breakpoint,
    Enable,
    ForEach,
    TransformsPipeline,
)
from sr_base.core.utils.array import expect_img_array
from sr_base.core.utils.common import tensor_img_to_np_img
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor

from data_loaders.real_sr import Repeat

SEN2NAIP_HR_NAIP_MAX_VAL = 255
SEN2NAIP_LR_SEN2_MAX_VAL = 10000


SEN2NAIP_LR_SIZE = (121, 121)
SEN2NAIP_HR_SIZE = (484, 484)


class Sen2NaipDataset(Dataset):
    def __init__(
        self,
        data_root_path: str | PathLike,
        kind: Literal["cross_sensor", "synthetic"],
        transform: Callable | None = None,
    ):
        self._data_root_path = Path(data_root_path)
        self._kind = kind
        self._transforms = transform

        if kind == "cross_sensor":
            self._sample_paths = list((self._data_root_path / "cross-sensor").glob("ROI*"))
        elif kind == "synthetic":
            self._sample_paths = []
            self._sample_paths += list((self._data_root_path / "synthetic").glob("synthetic*/ROI*/early"))
            self._sample_paths += list((self._data_root_path / "synthetic").glob("synthetic*/ROI*/late"))
        else:
            assert False, f"Unknown kind: {self._kind}"

        self._sample_paths.sort()

    def __len__(self) -> int:
        return len(self._sample_paths)

    @override
    def __getitem__(self, idx: int):
        sample_path = self._sample_paths[idx]

        if self._kind == "cross_sensor":
            sample = {
                "lrs": io.imread(sample_path / "lr.tif"),
                "hr": io.imread(sample_path / "hr.tif"),
                "scene_name": sample_path.stem,
            }
        elif self._kind == "synthetic":
            hr_paths = list(sample_path.glob("*.tif"))
            assert len(hr_paths) == 1
            hr_path = hr_paths[0]

            roi_name, time_name = sample_path.parent.stem, sample_path.stem

            sample = {
                "hr": io.imread(hr_path),
                "scene_name": f"{roi_name}_{time_name}",
            }
        else:
            assert False, f"Unknown kind: {self._kind}"

        if self._transforms is not None:
            return self._transforms(sample)
        return sample


class DownsizeInterArea:
    def __init__(self, factor: int | float):
        self._factor = factor

    def __call__(self, img: np.ndarray) -> np.ndarray:
        expect_img_array(img, ndim=3)
        h, w, c = img.shape
        output_shape = (int(w // self._factor), int(h // self._factor))
        resized = cv2.resize(img, output_shape, interpolation=cv2.INTER_AREA)
        # OpenCV removes the channel dimension when resizing a single-channel image, so we need to add it back.
        if c == 1:
            resized = np.expand_dims(resized, axis=-1)
        return resized


class RegisterHrToLr:
    "For a dataset with single HR and single LR (e.g. Sen-2 NAIP), register HR to LR."

    def __call__(self, lr: np.ndarray, hr: np.ndarray) -> np.ndarray:
        expect_img_array(hr, lr, ndim=3)
        return register_img(hr, lr, force_wholepixel=True)


class Naip2Sen2Harmonizer:
    def __init__(self):
        self._model = opensr_degradation.pipe(
            sensor="naip_d",
            add_noise=True,
            params={
                "reflectance_method": [
                    "vae_histogram_matching",
                ],
                "noise_method": "gaussian_noise",
                "device": "cuda",
                "seed": 42,
                "percentiles": [50],
                "vae_reflectance_model": opensr_degradation.naip_vae_model("cuda"),
                "unet_reflectance_model": opensr_degradation.naip_unet_model("cuda"),
            },
        )

    def __call__(self, img: np.ndarray) -> np.ndarray:
        lrs, hrs = self._model.forward(torch.from_numpy(img).moveaxis(-1, 0))
        return hrs[0].moveaxis(0, -1).cpu().numpy()


class Sen2NaipDataModule(GenericDataModule):
    def __init__(
        self,
        kind: Literal["cross_sensor", "synthetic"] = "cross_sensor",
        data_root_path: str | PathLike = Path("./data/sen2naip"),
        batch_size_train: int = 8,
        harmonize: bool = False,
        simulator: Callable | None = None,
        leading_img: bool = False,
    ):
        super().__init__(
            dataset=Sen2NaipDataset(data_root_path, kind),
            batch_size={
                Split.TRAIN: batch_size_train,
                Split.VALIDATE: 8,
                Split.TEST: 8,
            },
            splits=Path("data/sen2naip_cross_sensor_splits.yaml"),
            transforms=dict.fromkeys(
                ALL_SPLITS,
                TransformsPipeline(
                    Apply(RescaleIntensity(in_range=(0, SEN2NAIP_LR_SEN2_MAX_VAL), out_range=np.float32), to="lrs"),
                    Apply(RescaleIntensity(in_range=(0, SEN2NAIP_HR_NAIP_MAX_VAL), out_range=np.float32), to="hr"),
                    Enable(Apply(Naip2Sen2Harmonizer(), to="hr"), when=harmonize),
                    Apply(Pick(idx=-1, dim=-1, squeeze=False), to_each=("lrs", "hr")),  # Pick the last band (NIR)
                    Apply(RegisterHrToLr(), to_specified={("lrs", "hr"): "hr"}),
                    Apply(partial(crop_to_size, size=(120, 120), distribute="on_end"), to="lrs"),
                    Apply(partial(crop_to_size, size=(480, 480), distribute="on_end"), to="hr"),
                    Apply(DownsizeInterArea(4 / 3), to="hr"),  # Resize HR to be 3x LR
                    Apply(ToTensor(), to_each=("lrs", "hr")),
                    Enable(
                        TransformsPipeline(
                            Apply(Repeat(repeats=9), to="lrs"),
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
            cache_backends={
                Split.TRAIN: DiskCacheBackend("sen2naip_train"),
                Split.VALIDATE: DiskCacheBackend("sen2naip_validate"),
                Split.TEST: DiskCacheBackend("sen2naip_test"),
            },
            # Harmonizer is saved using torchscript and cannot be pickled, thus its state cannot be cached.
            augmentations={
                Split.TRAIN: Apply(Shuffle(along_dim=0, from_idx=1 if leading_img else 0), to="lrs"),
            },
            cache_dataset_state=False,
            num_workers=0,
            warmup=True,
        )
