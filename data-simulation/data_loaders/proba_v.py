from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from skimage.exposure import rescale_intensity
from skimage.transform import resize
from sr_base.builtin.super_resolution.datasets.proba_v import (
    PROBA_V_MAX_VAL,
    ProbaVBand,
    ProbaVDataset,
    ProbaVSubset,
)
from sr_base.builtin.super_resolution.transforms import RegisterLrToHr, register_img
from sr_base.core.caching import DiskCacheBackend
from sr_base.core.data import ALL_SPLITS, GenericDataModule, Split
from sr_base.core.transforms.array import ChooseImgsBasedOnMasks, RescaleIntensity
from sr_base.core.transforms.common import TakeFirstN
from sr_base.core.transforms.pipelining import (
    Apply,
    Drop,
    Enable,
    ForEach,
    TransformsPipeline,
)
from sr_base.core.transforms.tensor import Shuffle
from sr_base.core.utils.array import expect_img_array
from torchvision.transforms import ToTensor

# Extra transforms


class RegisterHrsToLr:
    "For a dataset with single HR and multiple LRs (e.g. Proba-V), repeat HR and register each copy to corresponding LR."

    def __call__(self, lrs: np.ndarray, hr: np.ndarray) -> np.ndarray:
        expect_img_array(hr, ndim=3)
        expect_img_array(lrs, ndim=4)

        n, lr_h, lr_w, c = lrs.shape
        hr_h, hr_w, c = hr.shape

        lr_hr_scale = resize(lrs, (n, hr_h, hr_w, c), order=1)
        hrs = np.repeat(hr[None, ...], n, axis=0)

        for i in range(n):
            hrs[i] = register_img(hrs[i], lrs[i], force_wholepixel=True)

        return hrs


class PickRandomLrHrPair:
    "For a dataset where each sample contains multiple LRs and a single HR, pick a random LR-HR pair for training."

    def __call__(self, lrs: torch.Tensor, hr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, *_ = lrs.shape
        idx = torch.randint(0, n, (1,)).item()
        return lrs[idx], hr[idx]


# Pipelines and DataModules

## Data simulation


def make_simulation_transforms_pipeline() -> TransformsPipeline:
    return TransformsPipeline(
        Apply(
            partial(rescale_intensity, in_range=(0, PROBA_V_MAX_VAL), out_range=np.float32),
            to_each=("lrs", "hr"),
        ),
        Apply(RegisterHrsToLr(), to_specified={("lrs", "hr"): "hr"}),
        Drop(("lr_qms", "hr_qm", "lr_paths", "hr_path", "lr_qm_paths", "hr_qm_path")),
        Apply(ForEach(ToTensor(), reduction=torch.stack), to_each=("lrs", "hr")),
    )


class ProbaVSimulationDataModule(GenericDataModule):
    def __init__(self, batch_size_train: int = 24, splits_file: Path = Path("data/proba_v_simulator_train_splits.yaml")):

        common_pipeline = make_simulation_transforms_pipeline()
        pick_random_hr_lr_pair_pipeline = TransformsPipeline(
            Apply(PickRandomLrHrPair(), to_specified={("lrs", "hr"): ("lrs", "hr")})
        )
        pick_first_hr_lr_pair_pipeline = TransformsPipeline(
            Apply(TakeFirstN(1), to_each=("lrs", "hr")), Apply(lambda x: x.squeeze(0), to_each=("lrs", "hr"))
        )

        super().__init__(
            dataset=ProbaVDataset(Path("data/proba_v"), subset=ProbaVSubset.TRAIN, bandset=ProbaVBand.NIR),
            splits=splits_file,
            batch_size={
                Split.TRAIN: batch_size_train,
                Split.VALIDATE: 8,
                Split.TEST: 8,
            },
            cache_backends=dict.fromkeys(ALL_SPLITS, DiskCacheBackend("proba_v_simulator_train_cache")),
            transforms={
                Split.TRAIN: make_simulation_transforms_pipeline(),
                Split.VALIDATE: common_pipeline | pick_first_hr_lr_pair_pipeline,
                Split.TEST: common_pipeline | pick_first_hr_lr_pair_pipeline,
            },
            # Random LR for training
            augmentations={Split.TRAIN: pick_random_hr_lr_pair_pipeline},
            train_shuffle=True,
            num_workers=8,
            persistent_workers=True,
            warmup=True,
        )


## MISR training


def make_misr_pipeline(
    simulator: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None, leading_img: bool = False
) -> TransformsPipeline:
    # TODO: Reconsider whether choosing 9 best images is consitent with simulation process here
    return TransformsPipeline(
        Apply(RescaleIntensity(in_range=(0, PROBA_V_MAX_VAL), out_range=np.float32), to_each=("lrs", "hr")),
        Enable(Apply(ChooseImgsBasedOnMasks(num=9), to_all=("lrs", "lr_qms")), when=not leading_img),
        Apply(TakeFirstN(9), to_each=("lrs", "lr_qms")),
        Enable(Apply(simulator, to_specified={("hr", "lrs"): "lrs"}), when=simulator is not None),
        Apply(RegisterLrToHr(domain="lr", multiple_lrs=True), to_specified={("lrs", "hr"): "lrs"}),
        Drop(("lr_qms", "hr_qm", "lr_paths", "hr_path", "lr_qm_paths", "hr_qm_path")),
        Apply(ForEach(ToTensor(), reduction=torch.stack), to="lrs"),
        Apply(ToTensor(), to="hr"),
    )


class ProbaVMisrDataModule(GenericDataModule):
    def __init__(
        self,
        data_dir: Path = Path("data/proba_v"),
        batch_size_train: int = 8,
        simulator: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        leading_img: bool = False,
    ):
        super().__init__(
            dataset=ProbaVDataset(
                data_dir,
                subset=ProbaVSubset.TRAIN,
                bandset=ProbaVBand.NIR,
                leading_ids_path=Path("data/proba_v_nir_leading_lrs.json") if leading_img else None,
            ),
            splits=Path("data/proba_v_misr_train_splits.yaml"),
            batch_size={
                Split.TRAIN: batch_size_train,
                Split.VALIDATE: 8,
                Split.TEST: 8,
            },
            cache_backends=dict.fromkeys(ALL_SPLITS, DiskCacheBackend("proba_v_misr_train_cache")),
            transforms={
                Split.TRAIN: make_misr_pipeline(simulator, leading_img=leading_img),
                Split.VALIDATE: make_misr_pipeline(leading_img=leading_img),
                Split.TEST: make_misr_pipeline(leading_img=leading_img),
            },
            augmentations={
                Split.TRAIN: Apply(Shuffle(along_dim=0, from_idx=1 if leading_img else 0), to="lrs"),
            },
            train_shuffle=True,
            # NOTE: Simulators may use CUDA; which leads to issues with multiple workers
            num_workers=0,
            warmup=True,
        )
