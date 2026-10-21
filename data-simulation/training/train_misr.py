import os
import pathlib
import sys
from typing import Literal, override

import cyclopts
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from sr_base.builtin.super_resolution.metrics import (
    BrightnessCorrectedMetric,
    ShiftCorrectedMetric,
    SrMetricsCalculator,
)
from sr_base.core.loggers import setup_experiment_logger
from sr_base.core.training import GenericImgToImgTask
from sr_base.core.transforms.tensor import match_mean_brightness
from sr_base.core.utils.misc import fetch, setup_experiment_utils
from torch import nn
from torch.nn.modules.loss import L1Loss
from torchrs.models import RAMS

from common import MLFLOW_SERVER_URI, make_visualization_callbacks_suite
from data_loaders.mus2 import MuS2DataModule
from data_loaders.proba_v import ProbaVMisrDataModule
from data_loaders.real_sr import RealSrDataModule
from data_loaders.sen2naip import Sen2NaipDataModule
from data_loaders.sen2venus_demo import Sen2VenusDemo, Sen2VenusDemoDataModule
from simulators import make_simulator
from tr_misr import TRNetFlex

# Training


sys.modules["pathlib._local"] = pathlib
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath


class MisrTask(GenericImgToImgTask):
    def __init__(
        self,
        model: nn.Module,
        simulator_model: nn.Module | None = None,
        simulator_leading: bool = False,
        simulator_leading_real: bool = False,
        simulate_on_eval: bool = False,
        lr: int = 1e-4,
    ):
        super().__init__(
            model=model,
            loss=ShiftCorrectedMetric(BrightnessCorrectedMetric(L1Loss()), mode="min"),
            lr=lr,
            input_key="lrs",
            target_key="hr",
            metrics=SrMetricsCalculator(),
        )
        self._simulator_model = simulator_model
        self._simulator_leading = simulator_leading
        self._simulator_leading_real = simulator_leading_real
        self._simulate_on_eval = simulate_on_eval

    @override
    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        pred = super().forward(tensor)
        return torch.stack([match_mean_brightness(p, t[0]) for (p, t) in zip(pred, tensor)])

    def simulate_lrs(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if batch["lrs"].ndim == 4:
            batch["lrs"] = batch["lrs"].unsqueeze(1)
            batch["lrs"] = batch["lrs"].repeat_interleave(9, dim=1)

        with torch.no_grad():
            lr_real = batch["lrs"][:, 0].clone()
            bs, num_lrs, c, h, w = batch["lrs"].shape

            for b in range(1, bs):
                hrs = torch.repeat_interleave(batch["hr"][b : b + 1], num_lrs, dim=0)
                batch["lrs"][b] = self._simulator_model(hrs)["y"]

                if self._simulator_leading:
                    lr_condition = torch.nn.functional.interpolate(batch["hr"][b : b + 1], scale_factor=1 / 3, mode="area")
                    batch["lrs"][b][0] = self._simulator_model(batch["hr"][b : b + 1], lr_condition)["y"][0]

                if self._simulator_leading_real:
                    batch["lrs"][b][0] = lr_real[b]

        return batch

    @override
    def training_step(self, train_batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        if self._simulator_model is not None:
            train_batch = self.simulate_lrs(train_batch)
        return super().training_step(train_batch, batch_idx)

    @override
    def _common_eval_step(
        self, eval_batch: dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int | None = None
    ) -> dict[str, torch.Tensor]:
        if self._simulator_model is not None and self._simulate_on_eval:
            eval_batch = self.simulate_lrs(eval_batch)
        return super()._common_eval_step(eval_batch, batch_idx, dataloader_idx)


class InterpolationMISRModel(nn.Module):
    def __init__(self, mode="bicubic", reduction: Literal["mean", "first"] = "mean"):
        super().__init__()
        self._mode = mode
        self._reduction = reduction

    def forward(self, lrs: torch.Tensor) -> torch.Tensor:
        sr = torch.stack(
            [
                torch.nn.functional.interpolate(lr_series, scale_factor=3, mode=self._mode, align_corners=False)
                for lr_series in lrs
            ],
        )

        if self._reduction == "mean":
            return sr.mean(dim=1)
        elif self._reduction == "first":
            return sr[:, 0]

        assert False, f"Unknown reduction method: {self._reduction}"


def main(
    run_name: str = "Train multi-image super-resolution",
    dataset_name: Literal["proba_v", "real_sr", "sen2naip", "mus2", "sen2venus_demo"] = "proba_v",
    *,
    data: Literal[
        "real", "simple_subpixel", "simple_wholepixel", "cvae_unet", "diffusion", "bsrgan_simulator", "bsrgan_plus_simulator"
    ] = "real",
    model: Literal["rams", "bicubic_first", "bicubic_mean", "tr_misr"] = "rams",
    naip_harmonize: bool = True,
    leading_img: bool = False,
    leading_img_real: bool = False,
    on_the_fly_simulation: bool = False,
    simulate_on_eval: bool = False,
    lr: float = 1e-4,
    epochs: int = 2000,
    simulator_ckpt_uri: str | None = None,
    simulator_generate: bool = True,
    model_ckpt_uri: str | None = None,
    remote_logging: bool = False,
    test_only: bool = False,
    batch_size_train: int = 8,
):
    setup_experiment_utils()
    logger_kind = "mlflow" if remote_logging else "filesystem"
    experiment_logger, default_root_dir, artifacts_dir = setup_experiment_logger(
        "Multi-image super-resolution", run_name, kind=logger_kind, tracking_uri=MLFLOW_SERVER_URI
    )

    experiment_logger.log_hyperparams(
        {
            "dataset_name": dataset_name,
            "model": model,
            "simulator_ckpt": simulator_ckpt_uri,
            "simulator_generate": simulator_generate,
            "model_ckpt": model_ckpt_uri,
            "naip_harmonize": naip_harmonize,
            "on_the_fly_simulation": on_the_fly_simulation,
        }
    )

    if data == "real":
        simulator = None
    else:
        simulator = make_simulator(
            kind=data,
            ckpt_uri=simulator_ckpt_uri,
            generate=simulator_generate,
            leading_img=leading_img,
            leading_img_real=leading_img_real,
            device="cuda",
        )

    if dataset_name == "proba_v":
        data_module = ProbaVMisrDataModule(
            simulator=simulator if not on_the_fly_simulation else None,
            leading_img=leading_img or leading_img_real,
            batch_size_train=batch_size_train,
        )
    elif dataset_name == "real_sr":
        data_module = RealSrDataModule(
            simulator=simulator if not on_the_fly_simulation else None,
            repeat_lr=True,
            batch_size_train=batch_size_train,
        )
    elif dataset_name == "sen2naip":
        data_module = Sen2NaipDataModule(
            simulator=simulator if not on_the_fly_simulation else None,
            harmonize=naip_harmonize,
            leading_img=leading_img or leading_img_real,
            batch_size_train=batch_size_train,
        )
    elif dataset_name == "mus2":
        data_module = MuS2DataModule()
    elif dataset_name == "sen2venus_demo":
        data_module = Sen2VenusDemoDataModule()
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    if model == "rams":
        model = RAMS()
    if model == "tr_misr":
        model = TRNetFlex(leading_img=leading_img or leading_img_real)
    if model == "bicubic_first":
        model = InterpolationMISRModel(mode="bicubic", reduction="first")
    elif model == "bicubic_mean":
        model = InterpolationMISRModel(mode="bicubic", reduction="mean")

    if model_ckpt_uri is not None:
        ckpt_path = fetch(model_ckpt_uri)
        model.load_state_dict(MisrTask.load_model_state_dict(ckpt_path, map_location="cpu", weights_only=False))

    model_module = MisrTask(
        model,
        simulator_model=simulator.model if on_the_fly_simulation else None,
        simulator_leading=leading_img,
        simulator_leading_real=leading_img_real,
        simulate_on_eval=simulate_on_eval,
        lr=lr,
    )

    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=12,
        callbacks=[
            ModelCheckpoint(monitor="validate_loss", mode="min", save_last=True, verbose=True, save_weights_only=True),
            *make_visualization_callbacks_suite(task="misr"),
        ],
        logger=experiment_logger,
        default_root_dir=default_root_dir,
    )

    experiment_logger.log_hyperparams(data_module.hparams)
    experiment_logger.log_hyperparams(model_module.hparams)

    if not test_only:
        trainer.fit(model_module, datamodule=data_module)
    trainer.test(model_module, datamodule=data_module)


if __name__ == "__main__":
    cyclopts.run(main)
