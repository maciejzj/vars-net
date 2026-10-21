import os
import pathlib
import sys
from typing import Literal, override

import cyclopts
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from sr_base.builtin.super_resolution.metrics import Lpips, SrMetricsCalculator
from sr_base.core.loggers import setup_experiment_logger
from sr_base.core.training import GenericImgToImgTask
from sr_base.core.utils.misc import fetch, setup_experiment_utils
from sr_base.core.utils.tensor import load_model_partial_state_dict

from common import MLFLOW_SERVER_URI, make_visualization_callbacks_suite
from data_loaders.proba_v import ProbaVSimulationDataModule
from data_loaders.real_sr import RealSrDataModule
from data_loaders.sen2naip import Sen2NaipDataModule
from models import CVAEUNet, UNet

# Losses

sys.modules["pathlib._local"] = pathlib
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath


class SobelLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        gx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        gy = gx.t()
        self.register_buffer("kx", gx.view(1, 1, 3, 3))
        self.register_buffer("ky", gy.view(1, 1, 3, 3))

    def _sobel(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = torch.nn.functional.conv2d(x, self.kx)
        gy = torch.nn.functional.conv2d(x, self.ky)
        return torch.sqrt(gx**2 + gy**2 + 1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mag_p = self._sobel(pred)
        mag_t = self._sobel(target)
        return torch.nn.functional.l1_loss(mag_p, mag_t)


class ImageSimilairtyLoss(torch.nn.Module):
    def __init__(self, l1_weight: float = 1.0, lpips_weight: float = 0.1, sobel_weight: float = 0.1):
        super().__init__()
        self.l1_weight = l1_weight
        self.lspips_weight = lpips_weight
        self.sobel_weight = sobel_weight
        self.lpips = Lpips(auto_reset=True)
        self.sobel = SobelLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1_loss = torch.nn.functional.l1_loss(pred, target)
        lpips_loss = self.lpips(pred, target)
        sobel_loss = self.sobel(pred, target)
        return self.l1_weight * l1_loss + self.lspips_weight * lpips_loss + self.sobel_weight * sobel_loss


def kl_divergence(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    mu_prior: torch.Tensor | None = None,
    log_var_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    if mu_prior is None:
        mu_prior = torch.zeros_like(mu)
    if log_var_prior is None:
        log_var_prior = torch.zeros_like(log_var)

    var = torch.exp(log_var)
    var_prior = torch.exp(log_var_prior)
    eps = torch.finfo(mu.dtype).eps

    kl_elem = 0.5 * ((log_var_prior - log_var) + (var + (mu - mu_prior).pow(2)) / (var_prior + eps) - 1.0)
    return kl_elem.sum(dim=1).mean()


# Tasks


class CVAETask(GenericImgToImgTask):
    def __init__(
        self,
        model: torch.nn.Module,
        lr: float = 1e-3,
        dropout_ramp_epochs: int | None = None,
        beta_weight: float = 0.01,
        l1_weight: float = 1.0,
        lpips_weight: float = 1.0,
        sobel_weight: float = 1.0,
    ):
        super().__init__(
            model=model,
            loss=ImageSimilairtyLoss(l1_weight=l1_weight, lpips_weight=lpips_weight, sobel_weight=sobel_weight),
            lr=lr,
            input_key=("hr", "lrs"),
            pred_key=("y", "mu", "log_var"),
            target_key="lrs",
            metrics=SrMetricsCalculator(brightness_correction=False, max_shift=None),
        )
        self.beta_weight = beta_weight
        self.dropout_ramp_epochs = dropout_ramp_epochs

    @override
    def calc_loss(self, batch: dict[str, torch.Tensor], output: dict[str, torch.Tensor]) -> torch.Tensor:
        step_name = self.trainer.state.stage
        target = batch["lrs"]
        img_loss = self.loss(output["y"], target)
        kl_loss = kl_divergence(output["mu"], output["log_var"], output["prior_mu"], output["prior_log_var"])

        batch_size = self.extract_batch_size(batch)
        self.log(f"{step_name.value}_img_loss", img_loss, on_step=False, on_epoch=True, batch_size=batch_size)
        self.log(f"{step_name.value}_kl_loss", kl_loss, on_step=False, on_epoch=True, batch_size=batch_size)

        return img_loss + self.beta_weight * kl_loss

    @override
    def on_train_epoch_end(self):
        if self.dropout_ramp_epochs is not None:
            new_dropout = 1.0 - min(self.trainer.current_epoch / self.dropout_ramp_epochs, 1.0)
            self.model.skips_dropout_rate = new_dropout
            self.log("skips_dropout_rate", self.model.skips_dropout_rate)

    @override
    def calc_metrics(
        self, eval_batch: dict[str, torch.Tensor], output: torch.Tensor | dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor | float | int]:
        return self.metrics(output["y"], eval_batch["lrs"])


# Training


def main(
    run_name: str = "Train simulator",
    *,
    dataset_name: Literal["proba_v", "real_sr", "sen2naip"] = "proba_v",
    # Model setup
    model_kind: Literal["cvae_unet", "unet"] = "cvae_unet",
    skips_fusion: Literal["concat", "attention", "none"] = "attention",
    end: Literal["simple", "attention"] = "attention",
    end_use_gate: bool = False,
    end_use_norm: bool = False,
    latent_size: int = 8,
    use_bn: bool = False,
    pooling: Literal["avg", "max", "conv"] = "conv",
    upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle",
    # Training setup
    epochs: int = 12_000,
    batch_size_train: int = 16,
    learning_rate: float = 0.001,
    beta: float = 0.01,
    l1_weight: float = 1.0,
    lpips_weight: float = 1.0,
    sobel_weight: float = 1.0,
    initial_dropout_rate: float = 0.0,
    dropout_ramp_epochs: int | None = None,
    test_only: bool = False,
    proba_v_splits_path: pathlib.Path = pathlib.Path("data/proba_v_misr_train_splits.yaml"),
    # Extra datasets setup
    naip_harmonize: bool = False,
    # Pretrained checkpoints
    x_encoder_ckpt_uri: str | None = None,
    xy_encoder_ckpt_uri: str | None = None,
    model_ckpt_uri: str | None = None,
    # Logging
    remote_logging: bool = False,
):
    # Setup
    setup_experiment_utils()
    logger_kind = "mlflow" if remote_logging else "filesystem"
    experiment_logger, default_root_dir, artifacts_dir = setup_experiment_logger(
        "MISR data simulation", run_name, kind=logger_kind, tracking_uri=MLFLOW_SERVER_URI
    )

    experiment_logger.log_hyperparams(
        {
            "dataset_name": dataset_name,
            "model_kind": model_kind,
            "latent_size": latent_size,
            "skips_fusion": skips_fusion,
            "end": end,
            "end_use_gate": end_use_gate,
            "end_use_norm": end_use_norm,
            "use_bn": use_bn,
            "pooling": pooling,
            "upsampling": upsampling,
            "x_encoder_ckpt_uri": x_encoder_ckpt_uri,
            "xy_encoder_ckpt_uri": xy_encoder_ckpt_uri,
            "model_ckpt_uri": model_ckpt_uri,
            "splits_path": proba_v_splits_path,
        }
    )

    # Data
    if dataset_name == "proba_v":
        data_module = ProbaVSimulationDataModule(batch_size_train=batch_size_train, splits_file=proba_v_splits_path)
    elif dataset_name == "real_sr":
        data_module = RealSrDataModule(batch_size_train=batch_size_train)
    elif dataset_name == "sen2naip":
        data_module = Sen2NaipDataModule(harmonize=naip_harmonize, batch_size_train=batch_size_train)
    else:
        raise ValueError(f"Unknown dataset name: {dataset_name}")

    # Model
    if model_kind == "cvae_unet":
        model = CVAEUNet(
            skips_dropout_rate=initial_dropout_rate,
            latent_size=latent_size,
            use_bn=use_bn,
            end=end,
            end_use_gate=end_use_gate,
            end_use_norm=end_use_norm,
            skips_fusion=skips_fusion,
            pooling=pooling,
            upsampling=upsampling,
        )

        if x_encoder_ckpt_uri is not None:
            ckpt_pth = fetch(x_encoder_ckpt_uri)
            state_dict = GenericImgToImgTask.load_model_state_dict(ckpt_pth, map_location="cpu", weights_only=False)
            load_model_partial_state_dict(model, state_dict, "_encoder", "_x_encoder")
            load_model_partial_state_dict(model, state_dict, "_encoder", "_x_prior_encoder")

        if xy_encoder_ckpt_uri is not None:
            ckpt_pth = fetch(xy_encoder_ckpt_uri)
            state_dict = CVAETask.load_model_state_dict(ckpt_pth, map_location="cpu", weights_only=False)
            for subpart in ("_xy_encoder", "_mu", "_log_var", "_x_prior_encoder", "_prior_mu", "_prior_log_var"):
                load_model_partial_state_dict(model, state_dict, subpart)

        if model_ckpt_uri is not None:
            ckpt_pth = fetch(model_ckpt_uri)
            model.load_state_dict(CVAETask.load_model_state_dict(ckpt_pth, map_location="cpu", weights_only=False))

        model_module = CVAETask(
            model=model,
            beta_weight=beta,
            lr=learning_rate,
            dropout_ramp_epochs=dropout_ramp_epochs,
            l1_weight=l1_weight,
            lpips_weight=lpips_weight,
            sobel_weight=sobel_weight,
        )

    elif model_kind == "unet":
        model = UNet(skips_fusion=skips_fusion, use_bn=use_bn, pooling=pooling, upsampling=upsampling, omit_decoding_levels=1)

        if model_ckpt_uri is not None:
            ckpt_pth = fetch(model_ckpt_uri)
            model.load_state_dict(GenericImgToImgTask.load_model_state_dict(ckpt_pth, map_location="cpu", weights_only=False))

        model_module = GenericImgToImgTask(
            model=model,
            loss=ImageSimilairtyLoss(l1_weight=l1_weight, lpips_weight=lpips_weight, sobel_weight=sobel_weight),
            lr=learning_rate,
            input_key="hr",
            pred_key="y",
            target_key="lrs",
            metrics=SrMetricsCalculator(brightness_correction=False, max_shift=None),
        )
    else:
        raise ValueError(f"Unknown model kind: {model_kind}")

    # Trainer
    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=10,
        callbacks=[
            ModelCheckpoint(monitor="validate_loss", mode="min", save_last=True, verbose=True, save_weights_only=True),
            *make_visualization_callbacks_suite(task="simulator"),
        ],
        logger=experiment_logger,
        default_root_dir=default_root_dir,
    )

    # Run
    experiment_logger.log_hyperparams(data_module.hparams)
    experiment_logger.log_hyperparams(model_module.hparams)

    if not test_only:
        trainer.fit(model_module, datamodule=data_module)
    trainer.test(model_module, datamodule=data_module)


if __name__ == "__main__":
    cyclopts.run(main)
