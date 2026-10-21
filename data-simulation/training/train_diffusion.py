from typing import Any, override

import cyclopts
import pytorch_lightning as pl
import torch
import torch.nn as nn
from einops import repeat
from pytorch_lightning.callbacks import ModelCheckpoint
from sr_base.builtin.super_resolution.metrics import SrMetricsCalculator
from sr_base.core.loggers import setup_experiment_logger
from sr_base.core.training import GenericImgToImgTask
from sr_base.core.utils.misc import (
    add_prefix_to_dict_keys,
    fetch,
    setup_experiment_utils,
)
from torch import nn
from torchmetrics.image.fid import FrechetInceptionDistance

from common import MLFLOW_SERVER_URI, make_visualization_callbacks_suite
from data_loaders.proba_v import ProbaVSimulationDataModule
from models import CVAEUNet, UNet
from training.train_simulator import MLFLOW_SERVER_URI, CVAETask


class DenoisingUNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, n_steps: int):
        super().__init__()
        self._model = UNet(
            in_channels=in_channels + 1,
            out_channels=out_channels,
            # NOTE: 16 normal channels (8 noisy latent + 8 conditioning) + 1 time embedding channel
            channels=[16 + 1, 32, 64],
            size_factors=[2, 2, 2],
            bottleneck="attention",
        )
        # TODO: Consider better time embedding (e.g., sinusoidal)
        self._time_embedding = nn.Embedding(n_steps, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self._time_embedding(t)
        b, c, h, w = x.shape
        t_emb = repeat(t_emb, "b 1 -> b 1 h w", b=b, h=h, w=w)
        x_input = torch.cat([x, t_emb], dim=1)
        return self._model(x_input)


class ConditionalLatentDifffusion(nn.Module):
    def __init__(self, n_steps: int = 1000, latent_size: int = 8, conditioning_channels: int = 8):
        super().__init__()
        self._n_steps = n_steps
        self._latent_size = latent_size
        self._conditioning_channels = conditioning_channels

        self.denoiser = DenoisingUNet(
            in_channels=latent_size + conditioning_channels,
            out_channels=latent_size,
            n_steps=n_steps,
        )
        self.cvae = CVAEUNet(latent_size=latent_size)

        self.register_buffer("betas", torch.linspace(0.0001, 0.02, n_steps))
        self.register_buffer("alphas", 1.0 - self.betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(self.alphas, dim=0))
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(self.alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - self.alphas_cumprod))

        # For sampling
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / self.alphas))
        self.register_buffer(
            "posterior_variance",
            self.betas * (1.0 - torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])) / (1.0 - self.alphas_cumprod),
        )

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if y is not None:
            return self.diffuse_to_posterior_latent(x, y)
        else:
            with torch.no_grad():
                return self.diffuse_generate(x)

    def diffuse_to_posterior_latent(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            vae_out = self.cvae(x, y)

        batch_size = x.shape[0]
        device = x.device

        # Scale posterior to [-1, 1]
        z_posterior = vae_out["mu"]
        z_posterior = torch.tanh(z_posterior)

        # Sample random timesteps for each sample in batch
        times = torch.randint(0, self._n_steps, (batch_size,), device=device, dtype=torch.long)

        # Get noise schedule parameters for sampled timesteps
        sqrt_alpha_cumprod_t = self.sqrt_alphas_cumprod[times].view(-1, 1, 1, 1)
        sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[times].view(-1, 1, 1, 1)

        # Sample noise
        noise = torch.randn_like(z_posterior)

        # Forward diffusion: q(z_t | z_0) = sqrt(alpha_bar_t) * z_0 + sqrt(1 - alpha_bar_t) * epsilon
        noisy_z = sqrt_alpha_cumprod_t * z_posterior + sqrt_one_minus_alpha_cumprod_t * noise

        # Scale prior to [-1, 1]
        prior_mu = torch.tanh(vae_out["prior_mu"])
        noisy_z_cond = torch.cat([noisy_z, prior_mu], dim=1)

        noise_pred = self.denoiser(noisy_z_cond, times)

        return {"noise_pred": noise_pred, "true_noise": noise}

    def diffuse_generate(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        vae_out = self.cvae(x)

        batch_size = x.shape[0]
        device = x.device

        # Scale prior to [-1, 1]
        prior_mu = torch.tanh(vae_out["prior_mu"])

        # Start from pure noise
        z = torch.randn(batch_size, self._latent_size, prior_mu.shape[2], prior_mu.shape[3], device=device)

        # Auto-regressive denoising (reverse diffusion)
        for t in reversed(range(self._n_steps)):
            # Create batch of timesteps
            times = torch.full((batch_size,), t, device=device, dtype=torch.long)

            noisy_z_cond = torch.cat([z, prior_mu], dim=1)

            noise_pred = self.denoiser(noisy_z_cond, times)

            # Compute denoising step parameters
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]
            beta_t = self.betas[t]
            sqrt_one_minus_alpha_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t]

            # Predict z_{t-1} from z_t
            # z_{t-1} = 1/sqrt(alpha_t) * (z_t - beta_t/sqrt(1-alpha_bar_t) * epsilon_pred) + sigma_t * noise
            z = sqrt_recip_alpha_t * (z - beta_t / sqrt_one_minus_alpha_cumprod_t * noise_pred)

            # Add noise except for final step
            if t > 0:
                noise = torch.randn_like(z)
                sigma_t = torch.sqrt(self.posterior_variance[t])
                z = z + sigma_t * noise

        # Scale back from [-1, 1] to original range
        z = torch.clamp(z, -1, 1)
        z = z * 3.0

        y_out = self.cvae.decode(z, x)
        global_skip = self.cvae._global_skip(x)
        y_out = self.cvae._end_fusion(y_out, global_skip)
        y_out = self.cvae._final_block(y_out)

        return {"y": y_out}


class ConditionalLatentDiffusionTask(GenericImgToImgTask):
    def __init__(self, n_steps: int = 1000):
        super().__init__(
            model=ConditionalLatentDifffusion(n_steps=n_steps),
            loss=nn.MSELoss(),
            input_key=["hr", "lrs"],
            target_key="lrs",
            pred_key="y",
            metrics=SrMetricsCalculator(brightness_correction=False, max_shift=None),
        )
        self._fid = FrechetInceptionDistance(normalize=True)

    @override
    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if self.training:
            return self.model.diffuse_to_posterior_latent(x, y)
        else:
            return self.model.diffuse_generate(x)

    @override
    @override
    def calc_loss(self, batch: dict[str, torch.Tensor], output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        if self.training:
            return self.loss(output["noise_pred"], output["true_noise"])

    @override
    def _common_eval_step(
        self, eval_batch: dict[str, Any], batch_idx: int, dataloader_idx: int | None = None
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        step_name = self.trainer.state.stage
        x = self.extract_x_args(eval_batch)
        output = self(*x)

        metrics = self.calc_metrics(eval_batch, output)

        self._fid.update(repeat(eval_batch["lrs"], "b 1 h w -> b 3 h w"), real=True)
        self._fid.update(repeat(output["y"], "b 1 h w -> b 3 h w"), real=False)
        metrics["fid"] = self._fid

        assert step_name is not None
        metrics = add_prefix_to_dict_keys(metrics, f"{step_name.value}_")

        if dataloader_idx is not None:
            dataset_name = dataloader_idx if self.dataset_names is None else self.dataset_names[dataloader_idx]
            metrics = add_prefix_to_dict_keys(metrics, f"{dataset_name}_")

        if self.auto_log_metrics:
            self.log_dict(metrics, on_step=False, on_epoch=True, batch_size=self.extract_batch_size(eval_batch))

        return output


def main(
    run_name: str = "Train latent diffusion",
    *,
    cvae_model_ckpt_uri: str,
    batch_size_train: int = 24,
    epochs: int = 18_000,
    remote_logging: bool = False,
):
    # Setup
    setup_experiment_utils()
    logger_kind = "mlflow" if remote_logging else "filesystem"
    experiment_logger, default_root_dir, artifacts_dir = setup_experiment_logger(
        "MISR data diffusion generation", run_name, kind=logger_kind, tracking_uri=MLFLOW_SERVER_URI
    )

    experiment_logger.log_hyperparams({"vae_model_ckpt": cvae_model_ckpt_uri})

    data_module = ProbaVSimulationDataModule(batch_size_train=batch_size_train)

    model_module = ConditionalLatentDiffusionTask(n_steps=1000)

    cvae_ckpt_pth = fetch(cvae_model_ckpt_uri)
    model_module.model.cvae.load_state_dict(CVAETask.load_model_state_dict(cvae_ckpt_pth, map_location="cpu", weights_only=False))

    # Trainer
    trainer = pl.Trainer(
        max_epochs=epochs,
        log_every_n_steps=10,
        callbacks=[
            ModelCheckpoint(monitor="validate_fid", mode="min", save_last=True, verbose=True, save_weights_only=True),
            *make_visualization_callbacks_suite(task="simulator"),
        ],
        logger=experiment_logger,
        default_root_dir=default_root_dir,
        check_val_every_n_epoch=10,
    )

    # Run
    experiment_logger.log_hyperparams(data_module.hparams)
    experiment_logger.log_hyperparams(model_module.hparams)

    trainer.fit(model_module, datamodule=data_module)
    trainer.test(model_module, datamodule=data_module)


if __name__ == "__main__":
    cyclopts.run(main)
