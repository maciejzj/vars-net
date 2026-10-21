from typing import Literal

import pytest
import torch

from models import CVAEUNet, UNet


@pytest.fixture
def hr_tensor() -> torch.Tensor:
    return torch.randn(8, 1, 384, 384)


@pytest.fixture
def lr_tensor() -> torch.Tensor:
    return torch.randn(8, 1, 128, 128)


@pytest.mark.parametrize("skips_fusion", ["concat", "attention"])
@pytest.mark.parametrize("use_bn", [True, False])
@pytest.mark.parametrize("pooling", ["avg", "max", "conv"])
@pytest.mark.parametrize("upsampling", ["nearest", "bilinear", "pixelshuffle"])
def test_unet(
    hr_tensor: torch.Tensor,
    skips_fusion: str,
    use_bn: bool,
    pooling: Literal["avg", "max", "conv"],
    upsampling: Literal["nearest", "bilinear", "pixelshuffle"],
) -> None:
    model = UNet(skips_fusion=skips_fusion, use_bn=use_bn, pooling=pooling, upsampling=upsampling, omit_decoding_levels=1)
    output = model(hr_tensor)
    assert output.shape == (8, 1, 128, 128)


@pytest.mark.parametrize("skips_fusion", ["concat", "attention", "none"])
@pytest.mark.parametrize("end", ["attention", "simple"])
@pytest.mark.parametrize("latent_size", [8, 16])
@pytest.mark.parametrize("use_bn", [True, False])
@pytest.mark.parametrize("from_prior", [True, False])
@pytest.mark.parametrize("pooling", ["avg", "max", "conv"])
@pytest.mark.parametrize("upsampling", ["nearest", "bilinear", "pixelshuffle"])
def test_cvae_unet(
    hr_tensor: torch.Tensor,
    lr_tensor: torch.Tensor,
    skips_fusion: str,
    end: str,
    use_bn: bool,
    from_prior: bool,
    latent_size: int,
    pooling: Literal["avg", "max", "conv"],
    upsampling: Literal["nearest", "bilinear", "pixelshuffle"],
) -> None:
    model = CVAEUNet(
        skips_fusion=skips_fusion, end=end, use_bn=use_bn, latent_size=latent_size, pooling=pooling, upsampling=upsampling
    )

    if from_prior:
        output = model(hr_tensor)
    else:
        output = model(hr_tensor, lr_tensor)

    assert output["y"].shape == (8, 1, 128, 128)
