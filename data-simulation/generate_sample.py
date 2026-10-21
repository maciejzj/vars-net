import os
import pathlib
import sys
from functools import partial
from typing import Callable, Literal

import cyclopts
import numpy as np
from matplotlib import pyplot as plt
from skimage.exposure import rescale_intensity
from sr_base.builtin.super_resolution.datasets.proba_v import (
    PROBA_V_MAX_VAL,
    ProbaVBand,
    ProbaVDataset,
    ProbaVSubset,
)
from sr_base.core.transforms.array import ChooseImgsBasedOnMasks
from sr_base.core.transforms.pipelining import Apply, Enable, TransformsPipeline
from sr_base.core.utils.common import draw_imgs_grid

from simulators import make_simulator
from datasets import make_misr_pipeline as make_pipeline


def make_pipeline(
    num_lrs: int = 9, simulator: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
) -> TransformsPipeline:
    return TransformsPipeline(
        Apply(partial(rescale_intensity, in_range=(0, PROBA_V_MAX_VAL), out_range=np.float32), to_each=("lrs", "hr")),
        Apply(ChooseImgsBasedOnMasks(num=num_lrs), to_all=("lrs", "lr_qms")),
        Enable(Apply(simulator, to_specified={("hr", "lrs"): "lrs"}), when=simulator is not None),
    )


def main(
    ckpt_uri: str,
    diffusion_ckpt_uri: str,
    *,
    # Model setup
    skips_fusion: Literal["concat", "attention", "none"] = "attention",
    end: Literal["simple", "attention"] = "attention",
    end_use_gate: bool = False,
    end_use_norm: bool = False,
    latent_size: int = 8,
    use_bn: bool = False,
    pooling: Literal["avg", "max", "conv"] = "conv",
    upsampling: Literal["nearest", "bilinear", "pixelshuffle"] = "pixelshuffle",
    # Generation params
    temperature: float = 1.0,
    index: int | None = None,
    num_lrs: int = 9,
):
    common_kwargs = {
        "skips_fusion": skips_fusion,
        "end": end,
        "end_use_gate": end_use_gate,
        "end_use_norm": end_use_norm,
        "latent_size": latent_size,
        "use_bn": use_bn,
        "pooling": pooling,
        "upsampling": upsampling,
        "temperature": temperature,
        "num_lrs": num_lrs,
    }
    simulator = make_simulator(kind="cvae", ckpt_uri=ckpt_uri, generate=False, **common_kwargs)
    simulator_generative = make_simulator(kind="cvae", ckpt_uri=ckpt_uri, generate=True, **common_kwargs)
    simulator_diffusion = make_simulator(kind="diffusion", ckpt_uri=diffusion_ckpt_uri)

    dataset = ProbaVDataset(pathlib.Path("data/proba_v"), subset=ProbaVSubset.TRAIN, bandset=ProbaVBand.NIR)
    pipeline_real = make_pipeline(num_lrs=num_lrs)
    pipeline_sim = make_pipeline(num_lrs=num_lrs, simulator=simulator)
    pipeline_sim_generative = make_pipeline(num_lrs=num_lrs, simulator=simulator_generative)
    pipeline_sim_diffusion = make_pipeline(num_lrs=num_lrs, simulator=simulator_diffusion)

    index = index if index is not None else np.random.randint(len(dataset))
    sample = dataset[index]
    print(index)

    sample_real = pipeline_real(sample)
    sample_sim = pipeline_sim(sample)
    sample_sim_generative = pipeline_sim_generative(sample)
    sample_sim_diffusion = pipeline_sim_diffusion(sample)

    draw_imgs_grid(
        [sample_real["lrs"], sample_sim["lrs"], sample_sim_generative["lrs"], sample_sim_diffusion["lrs"]],
        row_titles=["Real", "Generated cond", "Generated from dist", "Generated diffusion"],
    )
    plt.show()


if __name__ == "__main__":
    cyclopts.run(main)
