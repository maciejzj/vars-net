from datetime import datetime
import json
from pathlib import Path
from typing import Literal

import cyclopts
import numpy as np
from skimage import io
from sr_base.builtin.super_resolution.datasets.proba_v import (
    PROBA_V_MAX_VAL,
    ProbaVBand,
    ProbaVDataset,
    ProbaVSubset,
)
from sr_base.core.transforms.array import ChooseImgsBasedOnMasks, RescaleIntensity
from sr_base.core.transforms.pipelining import Apply, Enable, TransformsPipeline
from sr_base.core.utils.misc import setup_experiment_utils
from tqdm import tqdm

from simulators import make_simulator

# Training


def main(
    simulator_ckpt_uri: str | None = None,
    *,
    simulator_kind: Literal[
        "simple_subpixel",
        "simple_wholepixel",
        "unet",
        "cvae_unet",
        "diffusion",
        "bsrgan_simulator",
        "bsrgan_plus_srgan_simulator",
        "deep_downsizing",
    ] = "cvae_unet",
    simulator_leading: bool = False,
    simulator_generate: bool = True,
    simulator_arch_kwargs: dict[str, int | str] = {},
    dataset_leading: bool = False,
    in_dir: Path = Path("data/proba_v"),
    out_dir: Path = Path("exports/proba_v_simulated"),
    device: str = "cuda",
):
    setup_experiment_utils()

    out_dir.mkdir(parents=True, exist_ok=True)

    simulator = make_simulator(
        kind=simulator_kind,
        ckpt_uri=simulator_ckpt_uri,
        generate=simulator_generate,
        leading_img=simulator_leading,
        device=device,
        **simulator_arch_kwargs,
    )

    dataset = ProbaVDataset(
        data_root_path=in_dir,
        subset=ProbaVSubset.TRAIN,
        bandset=ProbaVBand.NIR,
        transform=TransformsPipeline(
            Apply(RescaleIntensity(in_range=(0, PROBA_V_MAX_VAL), out_range=np.float32), to_each=("lrs", "hr")),
            Enable(Apply(ChooseImgsBasedOnMasks(num=9), to_all=("lrs", "lr_qms")), when=not dataset_leading),
            Apply(simulator, to_specified={("hr", "lrs"): "lrs"}),
            Apply(RescaleIntensity(in_range=(0, 1), out_range=(0, PROBA_V_MAX_VAL)), to_each=("lrs", "hr")),
        ),
        leading_ids_path=Path("data/proba_v_nir_leading_lrs.json") if dataset_leading else None,
    )

    for i in tqdm(range(len(dataset))):
        sample = dataset[i]
        out_sample_dir = out_dir / Path(sample["scene_dir_path"]).relative_to(in_dir)
        out_sample_dir.mkdir(parents=True, exist_ok=True)

        for i, lr in enumerate(sample["lrs"], start=1):
            io.imsave(out_sample_dir / f"LR_{i:03d}.png", lr.astype(np.uint16).squeeze(), check_contrast=False)
        io.imsave(out_sample_dir / "HR.png", sample["hr"].astype(np.uint16).squeeze(), check_contrast=False)

    metadata = {
        "simulator_ckpt_uri": simulator_ckpt_uri,
        "kind": simulator_kind,
        "simulator_leading": simulator_leading,
        "simulator_generate": simulator_generate,
        "generation_date": datetime.now().isoformat(),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    cyclopts.run(main)
