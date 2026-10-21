import json
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Literal

import cyclopts
import numpy as np
from skimage import io
from sr_base.core.data import PatchedDatasetWrapper, TransformableDatasetWrapper
from sr_base.core.transforms.array import RescaleIntensity, crop_to_size, pad_to_size
from sr_base.core.transforms.common import Pick
from sr_base.core.transforms.pipelining import (
    Apply,
    Enable,
    TransformsPipeline,
)
from sr_base.core.utils.misc import setup_experiment_utils
from tqdm import tqdm

from data_loaders.sen2naip import (
    SEN2NAIP_HR_NAIP_MAX_VAL,
    SEN2NAIP_LR_SEN2_MAX_VAL,
    DownsizeInterArea,
    Naip2Sen2Harmonizer,
    Sen2NaipDataset,
)
from simulators import make_simulator


def main(
    simulator_ckpt_uri: str | None = None,
    *,
    dataset_kind: Literal["cross_sensor", "synthetic"] = "synthetic",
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
    simulator_leading_real: bool = False,
    simulator_generate: bool = True,
    simulator_arch_kwargs: dict[str, int | str] = {},
    harmonize: bool = False,
    in_dir: Path = Path("data/sen2naip"),
    out_dir: Path = Path("exports/sen2naip_simulated"),
    device: str = "cuda",
):
    setup_experiment_utils()

    out_dir.mkdir(parents=True, exist_ok=True)

    simulator = make_simulator(
        kind=simulator_kind,
        ckpt_uri=simulator_ckpt_uri,
        generate=simulator_generate,
        leading_img=simulator_leading,
        leading_img_real=simulator_leading_real,
        device=device,
        **simulator_arch_kwargs,
    )

    out_hr_max_val = SEN2NAIP_LR_SEN2_MAX_VAL if harmonize else SEN2NAIP_HR_NAIP_MAX_VAL

    dataset = Sen2NaipDataset(in_dir, kind=dataset_kind)

    # Synthetic is 1100x1100 in HR
    if dataset_kind == "synthetic":
        dataset = PatchedDatasetWrapper(dataset, patch_sizes={"hr": (360, 360)}, show_progress=True)

    dataset = TransformableDatasetWrapper(
        dataset,
        transform=TransformsPipeline(
            Apply(RescaleIntensity(in_range=(0, SEN2NAIP_HR_NAIP_MAX_VAL), out_range=np.float32), to="hr"),
            Apply(RescaleIntensity(in_range=(0, SEN2NAIP_LR_SEN2_MAX_VAL), out_range=np.float32), to="lrs"),
            Enable(Apply(Naip2Sen2Harmonizer(), to="hr"), when=harmonize),
            Apply(Pick(idx=-1, dim=-1, squeeze=False), to_each=("hr", "lrs")),  # Pick the last band (NIR)
            Apply(DownsizeInterArea(4 / 3), to="hr"),  # Resize HR to match the scale of LR (3x)
            Enable(
                TransformsPipeline(
                    Apply(partial(crop_to_size, size=(360, 360), distribute="on_end"), to="hr"),
                    Apply(partial(crop_to_size, size=(120, 120), distribute="on_end"), to="lrs"),
                ),
                when=dataset_kind == "cross_sensor",
            ),
            Apply(simulator, to_specified={("hr", "lrs"): "lrs"}),
            Apply(RescaleIntensity(in_range=(0, 1), out_range=(0, out_hr_max_val)), to="hr"),
            Apply(RescaleIntensity(in_range=(0, 1), out_range=(0, SEN2NAIP_LR_SEN2_MAX_VAL)), to="lrs"),
        ),
    )

    for i in tqdm(range(len(dataset))):
        sample = dataset[i]

        out_sample_dir = out_dir / "NIR" / sample["scene_name"]
        out_sample_dir.mkdir(parents=True, exist_ok=True)

        hr_path = out_sample_dir / "HR.png"
        if harmonize:
            io.imsave(hr_path, sample["hr"].astype(np.uint16).squeeze(), check_contrast=False)
        else:
            io.imsave(hr_path, sample["hr"].astype(np.ubyte).squeeze(), check_contrast=False)

        for i, lr in enumerate(sample["lrs"], start=1):
            lr_path = out_sample_dir / f"LR_{i:03d}.png"
            io.imsave(lr_path, lr.astype(np.uint16).squeeze(), check_contrast=False)

    metadata = {
        "simulator_ckpt_uri": simulator_ckpt_uri,
        "dataset_kind": dataset_kind,
        "simulator_kind": simulator_kind,
        "simulator_leading": simulator_leading,
        "simulator_leading_real": simulator_leading_real,
        "simulator_generate": simulator_generate,
        "harmonize": harmonize,
        "generation_date": datetime.now().isoformat(),
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    cyclopts.run(main)
