from pathlib import Path
from typing import Literal

import cyclopts
from sr_base.core.utils.misc import fetch
import torch
from torchrs.models import RAMS

from tr_misr import TRNetFlex
from training.train_misr import MisrTask


def main(
    model_ckpt_uri: str,
    out_path: Path = Path("exports/weights.pt"),
    model: Literal["rams", "tr_misr"] = "rams",
    leading_img: bool = False,
):
    if model == "rams":
        model = RAMS()
    if model == "tr_misr":
        model = TRNetFlex(leading_img=leading_img)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_path = fetch(model_ckpt_uri)
    model.load_state_dict(MisrTask.load_model_state_dict(ckpt_path, map_location="cpu", weights_only=False))
    torch.save(model.state_dict(), out_path)


if __name__ == "__main__":
    cyclopts.run(main)
