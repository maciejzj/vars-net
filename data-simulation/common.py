from typing import Literal

import pytorch_lightning as pl
from pytorch_lightning.trainer.states import RunningStage
from sr_base.builtin.super_resolution.callbacks import SRPreviewPreprocessor
from sr_base.core.callbacks.visualisation import (
    ImgPreviewPreprocessor,
    InferencePreviewCallback,
    OutputSaverCallback,
)

MLFLOW_SERVER_URI = "http://panta-rhei.mlflow.kplabs.pl"


def make_visualization_callbacks_suite(task: Literal["simulator", "misr"]) -> list[pl.Callback]:
    if task == "simulator":
        preprocessor = ImgPreviewPreprocessor(limit_batch_size=4)
    elif task == "misr":
        preprocessor = SRPreviewPreprocessor(limit_batch_size=4)
    else:
        raise ValueError(f"Unknown task: {task}")

    return [
        InferencePreviewCallback(
            stage=RunningStage.VALIDATING,
            batch_keys=("hr", "lrs"),
            output_keys="y",
            every_n_epoch=10,
            preprocessor=preprocessor,
        ),
        InferencePreviewCallback(
            stage=RunningStage.TESTING,
            batch_keys=("hr", "lrs"),
            output_keys="y",
            preprocessor=preprocessor,
        ),
        OutputSaverCallback(
            stage=RunningStage.TESTING,
            output_keys="y",
            scene_name_key="scene_name",
        ),
    ]
