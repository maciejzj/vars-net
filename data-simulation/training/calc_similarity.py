import csv
from pathlib import Path

import cyclopts
import torch
from matplotlib import pyplot as plt
from sr_base.builtin.super_resolution.metrics import (
    BrightnessCorrectedMetric,
    Lpips,
    ShiftCorrectedMetric,
)
from torchmetrics.image import PeakSignalNoiseRatio as PSNR
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSSIM
from tqdm import tqdm
from torchmetrics.image import KernelInceptionDistance as KID

from data_loaders.proba_v import ProbaVMisrDataModule

METRIC_MAX_VALS = {
    "cpsnr": 50,
    "cssim": 1.0,
    "lpips": 1.0,
}

METRICS_MAX_COUNT = {
    "cpsnr": 1500,
    "cssim": 3000,
    "lpips": 2500,
}


def main(
    dataset_dir: Path = Path("data/proba_v"),
    *,
    device: str = "cuda",
    output_dir: Path = Path(),
    wrt_leading_img: bool = False,
    leading_img_from_real: bool = False,
):
    data_module = ProbaVMisrDataModule(dataset_dir, leading_img=leading_img_from_real)
    data_module.setup("fit")
    train_dataloader = data_module.train_dataloader()

    cpsnr = ShiftCorrectedMetric(BrightnessCorrectedMetric(PSNR(1.0))).to(device)
    cssim = ShiftCorrectedMetric(BrightnessCorrectedMetric(SSSIM(1.0))).to(device)
    lpips = Lpips().to(device)

    scores = {"cpsnr": [], "cssim": [], "lpips": []}

    for batch in tqdm(train_dataloader, desc="Calculating similarity scores"):
        lrs = batch["lrs"].to(device)

        for sample in lrs:
            for ref_idx in range(9):
                for other_idx in range(9):
                    if ref_idx == other_idx:
                        continue
                    scores["cpsnr"].append(float(cpsnr(sample[ref_idx : ref_idx + 1], sample[other_idx : other_idx + 1])))
                    scores["cssim"].append(float(cssim(sample[ref_idx : ref_idx + 1], sample[other_idx : other_idx + 1])))
                    scores["lpips"].append(float(lpips(sample[ref_idx : ref_idx + 1], sample[other_idx : other_idx + 1])))

                if wrt_leading_img:
                    break

    output_dir.mkdir(exist_ok=True, parents=True)

    plt.figure(figsize=(12, 4))
    for i, (metric_name, metric_scores) in enumerate(scores.items()):
        plt.subplot(1, 3, i + 1)
        plt.hist(metric_scores, bins=50, range=(0, METRIC_MAX_VALS[metric_name]))
        plt.title(metric_name)
        plt.xlim(0, METRIC_MAX_VALS[metric_name])
        plt.ylim(0, METRICS_MAX_COUNT[metric_name])
    plt.savefig(output_dir / f"similarity_histogram_{dataset_dir.name}.png")

    with open(output_dir / f"similarity_scores_{dataset_dir.name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cpsnr", "cssim", "lpips"])
        for cpsnr_score, cssim_score, lpips_score in zip(scores["cpsnr"], scores["cssim"], scores["lpips"]):
            writer.writerow([cpsnr_score, cssim_score, lpips_score])


if __name__ == "__main__":
    cyclopts.run(main)
