from pathlib import Path

from sr_base.core.data import Split, make_random_subset_splits
import yaml
from torch.utils.data import Dataset

from data_loaders.sen2naip import Sen2NaipDataset


def main():
    data_dir = Path("data")
    dataset = Sen2NaipDataset(data_dir / "sen2naip", kind="cross_sensor")

    splits_ratios = {Split.TRAIN: 0.94, Split.VALIDATE: 0.03, Split.TEST: 0.03}
    splits = make_random_subset_splits(dataset, splits=splits_ratios)

    scenes_in_splits: dict[str, list[str]] = {}
    for split_name, split in splits.items():
        scenes_in_splits[split_name.value] = [split[i]["scene_name"] for i in range(len(split))]

    with open(data_dir / f"sen2naip_cross_sensor_splits.yaml", "w") as f:
        yaml.dump(scenes_in_splits, f)


if __name__ == "__main__":
    main()
