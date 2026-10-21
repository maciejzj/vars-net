from pathlib import Path

import yaml
from sr_base.builtin.super_resolution.datasets.proba_v import ProbaVBand, ProbaVDataset, ProbaVSubset
from sr_base.core.data import Split, make_random_subset_splits
from torch.utils.data import Dataset, Subset


def main():
    data_dir = Path("data")
    dataset = ProbaVDataset(data_dir / "proba_v", ProbaVSubset.TRAIN, ProbaVBand.NIR)

    subsets = {
        "simulator_train": Subset(dataset, list(range(0, len(dataset) // 2))),
        "misr_train": Subset(dataset, list(range(len(dataset) // 2, len(dataset)))),
    }

    splits_ratios = {Split.TRAIN: 0.8, Split.VALIDATE: 0.1, Split.TEST: 0.1}
    subset_splits: dict[str, Dataset] = {}
    for subset_name, subset in subsets.items():
        subset_splits[subset_name] = make_random_subset_splits(subset, splits=splits_ratios)

    for subset_name, subset in subsets.items():
        scenes_in_splits: dict[str, list[str]] = {}
        for split_name, split in subset_splits[subset_name].items():
            scenes_in_splits[split_name.value] = [split[i]["scene_name"] for i in range(len(split))]

        with open(data_dir / f"proba_v_{subset_name}_splits.yaml", "w") as f:
            yaml.dump(scenes_in_splits, f)


if __name__ == "__main__":
    main()
