import argparse
import json
import shutil
from pathlib import Path

from spleenseg.splits import image_path, label_path, load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/Task09_Spleen"))
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--nnunet-raw", type=Path, required=True)
    parser.add_argument("--dataset-id", type=int, default=9)
    args = parser.parse_args()

    split = load_split(args.split_file)
    dataset = args.nnunet_raw / f"Dataset{args.dataset_id:03d}_Spleen"
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (dataset / sub).mkdir(parents=True, exist_ok=True)

    training = split["train"] + split["val"]
    for pid in training:
        shutil.copy(image_path(args.root, pid), dataset / "imagesTr" / f"{pid}_0000.nii.gz")
        shutil.copy(label_path(args.root, pid), dataset / "labelsTr" / f"{pid}.nii.gz")
    for pid in split["test"]:
        shutil.copy(image_path(args.root, pid), dataset / "imagesTs" / f"{pid}_0000.nii.gz")

    (dataset / "dataset.json").write_text(
        json.dumps(
            {
                "channel_names": {"0": "CT"},
                "labels": {"background": 0, "spleen": 1},
                "numTraining": len(training),
                "file_ending": ".nii.gz",
            },
            indent=2,
        )
    )
    (dataset / "splits_final.json").write_text(
        json.dumps([{"train": split["train"], "val": split["val"]}], indent=2)
    )
    print(f"wrote {dataset}; copy splits_final.json into nnUNet_preprocessed/Dataset{args.dataset_id:03d}_Spleen/ after preprocessing")


if __name__ == "__main__":
    main()
