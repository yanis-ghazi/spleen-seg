import argparse
import tarfile
import urllib.request
from pathlib import Path

from spleenseg.cache import build_cache
from spleenseg.config import PreprocConfig
from spleenseg.splits import list_patients, load_split, make_split, save_split

URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"


def fetch(data_dir, archive):
    data_dir.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = data_dir / "Task09_Spleen.tar"
        if not archive.exists():
            urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        members = [m for m in tar.getmembers() if not Path(m.name).name.startswith("._")]
        tar.extractall(data_dir, members=members, filter="data")
    return data_dir / "Task09_Spleen"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-val", type=int, default=6)
    parser.add_argument("--n-test", type=int, default=6)
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--spacing", type=float, default=PreprocConfig.spacing_mm)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = args.data_dir / "Task09_Spleen"
    if args.download or args.archive:
        root = fetch(args.data_dir, args.archive)
    ids = list_patients(root)

    if args.split_file.exists():
        split = load_split(args.split_file)
        if sorted(split["train"] + split["val"] + split["test"]) != ids:
            raise SystemExit("existing split file does not match the dataset")
    else:
        split = make_split(ids, args.seed, args.n_val, args.n_test)
        save_split(split, args.split_file)

    cfg = PreprocConfig(spacing_mm=args.spacing)
    build_cache(root, split["train"] + split["val"], args.cache_dir, cfg, args.overwrite)
    print(
        f"{len(ids)} patients: train {len(split['train'])}, val {len(split['val'])}, "
        f"test {len(split['test'])}; test volumes are not cached"
    )


if __name__ == "__main__":
    main()
