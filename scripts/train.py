import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spleenseg.config import PreprocConfig
from spleenseg.splits import load_split
from spleentrain.data import SlicePatches, VolumePatches, make_loader
from spleentrain.engine import fit
from spleentrain.models import DEFAULTS


def csv_ints(text):
    return tuple(int(v) for v in text.split(","))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["2d", "3d"], required=True)
    parser.add_argument("--split-file", type=Path, default=Path("splits.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-iters", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--channels", type=csv_ints)
    parser.add_argument("--roi", type=csv_ints)
    parser.add_argument("--num-res-units", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    dim = 2 if args.mode == "2d" else 3
    channels = args.channels or DEFAULTS[dim]["channels"]
    roi = args.roi or DEFAULTS[dim]["roi"]
    max_iters = args.max_iters or (15000 if dim == 2 else 10000)
    batch_size = args.batch_size or (16 if dim == 2 else 2)
    out_dir = args.out_dir or Path("runs") / f"unet{args.mode}"

    split = load_split(args.split_file)
    preproc = PreprocConfig.from_dict(
        json.loads((args.cache_dir / "preproc.json").read_text())
    )
    dataset_cls = SlicePatches if dim == 2 else VolumePatches
    dataset = dataset_cls(args.cache_dir, split["train"], roi)
    loader = make_loader(dataset, batch_size, args.num_workers)

    spec = {"dim": dim, "channels": list(channels), "num_res_units": args.num_res_units, "roi": list(roi)}
    best = fit(
        spec,
        asdict(preproc),
        loader,
        args.cache_dir,
        split["val"],
        out_dir,
        max_iters,
        lr=args.lr,
        val_every=args.val_every,
        resume=args.resume,
        amp=not args.no_amp,
        seed=args.seed,
    )
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
