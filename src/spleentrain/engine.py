import json
import time
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from spleenseg.cache import load_cached
from spleenseg.metrics import dice

from .models import build_unet
from .predict import volume_predictor


def _batches(loader):
    while True:
        yield from loader


def validate(checkpoint_spec, model, device, cache_dir, patient_ids, overlap=0.25):
    predictor = volume_predictor(checkpoint_spec, model, device, overlap=overlap)
    model.eval()
    scores = []
    for pid in patient_ids:
        image, label = load_cached(cache_dir, pid)
        scores.append(dice(predictor(image) >= 0.5, label))
    return float(np.mean(scores))


def fit(
    spec,
    preproc,
    loader,
    cache_dir,
    val_ids,
    out_dir,
    max_iters,
    lr=2e-4,
    val_every=500,
    resume=False,
    amp=True,
    seed=0,
    log_every=50,
):
    set_determinism(seed=seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_unet(spec["dim"], spec["channels"], spec["num_res_units"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iters, eta_min=lr * 0.01
    )
    scaler = torch.amp.GradScaler(enabled=amp and device.type == "cuda")
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)

    state = {"iteration": 0, "best_dice": -1.0, "history": []}
    last = out_dir / "last.pt"
    if resume and last.exists():
        saved = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]

    def checkpoint(path):
        torch.save(
            {
                "model": spec,
                "preproc": preproc,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
            },
            path,
        )

    batches = _batches(loader)
    running, started = [], time.time()
    model.train()
    while state["iteration"] < max_iters:
        batch = next(batches)
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True).round().long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            loss = loss_fn(model(image), label)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        state["iteration"] += 1
        running.append(loss.item())

        if state["iteration"] % log_every == 0:
            print(
                f"iter {state['iteration']}/{max_iters} loss {np.mean(running):.4f} "
                f"elapsed {time.time() - started:.0f}s",
                flush=True,
            )

        at_end = state["iteration"] == max_iters
        if state["iteration"] % val_every == 0 or at_end:
            score = validate(spec, model, device, cache_dir, val_ids)
            state["history"].append(
                {
                    "iteration": state["iteration"],
                    "train_loss": float(np.mean(running)),
                    "val_dice": score,
                }
            )
            running = []
            if score > state["best_dice"]:
                state["best_dice"] = score
                checkpoint(out_dir / "best.pt")
            checkpoint(last)
            (out_dir / "history.json").write_text(json.dumps(state["history"], indent=2))
            print(f"validation dice {score:.4f} (best {state['best_dice']:.4f})", flush=True)
            model.train()
    return out_dir / "best.pt"
