"""Training loop used by every experiment."""
from dataclasses import asdict, dataclass
import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .augment import augment_batch
from .data import build_index, image_cache, make_splits
from .evaluate import metrics
from .models import build_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class RunConfig:
    name: str
    model: str                      # a name known to models.build_model
    lr: float
    batch_size: int
    epochs: int                     # maximum number of epochs
    patience: int | None = None     # early stopping; None = switched off
    augment: bool = False           # bonus step: data augmentation
    weight_decay: float = 1e-4
    seed: int = C.SEED
    fold: int | None = None         # None = fixed train/val split, 0-4 = CV fold
    save_test: bool = False         # also store test-set predictions
    save_model: bool = False
    size: int = C.IMG_SIZE          # input height and width
    label_smoothing: float = 0.0
    warmup: int = 0                 # epochs in which the learning rate rises from 0
    tta: bool = False               # average the prediction over 4 flipped copies


# ---------------------------------------------------------------- data on GPU
_gpu = []


def load_images(size):
    """Small images are kept on the GPU (0.6 GB); larger ones are read batch by batch."""
    arr = image_cache(build_index(), size)
    if size > 224:
        return arr
    if not _gpu:
        x = torch.empty((len(arr), 3, size, size), dtype=torch.uint8, device=DEVICE)
        for i in range(0, len(arr), 200):
            x[i:i + 200] = torch.from_numpy(np.array(arr[i:i + 200])).to(DEVICE).permute(0, 3, 1, 2)
        _gpu.append(x)
    return _gpu[0]


def get_batch(images, idx):
    """Images `idx` as a uint8 tensor (N, 3, H, W) on the GPU."""
    if isinstance(images, torch.Tensor):
        return images[idx]
    return torch.from_numpy(images[idx.cpu().numpy()]).to(DEVICE).permute(0, 3, 1, 2)


_mean = torch.tensor(C.IMAGENET_MEAN, device=DEVICE).view(1, 3, 1, 1)
_std = torch.tensor(C.IMAGENET_STD, device=DEVICE).view(1, 3, 1, 1)


def prepare(batch, augment=False):
    x = batch.float() / 255
    if augment:
        x = augment_batch(x)
    return (x - _mean) / _std


@torch.no_grad()
def predict(model, images, idx, tta=False):
    """Class scores (logits) for the chosen images."""
    model.eval()
    batch_size = 128 if isinstance(images, torch.Tensor) else 32
    out = []
    for i in range(0, len(idx), batch_size):
        x = prepare(get_batch(images, idx[i:i + batch_size]))
        copies = [x, x.flip(3), x.flip(2), x.flip(2, 3)] if tta else [x]
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out.append(torch.stack([model(c).float().log_softmax(1) for c in copies]).mean(0))
    return torch.cat(out)


# ------------------------------------------------------------------- training
def fit(cfg, images, labels, train_idx, val_idx, verbose=False):
    """Train one model. Returns the model, the history and the epoch kept."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg.model).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()                                    # to report
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)  # to learn
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(train_idx) // cfg.batch_size
    total, warm = steps * cfg.epochs, steps * cfg.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else   # warm-up, then cosine
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")   # mixed precision
    train_idx = torch.as_tensor(train_idx, device=DEVICE)
    val_idx = torch.as_tensor(val_idx, device=DEVICE)
    history, best = [], {"loss": float("inf"), "epoch": 0, "state": None}

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        order = train_idx[torch.randperm(len(train_idx), device=DEVICE)]
        loss_sum = torch.zeros((), device=DEVICE)
        correct = torch.zeros((), device=DEVICE)
        for s in range(steps):
            idx = order[s * cfg.batch_size:(s + 1) * cfg.batch_size]
            x, y = prepare(get_batch(images, idx), cfg.augment), labels[idx]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                out = model(x)
                loss = train_loss_fn(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()
            correct += (out.argmax(1) == y).sum()
        val_out, val_y = predict(model, images, val_idx), labels[val_idx]
        row = {
            "epoch": epoch,
            "train_loss": loss_sum.item() / steps,
            "train_acc": correct.item() / (steps * cfg.batch_size),
            "val_loss": loss_fn(val_out, val_y).item(),
            "val_acc": (val_out.argmax(1) == val_y).float().mean().item(),
            "lr": opt.param_groups[0]["lr"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        if verbose:
            print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
        if cfg.patience is not None:
            if row["val_loss"] < best["loss"]:
                best = {"loss": row["val_loss"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            elif epoch - best["epoch"] >= cfg.patience:
                break                               # no progress: stop early
    if cfg.patience is not None:
        model.load_state_dict(best["state"])        # go back to the best epoch
        return model, history, best["epoch"]
    return model, history, cfg.epochs


def split_indices(cfg, splits):
    """Rows used to train, to monitor training, and to score the run."""
    if cfg.fold is None:
        train = np.where(splits.split == "train")[0]
        val = np.where(splits.split == "val")[0]
        return train, val, val
    held_out = np.where(splits.fold == cfg.fold)[0]
    train = np.where((splits.fold >= 0) & (splits.fold != cfg.fold))[0]
    if cfg.patience is None:
        return train, held_out, held_out            # held-out fold only plotted
    # Early stopping must not look at the held-out fold: use 10 % of the training folds.
    from sklearn.model_selection import StratifiedGroupKFold
    cv = StratifiedGroupKFold(10, shuffle=True, random_state=C.SEED)
    a, b = next(cv.split(train, splits.label.values[train], splits.group.values[train]))
    return train[a], train[b], held_out


def run(cfg, verbose=False, force=False):
    """Run one experiment, or load it if it is already in results/runs."""
    js, npz = C.RUNS_DIR / f"{cfg.name}.json", C.RUNS_DIR / f"{cfg.name}.npz"
    if js.exists() and npz.exists() and not force:
        return json.loads(js.read_text())
    splits = make_splits(build_index())
    images = load_images(cfg.size)
    labels = torch.tensor(splits.label.values.copy(), device=DEVICE)
    train_idx, monitor_idx, score_idx = split_indices(cfg, splits)
    t0 = time.time()
    model, history, kept = fit(cfg, images, labels, train_idx, monitor_idx, verbose)
    result = {"config": asdict(cfg), "history": history, "kept_epoch": kept, "epochs_run": len(history),
              "seconds": time.time() - t0}

    def score(idx):
        prob = predict(model, images, torch.as_tensor(idx, device=DEVICE), cfg.tta).softmax(1).cpu().numpy()
        return prob.astype(np.float32), metrics(splits.label.values[idx], prob.argmax(1))

    prob, result["val"] = score(score_idx)
    arrays = {"val_idx": score_idx, "val_prob": prob}
    if cfg.save_test:
        test_idx = np.where(splits.split == "test")[0]
        arrays["test_idx"] = test_idx
        arrays["test_prob"], result["test"] = score(test_idx)
    if cfg.save_model:
        torch.save(model.state_dict(), C.CKPT_DIR / f"{cfg.name}.pt")
    np.savez_compressed(npz, **arrays)
    js.write_text(json.dumps(result, indent=1))
    return result
