"""One training run: fixed number of epochs, no early stopping, metrics logged at log-spaced epochs.

Pairing: for a given seed, the data subset, noisy labels, initial weights and mini-batch order are
identical across learning rates, so arms differ only in the learning rate.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import data as data_mod
from .models import build, n_params


@dataclass
class RunConfig:
    dataset: str = "mnist"
    model: str = "mlp"
    width: int = 16
    lr: float = 1e-3
    seed: int = 0
    epochs: int = 300
    batch_size: int = 128
    n_train: int = 4000
    n_val: int = 1000
    noise: float = 0.2
    augment: bool = False
    weight_decay: float = 0.0
    amp: bool = False          # bf16 autocast on CUDA (for conv nets)
    n_evals: int = 40          # number of log-spaced evaluation epochs
    device: str = "auto"


def eval_epochs(epochs: int, n_evals: int) -> list[int]:
    pts = np.unique(np.round(np.geomspace(1, epochs, n_evals)).astype(int))
    return sorted(set(pts.tolist()) | {epochs})


def augment_batch(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random crop (4 px zero padding) + horizontal flip, per sample, on the input's device."""
    b, c, h, w = x.shape
    p = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    rows = (i[:, None] + torch.arange(h, device=x.device))[:, None, :, None]
    cols = (j[:, None] + torch.arange(w, device=x.device))[:, None, None, :]
    out = p[torch.arange(b, device=x.device)[:, None, None, None], torch.arange(c, device=x.device)[None, :, None, None], rows, cols]
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


@torch.no_grad()
def predict(model, x: torch.Tensor, y: torch.Tensor, amp: bool, bs: int = 4096):
    model.eval()
    preds, loss_sum = [], 0.0
    for s in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x[s:s + bs])
        logits = logits.float()
        loss_sum += F.cross_entropy(logits, y[s:s + bs], reduction="sum").item()
        preds.append(logits.argmax(1))
    return torch.cat(preds), loss_sum / len(x)


def measure(model, d: data_mod.Data, amp: bool) -> dict:
    out = {}
    for name, sp in (("train", d.train), ("val", d.val), ("test", d.test)):
        pred, loss = predict(model, sp.x, sp.y, amp)
        hit = pred == sp.y
        out[f"{name}_loss"] = loss
        out[f"{name}_err"] = 1.0 - hit.float().mean().item()
        if name == "train":
            nz = sp.noisy
            # Share of noisy-labeled training samples whose *wrong* label the model reproduces.
            out["train_noisy_memorized"] = hit[nz].float().mean().item() if nz.any() else float("nan")
            out["train_clean_err"] = 1.0 - hit[~nz].float().mean().item()
    return out


def run(cfg: RunConfig, d: data_mod.Data | None = None) -> dict:
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    amp = cfg.amp and device.type == "cuda"
    if d is None:
        d = data_mod.load(cfg.dataset, cfg.n_train, cfg.n_val, cfg.noise, data_seed=cfg.seed)
    d = d.to(device)

    torch.manual_seed(cfg.seed)  # same initial weights for every learning rate at this seed
    model = build(cfg.model, cfg.width, d.num_classes, d.input_shape).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)  # same mini-batch order for every learning rate at this seed

    evals, history = set(eval_epochs(cfg.epochs, cfg.n_evals)), []
    n = len(d.train)
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device, generator=gen)
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            xb, yb = d.train.x[idx], d.train.y[idx]
            if cfg.augment:
                xb = augment_batch(xb, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in evals:
            m = measure(model, d, amp)
            m["epoch"] = epoch
            if not np.isfinite(m["train_loss"]):
                history.append(m)
                break  # diverged; keep the record so it shows up in the analysis
            history.append(m)

    return {
        "config": asdict(cfg),
        "n_params": n_params(model),
        "history": history,
        "final": history[-1],
        "diverged": not np.isfinite(history[-1]["train_loss"]),
        "time_s": time.time() - t0,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
    }
