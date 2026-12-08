"""Fit the pair scorer from fixed-target replays of learned single-policy stops."""

import argparse
import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from sjmr import Controller
from sjmr_io import save_checkpoint


def dataset(path, model, generator, scale=None):
    xs, ys = [], []
    for h, a, c, edges, raw_gain in torch.load(
        path, map_location="cpu", weights_only=True
    ):
        if edges.ndim != 2 or edges.shape[1] != 2 or edges.shape[0] != raw_gain.numel():
            raise ValueError(f"{path}: each edge must have one signed gain")
        if not torch.isfinite(raw_gain).all():
            raise ValueError(f"{path}: found a nonfinite gain")
        if not len(edges):
            continue
        ids = torch.randperm(len(edges), generator=generator)[:32]
        xs.append(model.pair_features(h, a, c, edges[ids]))
        ys.append(raw_gain[ids].reshape(-1))
    if not ys:
        raise ValueError(
            f"{path}: no eligible edges; inspect the preceding replay stage"
        )
    labels = torch.cat(ys)
    scale = labels.abs().mean().item() if scale is None else scale
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"{path}: mean absolute gain must be positive and finite; check the probe and replay labels"
        )
    return TensorDataset(torch.cat(xs), labels / scale), scale


def main():
    p = argparse.ArgumentParser()
    for name in ("train", "dev", "output"):
        p.add_argument(name)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    rng = torch.manual_seed(args.seed)
    model = Controller()
    train, scale = dataset(args.train, model, rng)
    dev, _ = dataset(args.dev, model, rng, scale)
    model.pair.to(args.device)
    best = float("inf")
    for lr in (0.0003, 0.001, 0.003):
        torch.manual_seed(args.seed)
        for layer in model.pair:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        opt = torch.optim.AdamW(model.pair.parameters(), lr=lr, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24, eta_min=0.00002)
        for epoch in range(24):
            for x, y in DataLoader(train, 2048, shuffle=True):
                x, y = x.to(args.device), y.to(args.device)
                opt.zero_grad(set_to_none=True)
                F.huber_loss(model.pair(x).flatten(), y).backward()
                torch.nn.utils.clip_grad_norm_(model.pair.parameters(), 1)
                opt.step()
            scheduler.step()
            with torch.no_grad():
                mae = sum(
                    (model.pair(x.to(args.device)).flatten() - y.to(args.device))
                    .abs()
                    .sum()
                    .item()
                    for x, y in DataLoader(dev, 2048)
                ) / len(dev)
            if mae < best:
                best = mae
                save_checkpoint(
                    {
                        "pair": model.pair.state_dict(),
                        "scale": scale,
                        "mae": mae,
                        "lr": lr,
                        "epoch": epoch + 1,
                    },
                    args.output,
                )

    if not math.isfinite(best):
        raise ValueError(
            "No finite development MAE; check the fitting and development features"
        )
    print(f"Best development MAE: {best:.4f}; checkpoint: {args.output}")


if __name__ == "__main__":
    main()
