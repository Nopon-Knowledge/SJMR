"""Train the SJMR stages on saved Ultralytics detection batches."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from ultralytics.utils.loss import v8DetectionLoss

from detector import RegionalDetector
from sjmr_io import save_checkpoint
from supervision import Replay, probe_masks


def image_batches(paths, device):
    for index in torch.randperm(len(paths)).tolist():
        batch = torch.load(paths[index], map_location="cpu", weights_only=True)
        yield {k: batch[k].to(device) for k in ("img", "batch_idx", "cls", "bboxes")}


def train_probe(model, batches, optimizer, criterion):
    model.train()
    for batch in batches:
        image = batch["img"]
        cache, features = model.prefix(image)
        prediction = model.suffix(
            cache, features, probe_masks(len(image), image.device)
        )
        loss = criterion(prediction, batch)[0].sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def train_router(model, batches, optimizer, scale):
    controller = model.controller
    for batch in batches:
        replay = Replay(model, batch)
        descriptors = controller.describe(replay.features)[0]
        mask = descriptors.new_ones(100)
        cell = torch.randint(len(mask), ()).item()
        target = replay.router_label(mask, cell) / scale
        loss = F.mse_loss(controller.router(descriptors[cell]).squeeze(), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def single_examples(model, batch, scale):
    replay = Replay(model, batch)
    controller = model.controller
    descriptors = controller.describe(replay.features)[0]
    initial = controller.initial_gains(descriptors)
    current = initial.clone()
    targets = replay.targets(replay.prediction(torch.ones_like(current)))
    for _ in range(8):
        cells = (current < 1).nonzero().flatten()
        if not len(cells):
            break
        base = replay.value(replay.prediction(current), targets)
        gains = []
        for cell in cells:
            mask = current.clone()
            mask[cell] = 1
            gains.append(base - replay.value(replay.prediction(mask), targets))
        labels = torch.stack(gains) / scale
        inputs = controller.single_features(descriptors, initial, current)
        yield inputs[cells], labels
        best = labels.argmax()
        if labels[best] <= 0:
            break
        current[cells[best]] = 1


def train_single(model, batches, optimizer, scale):
    """Accumulate signed teacher examples across images in batches of 4096."""
    features, labels = [], []
    count = 0

    def update():
        prediction = model.controller.single(torch.cat(features)).flatten()
        loss = F.mse_loss(prediction, torch.cat(labels))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        features.clear()
        labels.clear()

    for batch in batches:
        for x, y in single_examples(model, batch, scale):
            while len(y):
                take = min(4096 - count, len(y))
                features.append(x[:take])
                labels.append(y[:take])
                count += take
                x, y = x[take:], y[take:]
                if count == 4096:
                    update()
                    count = 0
    if count:
        update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {"probe": 300, "router": 30, "single": 30, "edges": 1}
    parser.add_argument("stage", choices=defaults)
    parser.add_argument("batches", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--base", default="yolo11n.yaml")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument(
        "--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0"
    )
    args = parser.parse_args()
    paths = sorted(args.batches.glob("*.pt"))
    if not paths or args.output.resolve() in {p.resolve() for p in paths}:
        parser.error("supply a nonempty batch directory and a separate output path")
    if not math.isfinite(args.scale) or args.scale <= 0:
        parser.error("--scale must be positive and finite")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be positive")
    epochs = args.epochs or defaults[args.stage]
    if args.stage == "edges" and epochs != 1:
        parser.error("edge collection visits each image once")
    if args.stage != "probe" and not args.weights:
        parser.error("--weights is required after the probe stage")

    torch.manual_seed(args.seed)
    model = RegionalDetector(args.base).to(args.device)
    if args.weights:
        model.load_state_dict(
            torch.load(args.weights, map_location="cpu", weights_only=True)
        )
    controller = model.controller
    if args.stage == "edges":
        records = []
        for batch in image_batches(paths, args.device):
            record = Replay(model, batch).pair_record()
            if record is not None:
                records.append(record)
        if not records:
            parser.exit(
                1,
                "No eligible stopping states. Check the trained router and single head.\n",
            )
        save_checkpoint(records, args.output)
        print(f"Saved {len(records)} eligible stops from {len(paths)} images.")
        return

    if args.stage == "probe":
        criterion = v8DetectionLoss(model.base)
        optimizer = torch.optim.SGD(
            model.parameters(), 0.01, momentum=0.937, weight_decay=0.0005
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, epochs, eta_min=0.0001
        )
    elif args.stage == "router":
        optimizer = torch.optim.AdamW(
            [*controller.projections.parameters(), *controller.router.parameters()],
            lr=0.001,
            weight_decay=0.0001,
        )
    else:
        optimizer = torch.optim.Adam(controller.single.parameters(), lr=0.001)
    for epoch in range(epochs):
        batches = image_batches(paths, args.device)
        if args.stage == "probe":
            train_probe(model, batches, optimizer, criterion)
            schedule.step()
        elif args.stage == "router":
            train_router(model, batches, optimizer, args.scale)
        else:
            train_single(model, batches, optimizer, args.scale)
        save_checkpoint(model.state_dict(), args.output)
        print(f"{args.stage} {epoch + 1}/{epochs} saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
