"""Offline teachers for one labeled image in Ultralytics batch format."""

from copy import copy

import torch
from ultralytics.utils.loss import v8DetectionLoss


def probe_masks(batch_size, device):
    mode = torch.rand(batch_size, 1, device=device)
    selected = torch.rand(batch_size, 100, device=device) < 0.2
    continuous = 0.1 + 0.9 * torch.rand(batch_size, 100, device=device)
    regional = torch.where(selected, torch.where(mode < 0.7, 0.0, continuous), 1.0)
    return torch.where(mode < 0.3, 1.0, torch.where(mode < 0.35, 0.0, regional))


class Replay:
    @torch.no_grad()
    def __init__(self, detector, batch):
        if len(batch["img"]) != 1:
            raise ValueError("Replay expects one normalized image")
        self.model = detector.eval()
        self.cache, self.features = detector.prefix(batch["img"])
        self.batch = batch
        self.loss = v8DetectionLoss(detector.base)
        # Keep the training assigner intact. This criterion accepts the frozen
        # assignment directly, without running task-aligned assignment for each edge.
        self.fixed_loss = copy(self.loss)

    def prediction(self, c):
        return self.model.suffix(self.cache, self.features, c)

    @torch.no_grad()
    def targets(self, prediction):
        bundle = []

        def capture(module, inputs, output):
            bundle.append(tuple(t.detach().clone() for t in output))

        hook = self.loss.assigner.register_forward_hook(capture)
        try:
            self.loss(prediction, self.batch)
        finally:
            hook.remove()
        return bundle[0]

    @torch.no_grad()
    def value(self, prediction, bundle):
        self.fixed_loss.assigner = lambda *args, **kwargs: bundle
        return self.fixed_loss(prediction, self.batch)[0].sum()

    @torch.no_grad()
    def router_label(self, c, i):
        off, on = c.clone(), c.clone()
        off[i], on[i] = 0.0, 1.0
        p0, p1 = self.prediction(off), self.prediction(on)
        bundles = [self.targets(p) for p in (p0, p1)]
        return sum(self.value(p0, a) - self.value(p1, a) for a in bundles) / 2

    @torch.no_grad()
    def pair_record(self):
        ctl = self.model.controller
        h = ctl.describe(self.features)[0]
        a = ctl.initial_gains(h)
        c, actions = ctl.restore(h, allow_pair=False)
        edges = ctl.eligible_edges(c)
        if len(actions) > 6 or not len(edges):
            return None
        edges = edges[torch.randperm(len(edges), device=c.device)[:32]]
        targets = self.targets(self.prediction(torch.ones_like(c)))
        base = self.value(self.prediction(c), targets)
        gains = []
        for edge in edges:
            mask = c.clone()
            mask[edge] = 1
            gains.append(base - self.value(self.prediction(mask), targets))
        return tuple(t.cpu() for t in (h, a, c, edges, torch.stack(gains)))
