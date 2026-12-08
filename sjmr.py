"""SJMR controller. One image per policy trajectory."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def mlp(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(), nn.Linear(hidden, 1))


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Linear(c, 16) for c in (64, 128, 128))
        self.router = mlp(48, 24)
        self.single = mlp(151, 24)
        self.pair = mlp(200, 32)
        cells = torch.arange(100)
        self.register_buffer(
            "pos", (torch.stack((cells // 10, cells % 10), 1) + 0.5) / 10
        )
        self.register_buffer(
            "edges",
            torch.tensor(
                [
                    (i, j)
                    for i in range(100)
                    for j in (i + 1, i + 10)
                    if j < 100 and (j == i + 10 or i % 10 < 9)
                ]
            ),
        )

    def describe(self, features):
        return torch.cat(
            [
                proj(F.adaptive_avg_pool2d(x, 10).flatten(2).transpose(1, 2))
                for proj, x in zip(self.projections, features)
            ],
            -1,
        )

    def initial_gains(self, descriptors):
        return self.router(descriptors).flatten().clamp(max=0).exp()

    def single_features(self, descriptors, initial, current):
        return torch.cat(
            (descriptors, initial[:, None], current.expand(len(current), -1), self.pos),
            1,
        )

    def pair_features(self, h, a, c, edges):
        i, j = edges.T
        return torch.cat(
            (
                h[i] + h[j],
                (h[i] - h[j]).abs(),
                a[i].minimum(a[j])[:, None],
                a[i].maximum(a[j])[:, None],
                (self.pos[i] - self.pos[j]).abs(),
                c.expand(len(i), -1),
            ),
            1,
        )

    def eligible_edges(self, c):
        return self.edges[(c[self.edges] < 1).all(1)]

    @torch.no_grad()
    def restore(self, h, cap=8, threshold=0.12, *, allow_pair=True):
        a = self.initial_gains(h)
        c = a.clone()
        actions = []
        spent = 0
        paired = False
        while spent < cap and (c < 1).any():
            x = self.single_features(h, a, c)
            scores = self.single(x).flatten().masked_fill(c >= 1, -torch.inf)
            i = scores.argmax()
            if scores[i] > 0:
                ids = i.reshape(1)
            else:
                if not allow_pair or paired or spent + 2 > cap:
                    break
                edges = self.eligible_edges(c)
                if not len(edges):
                    break
                scores = self.pair(self.pair_features(h, a, c, edges)).flatten()
                k = scores.argmax()
                if scores[k] <= threshold:
                    break
                ids = edges[k]
                paired = True
            c[ids] = 1
            actions.append(ids.tolist())
            spent += len(ids)
        return c, actions


@torch.no_grad()
def census(controller, c, fixed_target_loss, scale):
    """Caller binds one image and its detached full-mask target bundle."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    base = float(fixed_target_loss(c))

    def gain(ids):
        restored = c.clone()
        restored[list(ids)] = 1
        return (base - float(fixed_target_loss(restored))) / scale

    singles = {i: gain([i]) for i in (c < 1).nonzero().flatten().tolist()}
    pairs = {tuple(e): gain(e) for e in controller.eligible_edges(c).tolist()}
    if not pairs:
        status = "untestable"
    elif max(singles.values()) > 1e-5:
        status = "missed_single"
    elif max(pairs.values()) > 1e-5:
        status = "structural"
    else:
        status = "no_gain"
    return status, singles, pairs
