import torch
from torch import nn
from torch.nn import functional as F
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from sjmr import Controller


class RegionalDetector(nn.Module):
    """YOLO11n with an additional shallow input at the stride-eight neck fusion."""

    def __init__(self, base="yolo11n.yaml"):
        super().__init__()
        self.base = YOLO(base).model
        self.base.args = get_cfg()
        self.controller = Controller()
        self.shallow = nn.Conv2d(64, 256, 1, bias=False)
        nn.init.zeros_(self.shallow.weight)

    def prefix(self, image):
        cache = []
        x = image
        # Layer 14 upsamples the top-down stream; layer 15 normally concatenates
        # it with backbone layer 4. Keep both streams for the gated fusion.
        for layer in self.base.model[:15]:
            x = layer(self.inputs(layer.f, x, cache))
            cache.append(x)
        s = F.adaptive_avg_pool2d(cache[2], x.shape[-2:])
        return cache, (s, x, cache[4])

    @staticmethod
    def inputs(source, x, cache):
        if isinstance(source, int):
            return x if source == -1 else cache[source]
        return [x if i == -1 else cache[i] for i in source]

    def suffix(self, cache, features, mask):
        s, top, intermediate = features
        gates = F.interpolate(mask.reshape(-1, 1, 10, 10), s.shape[-2:], mode="nearest")
        x = torch.cat((top, intermediate), 1) + self.shallow(s * gates)
        cache = [*cache, x]
        for layer in self.base.model[16:]:
            x = layer(self.inputs(layer.f, x, cache))
            cache.append(x)
        return x

    def forward(self, image):
        cache, features = self.prefix(image)
        states = [
            self.controller.restore(h) for h in self.controller.describe(features)
        ]
        masks, actions = zip(*states)
        return self.suffix(cache, features, torch.stack(masks)), list(actions)
