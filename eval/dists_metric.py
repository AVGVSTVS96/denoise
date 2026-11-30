"""DISTS 0.1 using torchvision VGG16 and the authors' learned channel weights.

Weights and license in dists_weights are from https://github.com/dingkeyan93/DISTS.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import VGG16_Weights, vgg16


class Dists(nn.Module):
    def __init__(self, *, offline=False):
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1
        if offline:
            path = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
            features = vgg16(weights=None).features
            state = torch.load(path, weights_only=True, map_location="cpu")
            features.load_state_dict(
                {k.removeprefix("features."): v for k, v in state.items() if k.startswith("features.")}
            )
        else:
            features = vgg16(weights=weights).features
        self.stages = nn.ModuleList(features[a:b] for a, b in ((0, 4), (5, 9), (10, 16), (17, 23), (24, 30)))
        kernel = torch.tensor([0.25, 0.5, 0.25])
        self.register_buffer("kernel", kernel[:, None] * kernel)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        weights = torch.load(
            Path(__file__).with_name("dists_weights") / "weights.pt", weights_only=True, map_location="cpu"
        )
        norm = weights["alpha"].sum() + weights["beta"].sum()
        self.register_buffer("alpha", weights["alpha"] / norm)
        self.register_buffer("beta", weights["beta"] / norm)

    def features(self, image):
        yield image
        x = (image - self.mean) / self.std
        for i, stage in enumerate(self.stages):
            if i:
                kernel = self.kernel.expand(x.size(1), 1, 3, 3)
                x = (F.conv2d(x.square(), kernel, stride=2, padding=1, groups=x.size(1)) + 1e-12).sqrt()
            x = stage(x)
            yield x

    def forward(self, x, y):
        score = x.new_ones(len(x))
        widths = (3, 64, 128, 256, 512, 512)
        for a, b, alpha, beta in zip(
            self.features(x), self.features(y), self.alpha.split(widths, 1), self.beta.split(widths, 1)
        ):
            mx, my = a.mean((-1, -2), keepdim=True), b.mean((-1, -2), keepdim=True)
            structure = (2 * mx * my + 1e-6) / (mx.square() + my.square() + 1e-6)
            var = (a - mx).square().mean((-1, -2), keepdim=True) + (b - my).square().mean((-1, -2), keepdim=True)
            cov = (a * b).mean((-1, -2), keepdim=True) - mx * my
            score = score - (alpha * structure + beta * (2 * cov + 1e-6) / (var + 1e-6)).flatten(1).sum(1)
        return score
