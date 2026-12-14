"""Acquisition-aware direct velocity predictors for OpenFWI Vel-A."""

import math

import torch
from torch import nn
from torch.nn import functional as F

RECORD_NT = 700


def image_block(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            image_block(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class SpatialInversionNet(nn.Module):
    """Encode each trace, aggregate shots and decode depth at every receiver."""

    def __init__(self, wide=False):
        super().__init__()
        self.architecture = "spatial-wide-v1" if wide else "spatial-v1"
        c0, c1, c2, c3 = (32, 64, 136, 568) if wide else (24, 48, 96, 408)
        trace_width = c0
        self.local = nn.Conv1d(1, trace_width // 2, 9, stride=8, padding=4)
        self.context = nn.Conv1d(1, trace_width // 2, 33, stride=8, padding=16)
        self.time_reduce = nn.Conv1d(trace_width, trace_width, 7, stride=4, padding=3)
        self.geometry = nn.Linear(3, trace_width)
        self.shot_score = nn.Linear(trace_width, 1)
        self.key = nn.Linear(trace_width, trace_width)
        self.depth_query = nn.Parameter(torch.randn(70, trace_width))
        self.time_key = nn.Parameter(torch.randn(math.ceil(RECORD_NT / 32), trace_width))
        self.register_buffer("coordinates", self._coordinates(), persistent=False)

        self.entrance = image_block(trace_width, c0)
        self.down1 = image_block(c0, c1, stride=2)
        self.down2 = image_block(c1, c2, stride=2)
        self.down3 = image_block(c2, c3, stride=2)
        self.coarse = nn.Sequential(*(ResidualBlock(c3) for _ in range(4)))
        self.up2 = image_block(c3 + c2, c2)
        self.up1 = image_block(c2 + c1, c1)
        self.up0 = image_block(c1 + c0, c0)
        self.fine = ResidualBlock(c0)
        self.output = nn.Conv2d(c0, 1, 1)

    @staticmethod
    def _coordinates():
        source = torch.tensor([0, 17, 34, 52, 69], dtype=torch.float32)[:, None] / 69
        receiver = torch.arange(70, dtype=torch.float32)[None, :] / 69
        source, receiver = torch.broadcast_tensors(source, receiver)
        return torch.stack((source, receiver, receiver - source), dim=-1)

    def to_image(self, gather):
        # Only the measured time window enters either convolution.
        traces = gather[:, :, :RECORD_NT, :].permute(0, 1, 3, 2)
        traces = traces.reshape(-1, 1, RECORD_NT)
        encoded = F.silu(torch.cat((self.local(traces), self.context(traces)), dim=1))
        encoded = F.silu(self.time_reduce(encoded)).transpose(1, 2)
        encoded = encoded.reshape(gather.shape[0], 5, 70, *encoded.shape[1:])
        encoded = encoded + self.geometry(self.coordinates)[None, :, :, None, :]
        weights = self.shot_score(encoded).softmax(dim=1)
        features = (weights * encoded).sum(dim=1)
        # Queries are indexed by depth. Keys retain a time coordinate.
        keys = self.key(features) + self.time_key[None, None, :, :]
        scores = (self.depth_query @ keys.transpose(-1, -2)) / math.sqrt(keys.shape[-1])
        image = scores.softmax(dim=-1) @ features
        return image.permute(0, 3, 2, 1).contiguous()

    @staticmethod
    def join(coarse, fine):
        resized = F.interpolate(coarse, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((resized, fine), dim=1)

    def forward(self, gather):
        if gather.ndim != 4 or tuple(gather.shape[1:]) != (5, 1000, 70):
            raise ValueError("expected (batch,5,1000,70) input")
        x0 = self.entrance(self.to_image(gather))
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.coarse(self.down3(x2))
        y2 = self.up2(self.join(x3, x2))
        y1 = self.up1(self.join(y2, x1))
        y0 = self.up0(self.join(y1, x0))
        return self.output(self.fine(y0)).sigmoid()
