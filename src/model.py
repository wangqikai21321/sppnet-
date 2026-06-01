from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SPPOutputs:
    conv1: Tensor
    conv_features: Tensor
    spp_by_level: dict[int, Tensor]
    spp_concat: Tensor


class SmallSPPNet(nn.Module):
    """Compact SPPNet classifier for CIFAR-10 feature visualization."""

    def __init__(self, num_classes: int = 10, spp_levels: tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.spp_levels = spp_levels
        self.spp_channels = 256
        self.spp_bins = sum(level * level for level in spp_levels)
        self.spp_dim = self.spp_bins * self.spp_channels

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, self.spp_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(self.spp_channels)

        self.classifier = nn.Sequential(
            nn.Linear(self.spp_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.25),
            nn.Linear(512, num_classes),
        )

    def extract_features(self, x: Tensor) -> SPPOutputs:
        conv1 = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(conv1, kernel_size=2)
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, kernel_size=2)
        conv_features = F.relu(self.bn3(self.conv3(x)))

        pooled_by_level: dict[int, Tensor] = {}
        for level in self.spp_levels:
            pooled = F.adaptive_max_pool2d(conv_features, output_size=(level, level))
            pooled_by_level[level] = pooled.permute(0, 2, 3, 1).reshape(
                x.size(0), level * level, self.spp_channels
            )

        spp_concat = torch.cat([pooled_by_level[level] for level in self.spp_levels], dim=1)
        return SPPOutputs(
            conv1=conv1,
            conv_features=conv_features,
            spp_by_level=pooled_by_level,
            spp_concat=spp_concat,
        )

    def forward(self, x: Tensor) -> Tensor:
        features = self.extract_features(x)
        return self.classifier(features.spp_concat.flatten(start_dim=1))
