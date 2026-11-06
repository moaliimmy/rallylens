"""TrackNetV2-style ball heatmap model, written from the paper (Sun et al., 2020,
"TrackNetV2: Efficient Shuttlecock Tracking Network").

U-Net with a VGG-like encoder. Input: n consecutive RGB frames stacked on the channel axis
(9 channels for 3 frames, values 0-1). Output: one heatmap (0-1) for the last frame, so the
model is causal and can run live. Every conv block is 3x3 conv -> ReLU -> BatchNorm as in
the paper. Height and width must be divisible by 8 (512x288 is).

Encoder:  [b, b] pool [2b, 2b] pool [4b x3] pool [8b x3]
Decoder:  up + skip [4b x3], up + skip [2b x2], up + skip [b x2], 1x1 conv, sigmoid
TrackNetV2 uses b = 64 (about 11 M parameters).
"""

import cv2
import numpy as np
import torch
from torch import nn


def conv_block(c_in: int, c_out: int, n: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [
            nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(c_out),
        ]
    return nn.Sequential(*layers)


class TrackNet(nn.Module):
    def __init__(self, in_frames: int = 3, base: int = 64) -> None:
        super().__init__()
        b = base
        self.in_frames = in_frames
        self.enc1 = conv_block(3 * in_frames, b, 2)
        self.enc2 = conv_block(b, 2 * b, 2)
        self.enc3 = conv_block(2 * b, 4 * b, 3)
        self.bottom = conv_block(4 * b, 8 * b, 3)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = conv_block(8 * b + 4 * b, 4 * b, 3)
        self.dec2 = conv_block(4 * b + 2 * b, 2 * b, 2)
        self.dec1 = conv_block(2 * b + b, b, 2)
        self.head = nn.Conv2d(b, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits (N, 1, H, W); apply sigmoid for the heatmap (kept out for stable losses)."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d = self.bottom(self.pool(e3))
        d = self.dec3(torch.cat([self.up(d), e3], dim=1))
        d = self.dec2(torch.cat([self.up(d), e2], dim=1))
        d = self.dec1(torch.cat([self.up(d), e1], dim=1))
        return self.head(d)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def decode_heatmap(heat: np.ndarray, threshold: float = 0.5) -> tuple[float, float, float] | None:
    """(x, y, conf) of the ball from one heatmap (H, W, values 0-1), or None.

    Pixels >= threshold form blobs; the blob holding the maximum wins, and its
    heat-weighted centroid is the position (sub-pixel). conf = the maximum value.
    """
    peak = float(heat.max())
    if peak < threshold:
        return None
    mask = (heat >= threshold).astype(np.uint8)
    _, labels = cv2.connectedComponents(mask, connectivity=8)
    py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
    ys, xs = np.nonzero(labels == labels[py, px])
    w = heat[ys, xs]
    return float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), peak
