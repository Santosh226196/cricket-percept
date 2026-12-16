"""BallNet architecture (PyTorch). Imported only for training and export."""
import torch
from torch import nn

IN_FRAMES = 3          # previous, current, next
STRIDE = 2             # heatmap is half the input size


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class BallNet(nn.Module):
    """Small U-Net. Input: (N, 9, H, W), H and W multiples of 8, values 0-1.
    Output: (N, 2, H/2, W/2): channel 0 = ball logit, channel 1 = log ball
    diameter in input pixels."""

    def __init__(self, width=16):
        super().__init__()
        w = width
        self.e1 = block(3 * IN_FRAMES, w)
        self.e2 = block(w, 2 * w)
        self.e3 = block(2 * w, 4 * w)
        self.e4 = block(4 * w, 6 * w)
        self.d3 = block(6 * w + 4 * w, 4 * w)
        self.d2 = block(4 * w + 2 * w, 2 * w)
        self.head = nn.Conv2d(2 * w, 2, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        with torch.no_grad():
            self.head.bias[0] = -4.0          # start with "no ball anywhere"
            self.head.bias[1] = 1.5

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d3 = self.d3(torch.cat([self.up(e4), e3], 1))
        d2 = self.d2(torch.cat([self.up(d3), e2], 1))
        return self.head(d2)
