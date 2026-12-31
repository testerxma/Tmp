"""The three networks.

CornerNet finds and reads the index in the corners of cards: a small U-Net that runs at any resolution
divisible by 16. Output, one cell per 4x4 pixels, 22 channels:
  0       heatmap logit: an index (rank + suit corner) is centred here
  1..2    sub-cell offset of that centre, in cells
  3..4    vector from the index to the centre of its card, in units of 64 px
  5..17   rank logits, A 2 .. 10 J Q K
  18..21  suit logits, S H D C

The vector lets the two corners of one card vote for the same centre, so they
collapse into one card while two identical cards side by side stay separate.
"""
import torch
from torch import nn

CHANNELS = 22


def conv(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a, self.b = conv(c, c), nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.b(self.a(x)))


class CornerNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s2 = conv(3, 16, 3, 2)
        self.s4 = nn.Sequential(conv(16, 32, 3, 2), Res(32))
        self.s8 = nn.Sequential(conv(32, 64, 3, 2), Res(64))
        self.s16 = nn.Sequential(conv(64, 96, 3, 2), Res(96), Res(96), Res(96))
        self.up16, self.up8 = conv(96, 64, 1), conv(64, 32, 1)
        self.d8, self.d4 = Res(64), conv(32, 48)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.head = nn.Conv2d(48, CHANNELS, 1)
        nn.init.constant_(self.head.bias[:1], -4.0)

    def forward(self, x):
        s4 = self.s4(self.s2(x))
        s8 = self.s8(s4)
        d8 = self.d8(s8 + self.up(self.up16(self.s16(s8))))
        return self.head(self.d4(s4 + self.up(self.up8(d8))))


PIPS_W, PIPS_H = 112, 160


class PipNet(nn.Module):
    """Reads a whole card, upright or upside down, from a view of PIPS_W x PIPS_H.

    Output: 13 rank logits, 4 suit logits, and one for there being a card in this position at all.
    """

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(3, 16, 3, 2), conv(16, 32, 3, 2), Res(32), conv(32, 64, 3, 2), Res(64), Res(64),
                                  conv(64, 128, 3, 2), Res(128), conv(128, 24, 1))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(24 * (PIPS_H // 16) * (PIPS_W // 16), 128), nn.ReLU(inplace=True),
                                  nn.Dropout(.2), nn.Linear(128, 18))

    def forward(self, x):
        return self.head(self.body(x))


INDEX_W, INDEX_H = 80, 112


class IndexNet(nn.Module):
    """Reads one index, upright in the middle of a view of INDEX_W x INDEX_H. Output: 13 rank logits and 4 suit logits."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(conv(3, 16, 3, 2), conv(16, 32, 3, 2), Res(32), conv(32, 64, 3, 2), Res(64), Res(64),
                                  conv(64, 96, 3, 2), Res(96))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(96 * (INDEX_H // 16) * (INDEX_W // 16), 128), nn.ReLU(inplace=True),
                                  nn.Dropout(.2), nn.Linear(128, 17))

    def forward(self, x):
        return self.head(self.body(x))


def to_input(images):
    """uint8 NHWC BGR -> normalised NCHW RGB."""
    return (images.permute(0, 3, 1, 2).flip(1).float() - 128) / 64


def autocast():
    """16-bit floats, but only on processors that compute with them. Elsewhere they take four times longer."""
    return torch.autocast("cpu", torch.bfloat16, enabled=torch.cpu._is_avx512_bf16_supported())
