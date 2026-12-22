"""Exports a checkpoint to ONNX with a dynamic height and width.

  python export.py model.pt ../models/cards.onnx
"""
import sys

import torch

from model import CornerNet


class Exported(torch.nn.Module):
    """Takes RGB float NCHW in 0..255 and returns probabilities, so callers need no constants."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net((x - 128) / 64)
        return torch.cat([torch.sigmoid(o[:, :1]), o[:, 1:5], torch.softmax(o[:, 5:18], 1), torch.softmax(o[:, 18:], 1)], 1)


net = CornerNet()
if sys.argv[1] != "random":
    net.load_state_dict(torch.load(sys.argv[1]))
torch.onnx.export(Exported(net.eval()), torch.zeros(1, 3, 736, 1280), sys.argv[2], input_names=["image"],
                  output_names=["cells"], dynamic_axes={"image": {2: "h", 3: "w"}, "cells": {2: "h4", 3: "w4"}},
                  opset_version=17, dynamo=False)
