"""Exports a checkpoint to ONNX.

  python export.py corners run/model.pt ../models/cards.onnx
  python export.py index run/index.pt ../models/index.onnx
  python export.py pips run/pips.pt ../models/pips.onnx

Of several checkpoints it takes the average. If one was trained on from the other, that is often better than both.
"""
import sys

import torch

from model import INDEX_H, INDEX_W, PIPS_H, PIPS_W, CornerNet, IndexNet, PipNet


class Exported(torch.nn.Module):
    """Takes RGB float NCHW in 0..255 and returns probabilities, so callers need no constants."""

    def __init__(self, net, finish):
        super().__init__()
        self.net, self.finish = net, finish

    def forward(self, x):
        return self.finish(self.net((x - 128) / 64))


def corners(o):
    return torch.cat([torch.sigmoid(o[:, :1]), o[:, 1:5], torch.softmax(o[:, 5:18], 1), torch.softmax(o[:, 18:], 1)], 1)


def index(o):
    return torch.cat([torch.softmax(o[:, :13], 1), torch.softmax(o[:, 13:], 1)], 1)


def pips(o):
    return torch.cat([torch.softmax(o[:, :13], 1), torch.softmax(o[:, 13:17], 1), torch.sigmoid(o[:, 17:])], 1)


kind, *checkpoints, out = sys.argv[1:]
net, finish, size, free = {
    "corners": (CornerNet(), corners, (1, 3, 736, 1280), {"image": {0: "n", 2: "h", 3: "w"}, "values": {0: "n", 2: "h4", 3: "w4"}}),
    "index": (IndexNet(), index, (2, 3, INDEX_H, INDEX_W), {"image": {0: "n"}, "values": {0: "n"}}),
    "pips": (PipNet(), pips, (2, 3, PIPS_H, PIPS_W), {"image": {0: "n"}, "values": {0: "n"}}),
}[kind]
states = [torch.load(c) for c in checkpoints]
net.load_state_dict({k: sum(s[k] for s in states) / len(states) if v.is_floating_point() else v for k, v in states[0].items()})
torch.onnx.export(Exported(net.eval(), finish), torch.zeros(size), out, input_names=["image"], output_names=["values"],
                  dynamic_axes=free, opset_version=17, dynamo=False)
