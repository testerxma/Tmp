"""Trains the corner detector on synthetic scenes generated on the fly.

  python train.py --sheets DIR --fonts DIR --out DIR --minutes 60
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from decks import load_decks, new_decks
from model import CornerNet, autocast, to_input
from scenes import STRIDE, scene

VEC = 64.0


def targets(labels, size):
    n = size // STRIDE
    heat, ignore = np.zeros((n, n), np.float32), np.zeros((n, n), bool)
    reg, cls = np.zeros((4, n, n), np.float32), np.full((2, n, n), -1, np.int64)
    yy, xx = np.mgrid[0:n, 0:n]
    for x, y, dx, dy, rank, suit, vis in labels:
        gx, gy = x / STRIDE - .5, y / STRIDE - .5
        d2 = (xx - gx) ** 2 + (yy - gy) ** 2
        if vis < .65:       # half an index must be read as nothing, not as a guess
            continue
        inside = 0 <= round(gx) < n and 0 <= round(gy) < n
        if vis < .85 or not inside:
            ignore |= d2 < 9
            continue
        sigma = max(1.0, math.hypot(dx, dy) / 100)
        heat = np.maximum(heat, np.exp(-d2 / (2 * sigma ** 2)) * .98)
        heat[round(gy), round(gx)] = 1
        for cy in range(round(gy) - 1, round(gy) + 2):
            for cx in range(round(gx) - 1, round(gx) + 2):
                if 0 <= cy < n and 0 <= cx < n:
                    reg[:, cy, cx] = gx - cx, gy - cy, dx / VEC, dy / VEC
                    cls[:, cy, cx] = rank, suit
    ignore &= heat < .3
    return heat, ignore, reg, cls


class Scenes(torch.utils.data.IterableDataset):
    def __init__(self, args, seed, train):
        self.args, self.seed, self.train = args, seed, train

    def __iter__(self):
        cv2.setNumThreads(1)
        info = torch.utils.data.get_worker_info()
        seed = self.seed + (info.id if info else 0)
        keep = (lambda i: i % 7 != 0) if self.train else (lambda i: i % 7 == 0)  # unseen fonts for validation
        decks = load_decks(self.args.sheets, self.args.fonts, self.args.decks, seed, keep)
        more = new_decks(self.args.sheets, self.args.fonts, seed + 1000, keep)
        if not self.train:
            decks = decks[4:]
        rng = np.random.default_rng(seed)
        while True:
            if self.train and rng.random() < .02:
                decks[int(rng.integers(4, len(decks)))] = next(more)
            img, labels = scene(rng, decks, self.args.size)
            yield (img, *targets(labels, self.args.size))


def loss_fn(out, heat, ignore, reg, cls):
    p = torch.sigmoid(out[:, 0]).clamp(1e-4, 1 - 1e-4)
    pos = heat == 1
    n = pos.sum().clamp(min=1)
    l_pos = -((1 - p) ** 2 * p.log())[pos].sum()
    l_neg = -((1 - heat) ** 4 * p ** 2 * (1 - p).log())[~pos & ~ignore].sum()
    m = cls[:, 0] >= 0
    k = m.sum().clamp(min=1)
    o = out.permute(0, 2, 3, 1)[m]
    t = reg.permute(0, 2, 3, 1)[m]
    l_off = F.l1_loss(o[:, 1:3], t[:, :2], reduction="sum") / k
    l_vec = F.smooth_l1_loss(o[:, 3:5], t[:, 2:], reduction="sum", beta=.1) / k
    l_rank = F.cross_entropy(o[:, 5:18], cls[:, 0][m], reduction="sum") / k
    l_suit = F.cross_entropy(o[:, 18:22], cls[:, 1][m], reduction="sum") / k
    return (l_pos + l_neg) / n + .3 * l_off + l_vec + l_rank + l_suit


@torch.no_grad()
def validate(model, batches):
    """Recall and class accuracy at labelled corners, and false peaks per image."""
    model.eval()
    hit = right = total = false = images = 0
    for img, heat, ignore, _, cls in batches:
        out = model(to_input(img))
        p = torch.sigmoid(out[:, :1])
        peak = ((F.max_pool2d(p, 3, 1, 1) == p) & (p > .4))[:, 0]
        near = F.max_pool2d(peak[:, None].float(), 5, 1, 2)[:, 0] > 0
        pos = heat == 1
        total += pos.sum().item()
        hit += (near & pos).sum().item()
        ok = (out[:, 5:18].argmax(1) == cls[:, 0]) & (out[:, 18:22].argmax(1) == cls[:, 1])
        right += (near & pos & ok).sum().item()
        false += (peak & (heat < .05) & ~ignore).sum().item()
        images += len(img)
    model.train()
    return hit / total, right / total, false / images


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sheets", required=True)
    a.add_argument("--fonts", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--minutes", type=float, default=60)
    a.add_argument("--size", type=int, default=320)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--decks", type=int, default=50)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--resume")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)

    seed = int(time.time())
    model = CornerNet().to(memory_format=torch.channels_last)
    if args.resume:
        model.load_state_dict(torch.load(args.resume))
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=1e-2)
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    val = []
    for b in torch.utils.data.DataLoader(Scenes(args, 7, False), args.batch):
        val.append(b)
        if len(val) == 12:
            break
    data = iter(torch.utils.data.DataLoader(Scenes(args, seed, True), args.batch, num_workers=args.workers, prefetch_factor=6))
    start, step, avg, last = time.time(), 0, 0.0, 0.0
    while (t := (time.time() - start) / 60 / args.minutes) < 1:
        for g in opt.param_groups:      # warm up, then cosine on wall-clock time
            g["lr"] = args.lr * min(1, (step + 1) / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * t)))
        img, *y = next(data)
        with autocast():
            out = model(to_input(img).contiguous(memory_format=torch.channels_last))
        loss = loss_fn(out.float(), *y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        step += 1
        d = min(.998, step / (step + 20))
        for k, v in model.state_dict().items():
            ema[k] = v.clone() if not v.is_floating_point() else ema[k].mul_(d).add_(v, alpha=1 - d)
        avg = .98 * avg + .02 * loss.item() if step > 1 else loss.item()
        if time.time() - last > 180:
            last = time.time()
            live = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema)
            r, c, f = validate(model, val)
            torch.save(ema, f"{args.out}/model.pt")
            model.load_state_dict(live)
            print(f"{(time.time() - start) / 60:5.1f} min  step {step}  loss {avg:.3f}  recall {r:.3f}  correct {c:.3f}  false/img {f:.2f}", flush=True)
    model.load_state_dict(ema)
    torch.save(ema, f"{args.out}/model.pt")
    print("final", validate(model, val))


if __name__ == "__main__":
    main()
