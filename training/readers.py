"""Trains the two readers that look at a card whose place and direction are known.

  python readers.py index --sheets DIR --fonts DIR --out DIR --minutes 60
  python readers.py pips --sheets DIR --fonts DIR --out DIR --minutes 60

One reads the index in a corner, upright and enlarged. The other looks at the whole card but only at its pips:
how many there are and which shape they have. Two readers of different prints hardly ever make the same mistake.
To keep them apart, the cards drawn here have the index of some other card in their corners. The one print
says nothing about the other, so each network learns to look only at its own.
"""
import argparse
import glob
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from decks import CARD_H, CARD_W, Style, court_art, kennard_decks
from model import INDEX_H, INDEX_W, PIPS_H, PIPS_W, IndexNet, PipNet, autocast, to_input
from scenes import Table, _back, _apply, degrade

# How a card is laid out in the pictures given to the networks, and what is taken for granted about cards to get it
# there. The same numbers are in src/readers.rs.
CARD_IN_VIEW = .86      # height of the card, as a fraction of the view of it
INDEX_VIEW = .4         # height of the view of an index, as a fraction of the card
INDEX_ANGLE = 38.5      # between the long side of a card and the line from its centre to an index, in degrees
INDEX_REACH = .46       # length of that line, as a fraction of the card's height


def view(img, center, up, s, w, h):
    """A piece of the picture of w x h pixels, `s` times smaller, with `up` pointing up."""
    down = np.array(up) / -math.hypot(*up) * s
    right = np.array([down[1], -down[0]])
    k = max(1, math.ceil(s))
    m = np.zeros((2, 3))
    m[:, 0], m[:, 1] = right / k, down / k
    m[:, 2] = np.array(center) - right * (w - 1 / k) / 2 - down * (h - 1 / k) / 2
    out = cv2.warpAffine(img, m, (w * k, h * k), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA) if k > 1 else out


def turned(v, degrees):
    a = math.radians(degrees)
    return v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)


RANK_WEIGHTS = [1.5] + 9 * [1] + 3 * [2.5]


class Printer:
    """Cards whose corners do not belong to their middles, in a slowly changing choice of styles."""

    def __init__(self, sheets, fonts, n, seed):
        self.rng = random.Random(seed)
        self.free = kennard_decks(sheets)
        self.court, self.fonts, self.n = court_art(self.free[0]), fonts, n
        self.styles = []

    def one(self):
        if len(self.styles) < self.n:
            self._new_style()
        elif self.rng.random() < .003:
            self.styles.pop(self.rng.randrange(self.n))
            self._new_style()
        return self.rng.choice(self.styles)

    def _new_style(self):
        style = Style(self.rng, self.fonts, self.court)
        self.styles.append((style, [style.middle(r, s).astype(np.uint8) for r in range(13) for s in range(4)]))

    def card(self, style, middles):
        """Picture, index box, rank and suit of the middle, rank and suit of the index."""
        rng = self.rng
        # Letters come in more kinds than digits.
        middle, index = ((rng.choices(range(13), RANK_WEIGHTS)[0], rng.randrange(4)) for _ in range(2))
        img = middles[middle[0] * 4 + middle[1]].copy()
        return img, style.add_index(img, *index), middle, index


CORNERS = [(0, 0), (1, 0), (1, 1), (0, 1)]      # right, bottom; clockwise from the top left


def card_sample(rng, printer):
    """What the program will show the network for one card: the view, rank, suit, and whether it is a card at all.
    None if no index of the card can be seen, because then the program does not know of it."""
    style, middles = printer.one()
    height = math.exp(rng.uniform(math.log(50), math.log(260)))     # larger cards are made smaller for the view
    size = int(height * 1.45)
    table = Table(rng, size, height)
    angle = rng.uniform(0, 2 * math.pi)
    x, y = size / 2 + rng.normal(0, .05, 2) * height

    def lay(dx, dy, turn):
        img = _back(rng) if rng.random() < .1 else printer.card(style, middles)[0]
        table.put(img, x + dx * height, y + dy * height, angle + turn)

    def scattered(near, far):
        d, a = rng.uniform(near, far), rng.uniform(0, 2 * math.pi)
        turn = rng.choice([0, 0, 0, math.pi / 2]) + rng.normal(0, .12) if rng.random() < .8 else rng.uniform(0, 6)
        lay(d * math.cos(a), d * math.sin(a), turn)

    hand = rng.random() < .55       # one of several cards that cover each other, and not the last one
    step, fan = turned((rng.choice([-1, 1]) * rng.uniform(.08, .5), rng.choice([-1, 1]) * rng.uniform(0, .5)), math.degrees(angle)), rng.normal(0, .12)
    for _ in range(int(rng.choice([0, 1, 2, 3], p=[.4, .3, .2, .1]))):
        scattered(.05, .9)
    if hand and rng.random() < .5:
        lay(-step[0], -step[1], -fan)
    img, box, middle, _ = printer.card(style, middles)
    table.put(img, x, y, angle, True)
    card = len(table.placed)
    if hand:
        for i in range(1, int(rng.integers(2, 5))):
            lay(step[0] * i, step[1] * i, fan * i + rng.normal(0, .03))
    else:
        for _ in range(int(rng.choice([0, 1, 2], p=[.7, .2, .1]))):
            scattered(.45, 1)
    table.clutter(int(rng.choice([0, 1, 2], p=[.75, .15, .1])))

    index = {c: table.index(card, box, *c) for c in (CORNERS if style.four_corners else CORNERS[::2])}
    noise = rng.uniform(0, .02) * height
    at = {c: np.array(index[c][:2]) + rng.normal(0, 1, 2) * noise for c in index if index[c][2] > .8}
    if not at:
        return None
    is_card = rng.random() > .14
    pairs = [(a, b) for a, b in ((CORNERS[0], CORNERS[2]), (CORNERS[1], CORNERS[3])) if a in at and b in at]
    true_center = np.array(_apply(table.placed[card - 1][0], CARD_W / 2, CARD_H / 2))
    if pairs:
        a, b = pairs[int(rng.integers(len(pairs)))]
        center, reach = (at[a] + at[b]) / 2, (at[a] - at[b]) / 2
    else:                                       # the first network points to the centre, but not exactly
        a = list(at)[int(rng.integers(len(at)))]
        rough = rng.choice([1, 3], p=[.75, .25])
        reach = np.array(turned(at[a] - true_center, rng.normal(0, 4 * rough))) * math.exp(rng.normal(0, .05 * rough))
        center = at[a] - reach
    side = 1 if a in (CORNERS[0], CORNERS[2]) else -1
    if len(at) == 4 and rng.random() < .7:      # all four show which way the card lies
        up = at[CORNERS[0]] + at[CORNERS[1]] - 2 * center
        up = up / np.hypot(*up) * np.hypot(*reach)
        if not is_card:
            up = turned(up, 90)
    else:                                       # if it is no card, it was taken for the other kind of corner
        up = turned(reach, INDEX_ANGLE * side * (1 if is_card else -1))
    if not is_card and rng.random() < .3:       # or there is none at all
        center, up = rng.uniform(0, size, 2), turned(up, rng.uniform(0, 360))
        if np.hypot(*(center - true_center)) < .25 * height:
            return None
    if rng.random() < .5:
        up = -np.array(up)
    picture = degrade(rng, table.img, height)
    if rng.random() < .15:                      # out of focus
        picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(.005, .018) * height)
    picture = shaken(rng, picture, height)
    tall = math.hypot(*reach) / INDEX_REACH     # how tall the card seems to be
    return view(picture, center, up, tall / (PIPS_H * CARD_IN_VIEW), PIPS_W, PIPS_H), *middle, float(is_card)


def shaken(rng, picture, height):
    """A shaken camera shows everything twice."""
    if rng.random() > .1:
        return picture
    k, (dx, dy) = rng.uniform(.25, .6), rng.normal(0, .015, 2) * height
    moved = cv2.warpAffine(picture, np.array([[1, 0, dx], [0, 1, dy]], np.float64), picture.shape[1::-1], borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(picture, 1 - k, moved, k, 0)


def index_sample(rng, printer):
    """What the program will show the network for one index: the view, rank and suit. None if it is covered."""
    style, middles = printer.one()
    # Most ranks are at least 7 pixels tall. From smaller ones there is little to learn.
    legible = 7 * CARD_H / style.rh if rng.random() < .88 else 60
    height = math.exp(rng.uniform(math.log(min(max(legible, 60), 300)), math.log(420)))
    size = int(height * .62)                    # no more of the table than the view may show
    table = Table(rng, size, height)
    angle, middle = rng.uniform(0, 2 * math.pi), size / 2
    img, box, _, index = printer.card(style, middles)
    corner = CORNERS[int(rng.integers(4))] if style.four_corners else CORNERS[2 * int(rng.integers(2))]
    # The card is laid so that this index comes to lie in the middle.
    ix, iy = CARD_W - box[0] if corner[0] else box[0], CARD_H - box[1] if corner[1] else box[1]
    dx, dy = turned(((CARD_W / 2 - ix) * height / CARD_H, (CARD_H / 2 - iy) * height / CARD_H), math.degrees(angle))
    dy = dy * table.tilt[0]

    def lay(x, y, turn):
        table.put(printer.card(style, middles)[0] if rng.random() < .9 else _back(rng), x, y, angle + turn)

    for _ in range(int(rng.choice([0, 1, 2], p=[.45, .35, .2]))):
        lay(*(middle + rng.normal(0, .5, 2) * height), rng.normal(0, .15) if rng.random() < .7 else rng.uniform(0, 6))
    table.put(img, middle + dx, middle + dy, angle, True)
    card = len(table.placed)
    if rng.random() < .5:                       # the next card of a hand, which covers all but the corner
        x, y = turned((rng.uniform(.05, .3) * rng.choice([-1, 1]), rng.uniform(0, .3) * rng.choice([-1, 1])), math.degrees(angle))
        lay(middle + dx + x * height, middle + dy + y * height, rng.normal(0, .08))
    if rng.random() < .15:
        table.clutter(1)
    x, y, seen = table.index(card, box, *corner)
    if seen < .8:
        return None
    center = np.array(_apply(table.placed[card - 1][0], CARD_W / 2, CARD_H / 2))
    at = np.array([x, y]) + rng.normal(0, rng.uniform(0, .015), 2) * height
    # How the card lies is known from its corners, or guessed from this one.
    rough = rng.choice([1, 3], p=[.8, .2])
    reach = np.array(turned(at - center, rng.normal(0, 4 * rough))) * math.exp(rng.normal(0, .05 * rough))
    up = turned(reach, INDEX_ANGLE if corner in (CORNERS[0], CORNERS[2]) else -INDEX_ANGLE)
    picture = shaken(rng, degrade(rng, table.img, height, legible), height)
    return view(picture, at, up, math.hypot(*reach) / INDEX_REACH * INDEX_VIEW / INDEX_H, INDEX_W, INDEX_H), *index


class Samples(torch.utils.data.IterableDataset):
    """Batches of the views, and of each label that goes with them."""

    def __init__(self, args, seed, train):
        self.args, self.seed, self.train = args, seed, train
        self.sample = {"index": index_sample, "pips": card_sample}[args.what]

    def __iter__(self):
        cv2.setNumThreads(1)
        info = torch.utils.data.get_worker_info()
        seed = self.seed + (info.id if info else 0)
        fonts = sorted(glob.glob(os.path.join(self.args.fonts, "*.ttf")))
        fonts = [f for i, f in enumerate(fonts) if (i % 7 != 0) == self.train]      # unseen fonts for validation
        printer, rng = Printer(self.args.sheets, fonts, self.args.styles, seed), np.random.default_rng(seed)
        while True:
            batch = []
            while len(batch) < 64:
                if (s := self.sample(rng, printer)) is not None:
                    batch.append(s)
            views, *labels = zip(*batch)
            yield torch.from_numpy(np.stack(views)), *(torch.tensor(label) for label in labels)


def pips_loss(out, rank, suit, card):
    m = card > 0
    return (F.cross_entropy(out[m, :13], rank[m]) + F.cross_entropy(out[m, 13:17], suit[m])
            + F.binary_cross_entropy_with_logits(out[:, 17], card))


def index_loss(out, rank, suit):
    return F.cross_entropy(out[:, :13], rank) + F.cross_entropy(out[:, 13:], suit)


@torch.no_grad()
def validate(what, net, batches):
    """How often the reader is right about decks it has not seen, and how often it is wrong and sure."""
    net.eval()
    out, rank, suit, *card = (torch.cat(t) for t in zip(*[(net(to_input(b[0])), *b[1:]) for b in batches]))
    net.train()
    ranks, suits = out[:, :13].softmax(1), out[:, 13:17].softmax(1)
    sure = ranks.max(1).values * suits.max(1).values > .9
    right_rank, right_suit = ranks.argmax(1) == rank, suits.argmax(1) == suit
    if what == "pips":                          # which court it is they do not show
        right_rank = ranks.argmax(1).clamp(max=10) == rank.clamp(max=10)
        ranks = torch.cat([ranks[:, :10], ranks[:, 10:].sum(1, True)], 1)
        sure = (ranks.max(1).values * suits.max(1).values > .9) & (out[:, 17] > 0)
        loss, some = pips_loss(out, rank, suit, *card), card[0] > 0
    else:
        loss, some = index_loss(out, rank, suit), rank >= 0

    def share(x):
        return x[some].float().mean().item()
    return (f"loss {loss:.3f}  rank {share(right_rank):.4f}  suit {share(right_suit):.4f}  "
            f"sure {share(sure):.4f}  wrong and sure {share(sure & ~(right_rank & right_suit)):.4f}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["index", "pips"])
    a.add_argument("--sheets", required=True)
    a.add_argument("--fonts", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--minutes", type=float, default=60)
    a.add_argument("--styles", type=int, default=30)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--reuse", type=float, default=1.5)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--resume")
    args = a.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.set_num_threads(args.threads)

    net, loss_fn = {"index": (IndexNet(), index_loss), "pips": (PipNet(), pips_loss)}[args.what]
    net = net.to(memory_format=torch.channels_last)
    if args.resume:
        net.load_state_dict(torch.load(args.resume))
    opt = torch.optim.AdamW(net.parameters(), args.lr, weight_decay=1e-2)
    ema = {k: v.clone() for k, v in net.state_dict().items()}
    val = []
    for b in torch.utils.data.DataLoader(Samples(args, 7, False), None, num_workers=args.workers + args.threads):
        val.append(b)
        if len(val) == 40:
            break
    data = iter(torch.utils.data.DataLoader(Samples(args, int(time.time()), True), None, num_workers=args.workers, prefetch_factor=4))
    # Drawing takes longer than learning, so every view is used several times, from a pool.
    pool, size, drawn, used = None, 40000, 0, 0
    start, step, avg, last = time.time(), 0, 0.0, 0.0
    while (t := (time.time() - start) / 60 / args.minutes) < 1:
        while drawn < 3000 or used > args.reuse * drawn:
            new = next(data)
            pool = pool or [torch.empty((size, *x.shape[1:]), dtype=x.dtype) for x in new]
            at = torch.arange(drawn, drawn + len(new[0])) % size
            for p, x in zip(pool, new):
                p[at] = x
            drawn += len(at)
        at = torch.randint(min(drawn, size), (args.batch,))
        img, *y = (p[at] for p in pool)
        used += len(at)
        if args.what == "pips" and step % 2:    # a card looks the same upside down
            img = img.flip(1, 2)
        for g in opt.param_groups:              # warm up, then cosine on wall-clock time
            g["lr"] = args.lr * min(1, (step + 1) / 100) * (.02 + .98 * .5 * (1 + math.cos(math.pi * t)))
        with autocast():
            out = net(to_input(img).contiguous(memory_format=torch.channels_last))
        loss = loss_fn(out.float(), *y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
        opt.step()
        step += 1
        d = min(.998, step / (step + 20))
        for k, v in net.state_dict().items():
            ema[k] = v.clone() if not v.is_floating_point() else ema[k].mul_(d).add_(v, alpha=1 - d)
        avg = .98 * avg + .02 * loss.item() if step > 1 else loss.item()
        if time.time() - last > 120:
            last = time.time()
            live = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(ema)
            torch.save(ema, f"{args.out}/{args.what}.pt")
            print(f"{(time.time() - start) / 60:5.1f} min  step {step}  drawn {drawn}  loss {avg:.3f}  new decks: "
                  + validate(args.what, net, val), flush=True)
            net.load_state_dict(live)
    net.load_state_dict(ema)
    torch.save(ema, f"{args.out}/{args.what}.pt")
    print("final", validate(args.what, net, val))


if __name__ == "__main__":
    main()
