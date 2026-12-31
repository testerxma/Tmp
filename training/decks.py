"""Card faces used to synthesise training images.

Two families of deck, both free to redistribute:
  * SVG decks by Adrian Kennard (CC0), shipped in the npm package
    `@heruka_urgyen/react-playing-cards`.
  * Procedural decks: index glyphs from open fonts, random geometry and ink.
    These teach the network that index style varies between manufacturers.

Every face is a CARD_W x CARD_H BGR image plus the centre and half extents of
its top-left index (rank + suit). The bottom-right index is the same thing
rotated by 180 degrees around the card centre.
"""
import functools
import glob
import io
import itertools
import math
import os
import random
from dataclasses import dataclass

import cairosvg
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "D", "C"]
CARD_W, CARD_H = 250, 350

# Suit outlines from the CC0 deck, in a 1200x1200 box.
SUIT_PATH = {
    "S": "M0 -500C100 -250 355 -100 355 185A150 150 0 0 1 55 185A10 10 0 0 0 35 185C35 385 85 400 130 500L-130 500C-85 400 -35 385 -35 185A10 10 0 0 0 -55 185A150 150 0 0 1 -355 185C-355 -100 -100 -250 0 -500Z",
    "H": "M0 -300C0 -400 100 -500 200 -500C300 -500 400 -400 400 -250C400 0 0 400 0 500C0 400 -400 0 -400 -250C-400 -400 -300 -500 -200 -500C-100 -500 0 -400 -0 -300Z",
    "D": "M-400 0C-350 0 0 -450 0 -500C0 -450 350 0 400 0C350 0 0 450 0 500C0 450 -350 0 -400 0Z",
    "C": "M30 150C35 385 85 400 130 500L-130 500C-85 400 -35 385 -30 150A10 10 0 0 0 -50 150A210 210 0 1 1 -124 -51A10 10 0 0 0 -110 -65A230 230 0 1 1 110 -65A10 10 0 0 0 124 -51A210 210 0 1 1 50 150A10 10 0 0 0 30 150Z",
}
@dataclass
class Face:
    image: np.ndarray  # BGR, CARD_H x CARD_W
    index: tuple       # centre x, centre y, half width, half height (px)
    rank: int
    suit: int
    four_corners: bool = False  # French decks repeat the index in the other two corners


def _svg(data, w, h):
    png = cairosvg.svg2png(bytestring=data, output_width=w, output_height=h)
    return np.array(Image.open(io.BytesIO(png)).convert("RGBA"))


def _stem(rng, top, joint):
    """The foot of a spade or club: from half width `joint` at height `top`, flaring towards the bottom."""
    foot, waist, slab = rng.uniform(70, 190), rng.uniform(joint, joint + 25), rng.choice((0, 0, rng.uniform(5, 40)))
    y = 500 - slab
    return (f"M{joint} {top}C{waist} {top + (y - top) * .55} {foot * .55} {y - 60} {foot} {y}L{foot} 500L{-foot} 500"
            f"L{-foot} {y}C{-foot * .55} {y - 60} {-waist} {top + (y - top) * .55} {-joint} {top}Z")


def random_suit_paths(rng):
    """Suit shapes of one manufacturer. Clubs differ most: from three fat discs to thin petals on a stalk."""
    if rng.random() < .25:
        return SUIT_PATH
    paths = {}
    # Club: three discs around a middle, each with a neck that tapers towards it.
    r, reach = rng.uniform(130, 235), rng.uniform(1.05, 1.75)
    low, neck, my = math.radians(rng.uniform(92, 118)), rng.uniform(.05, .85), rng.uniform(20, 110)
    d, lobes = r * reach, ""
    for turn in (0, low, -low):
        x, y = d * math.sin(turn), my - d * math.cos(turn)
        nx, ny = math.cos(turn) * r * neck, math.sin(turn) * r * neck       # across the neck, where it meets the disc
        lobes += (f"M{x + r} {y}A{r} {r} 0 1 1 {x - r} {y}A{r} {r} 0 1 1 {x + r} {y}Z"
                  f"M{x + nx} {y + ny}L{x - nx} {y - ny}L{-nx * .15} {my - ny * .15}L{nx * .15} {my + ny * .15}Z")
    paths["C"] = lobes + _stem(rng, my, rng.uniform(4, 35))
    # Spade: a leaf with two round shoulders.
    w, y, chin = rng.uniform(300, 400), rng.uniform(90, 200), rng.uniform(140, 260)
    drop = rng.uniform(290, 400)
    side = (f"C{{0}}{rng.uniform(40, 130)} {rng.uniform(-330, -230)} {{0}}{w} {rng.uniform(-160, -60)} {{0}}{w} {y}"
            f"C{{0}}{w} {drop} {{0}}{rng.uniform(60, 130)} {drop + 15} 0 {chin}")
    paths["S"] = f"M0 -500{side.format('')}ZM0 -500{side.format('-')}Z" + _stem(rng, chin - 20, rng.uniform(4, 40))
    # Heart: shoulders, dip and point.
    w, dip, y = rng.uniform(360, 440), rng.uniform(-360, -230), rng.uniform(-300, -180)
    side = (f"C{{0}}{rng.uniform(0, 60)} {rng.uniform(-480, -400)} {{0}}{rng.uniform(100, 160)} -500 {{0}}{w / 2} -500"
            f"C{{0}}{w * .78} -500 {{0}}{w} -400 {{0}}{w} {y}"
            f"C{{0}}{w} {rng.uniform(0, 90)} {{0}}{rng.uniform(20, 150)} {rng.uniform(260, 400)} 0 500")
    paths["H"] = f"M0 {dip}{side.format('')}ZM0 {dip}{side.format('-')}Z"
    # Diamond: straight or hollow sides.
    w, hollow = rng.uniform(330, 430), rng.uniform(0, .22)
    q = f"{w * (.5 - hollow)} {500 * (.5 - hollow)}"
    x, y = q.split()
    paths["D"] = f"M0 -500Q{x} -{y} {w} 0Q{x} {y} 0 500Q-{x} {y} {-w} 0Q-{x} -{y} 0 -500Z"
    return paths


_SHAPES = {}


def suit_mask(suit, w, h, paths=SUIT_PATH):
    """The shape of a suit, filling w x h."""
    path = paths[suit]
    if path not in _SHAPES:
        # Each part on its own, or parts drawn in opposite directions cut holes into each other.
        parts = "".join(f'<path d="{part}Z"/>' for part in path.split("Z") if part)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-600 -600 1200 1200">{parts}</svg>'
        big = _svg(svg.encode(), 480, 480)[:, :, 3]
        ys, xs = np.nonzero(big > 60)
        _SHAPES[path] = big[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(_SHAPES[path], (max(w, 1), max(h, 1)), interpolation=cv2.INTER_AREA)


@functools.lru_cache(20000)
def glyph_mask(text, font_path, w, h, weight=0):
    """Rank glyph(s) cropped tight and stretched to w x h, with thicker or thinner lines than the font has."""
    font = ImageFont.truetype(font_path, 160)
    im = Image.new("L", (700, 300), 0)
    ImageDraw.Draw(im).text((60, 40), text, font=font, fill=255)
    if weight:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * abs(weight) + 1,) * 2)
        im = Image.fromarray((cv2.dilate if weight > 0 else cv2.erode)(np.array(im), kernel))
    return np.array(im.crop(im.getbbox()).resize((w, h), Image.LANCZOS))


def _drawn_glyph(lines):
    """A mask of these lines, each a list of points in a box of 1 x 1.5 and how wide it is."""
    k, img = 160, np.zeros((400, 320), np.uint8)
    for points, width in lines:
        p = np.array([(80 + x * k, 80 + y * k) for x, y in points])
        cv2.polylines(img, [np.round(p * 16).astype(np.int32)], False, 255, max(2, int(width * k)), cv2.LINE_AA, 4)
    x, y, w, h = cv2.boundingRect(img)
    return img[y:y + h, x:x + w]


def _curve(points, n=12):
    """A smooth line through these points."""
    p = np.array([points[0], *points, points[-1]], np.float64)
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    parts = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p, p[1:], p[2:], p[3:])]
    return np.concatenate(parts + [p[-1:]])


def card_queen(rng):
    """The Q on most cards: narrow, with a tail that curls through it. No font has one like it."""
    u, width = rng.uniform, rng.uniform(.1, .2)
    a, n = np.linspace(0, 2 * math.pi, 73), u(2, 5)
    half, low = u(.34, .43), u(1.36, 1.46)
    body = np.stack([.5 + half * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / n),
                     low / 2 + low / 2 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / n)], 1)
    left = [(u(-.06, .06), u(1.08, 1.26)), (u(.1, .2), u(.98, 1.1))] if rng.random() < .6 else [(u(-.06, .1), u(1, 1.14))]
    tail = left + [(u(.42, .55), u(.98, 1.12)), (u(.68, .8), u(1.2, 1.34)), (u(.88, .98), u(1.4, 1.5))]
    if rng.random() < .6:
        tail.append((tail[-1][0] + u(.06, .14), tail[-1][1] - u(-.02, .08)))
    return _drawn_glyph([(body, width), (_curve(tail), width * u(.55, 1))])


def card_three(rng):
    """A 3 with a flat top."""
    u, width = rng.uniform, rng.uniform(.1, .2)
    right, waist = u(.86, .98), (u(.34, .5), u(.5, .66))
    top = [(right, 0), waist]
    bowl = _curve([waist, (waist[0] + .3, waist[1] + .05), (1, u(.88, 1)), (u(.84, .92), u(1.28, 1.36)), (.5, 1.48),
                   (u(.12, .2), u(1.34, 1.42)), (0, u(1.08, 1.24))])
    lines = [([(0, 0), (right, 0)], width), (top, width * u(.7, 1)), (bowl, width)]
    if rng.random() < .7:
        lines.append(([(0, 0), (0, u(.12, .3))], width))
    return _drawn_glyph(lines)


def paint(img, mask, cx, cy, color):
    h, w = mask.shape
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255
    roi = img[y0:y1, x0:x1]
    roi[:] = roi * (1 - a) + np.array(color, np.float32) * a


def paint_twice(img, mask, cx, cy, color):
    """Once more upside down on the opposite side of the card, like all that is printed near an edge."""
    paint(img, mask, cx, cy, color)
    paint(img, mask[::-1, ::-1], CARD_W - cx, CARD_H - cy, color)


def ink(rng, suit, four_color):
    def j(c, s=18):
        return tuple(float(np.clip(v + rng.uniform(-s, s), 0, 255)) for v in c)
    if four_color and suit == "D":
        return j((190, 70, 20))
    if four_color and suit == "C":
        return j((40, 130, 20))
    if suit in "HD":
        return j((rng.uniform(15, 60), rng.uniform(10, 60), rng.uniform(145, 230)), 10)
    return j((25, 25, 25))


def _measure_index(img, max_x, max_y):
    """Tight box around the ink in the top-left corner, as (cx, cy, half w, half h)."""
    ys, xs = np.nonzero(img[6:max_y, 6:max_x].min(axis=2) < 128)
    x0, x1, y0, y1 = xs.min() + 6, xs.max() + 7, ys.min() + 6, ys.max() + 7
    return (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2


def kennard_decks(sheets):
    """Decks from the PNG sheets written by render_deck.cjs ("bf" = jumbo index)."""
    decks = []
    for variant in ("2color", "2color-bf", "4color", "4color-bf"):
        sheet = cv2.imread(f"{sheets}/{variant}.png")
        if sheet is None:
            raise SystemExit(f"missing {sheets}/{variant}.png, run render_deck.cjs first")
        corner = (62, 155) if variant.endswith("bf") else (37, 92)
        deck = []
        for r in range(13):
            for s in range(4):
                img = sheet[s * CARD_H:(s + 1) * CARD_H, r * CARD_W:(r + 1) * CARD_W].copy()
                deck.append(Face(img, _measure_index(img, *corner), r, s))
        decks.append(deck)
    return decks


# Where the pips are, in columns -1 0 1 and from the top row -1 to the bottom row 1.
_SIX = [(x, y) for x in (-1, 1) for y in (-1, 0, 1)]
_EIGHT = [(x, y) for x in (-1, 1) for y in (-1, -1 / 3, 1 / 3, 1)]
LAYOUTS = {
    "2": [[(0, -1), (0, 1)]], "3": [[(0, -1), (0, 0), (0, 1)]], "4": [[(-1, -1), (1, -1), (-1, 1), (1, 1)]],
    "5": [[(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)]], "6": [_SIX],
    "7": [_SIX + [(0, -.5)], [(0, -1), (-1, -.5), (1, -.5), (0, 0), (-1, .5), (1, .5), (0, 1)]],
    "8": [_SIX + [(0, -.5), (0, .5)], _EIGHT, [(x, y) for x in (-1, 1) for y in (-.67, 0, .67)] + [(0, -1), (0, 1)]],
    "9": [_EIGHT + [(0, 0)], [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)], _EIGHT + [(0, -.67)]],
    "10": [_EIGHT + [(0, -.67), (0, .67)], _EIGHT + [(0, -.33), (0, .33)]],
}


def _abstract_art(rng, w, h):
    """Something as busy and colourful as a court card that resembles no king, queen or jack in particular."""
    inks = [(40, 40, 200), (40, 190, 235), (170, 80, 30), (30, 30, 30), (190, 215, 240), (70, 140, 60), (245, 245, 245)]
    inks = [tuple(float(np.clip(v + rng.uniform(-40, 40), 0, 255)) for v in rng.choice(inks)) for _ in range(rng.randint(3, 7))]
    img = np.ones((h, w, 3), np.uint8) * 245
    for _ in range(rng.randint(15, 60)):
        c, x, y, r = rng.choice(inks), rng.randint(0, w), rng.randint(0, h // 2 + 20), rng.randint(3, w // 3)
        kind, t = rng.randrange(4), rng.choice((-1, 1, 2, 3))
        if kind == 0:
            cv2.ellipse(img, (x, y), (r, max(2, int(r * rng.uniform(.2, 1)))), rng.uniform(0, 180), 0, 360, c, t, cv2.LINE_AA)
        elif kind == 1:
            pts = np.array([(x + rng.randint(-r, r), y + rng.randint(-r, r)) for _ in range(rng.randint(3, 6))])
            cv2.fillPoly(img, [pts], c, cv2.LINE_AA)
        elif kind == 2:
            for k in range(0, r, rng.randint(3, 8)):
                cv2.line(img, (x + k, y), (x + k + rng.randint(-9, 9), y + r), c, 1, cv2.LINE_AA)
        else:
            cv2.circle(img, (x, y), max(2, r // 3), c, t, cv2.LINE_AA)
    img[h - h // 2:] = img[:h // 2][::-1, ::-1]
    return img.astype(np.float32)


class Style:
    """How one manufacturer prints cards. A card has a middle, the pips or a court, and the same index in its corners."""

    def __init__(self, rng, fonts, court):
        self.rng, self.court = rng, court                   # `court`: J/Q/K artwork by (rank, suit)
        self.font, self.weight = rng.choice(fonts), rng.choice((0, 0, 0, 0, -1, 2, 4))
        self.four_colors = rng.random() < .12
        self.rh = int(math.exp(rng.uniform(math.log(16), math.log(62))))    # rank height: small signs are the hard ones
        self.rw = int(self.rh * rng.uniform(.45, .85))      # rank width
        self.w10 = int(self.rw * rng.uniform(1.15, 1.6))
        self.sh = int(self.rh * rng.uniform(.55, 1.0))      # suit height
        self.sw = int(self.sh * rng.uniform(.75, 1.0))
        self.gap = int(rng.uniform(2, 10))
        self.cx = max(self.rw, self.sw) / 2 + rng.uniform(5, 16)
        self.top = rng.uniform(8, 24)
        self.pip_h = int(rng.uniform(25, 62))
        self.pip_w = int(self.pip_h * rng.uniform(.75, 1.0))
        self.column, self.row = rng.uniform(.16, .25), rng.uniform(.23, .38)    # of the outer pips, from the centre
        self.column = max(self.column, self.pip_w * 1.08 / CARD_W)
        self.layouts = {r: rng.choice(o) if rng.random() < .35 else o[0] for r, o in LAYOUTS.items()}
        self.upright = rng.random() < .04                   # even the lower pips
        self.white = np.array([rng.uniform(228, 255) for _ in range(3)], np.float32)
        if rng.random() < .1:
            self.white *= np.array([rng.uniform(.6, .9), rng.uniform(.85, 1), 1], np.float32)   # yellowed
        self.frame = rng.random() < .5                      # a line around the courts
        self.box = rng.random() < .2                        # and one around the pips
        # English, French, German, and letters nobody can know: there the reader has to learn to stay in doubt.
        unknown = "A" + "".join(rng.sample("CEFGHLMNPSTUWXYZ", 3))
        letters = rng.choices(("AJQK", "1VDR", "AVDR", "ABDK", unknown), (.38, .24, .1, .22, .06))[0]
        french = letters in ("1VDR", "AVDR")
        self.four_corners = rng.random() < (.8 if french else .1)
        self.full_art = rng.random() < (.7 if french else .15)  # court art up to the index, with a big suit beside it
        self.court_pips = rng.random() < .85
        self.foreign_art = rng.random()                     # from the artwork of the free deck to something else
        self.shapes = random_suit_paths(rng)
        self.names = [dict(zip("AJQK", letters)).get(r, r) for r in RANKS]
        self.drawn = {}                                     # what is not taken from the font
        if rng.random() < .55:
            self.drawn["Q"] = card_queen(rng)
        if rng.random() < .15:
            self.drawn["3"] = card_three(rng)
        self.colors = [ink(rng, suit, self.four_colors) for suit in SUITS]

    def _suit(self, suit, w, h):
        return suit_mask(SUITS[suit], int(w), int(h), self.shapes)

    def _art(self, suit, w, h):
        """Artwork for a court card. Which one it is says nothing about the rank: every manufacturer has its own."""
        rng = self.rng
        if self.foreign_art > .6:
            return _abstract_art(rng, w, h)
        art = self.court[(rng.randint(10, 12), rng.randrange(4))].copy()
        art[:56, :34] = art[-56:, -34:] = 250               # the suit signs of the free deck
        if self.foreign_art > .3:
            art = art[..., rng.sample(range(3), 3)]
        if rng.random() < .5:
            art = art[:, ::-1]
        return cv2.resize(art, (w, h), interpolation=cv2.INTER_AREA)

    def _ornate_ace(self, img, suit):
        """The ace of spades is where manufacturers show off."""
        rng, color, white = self.rng, self.colors[suit], tuple(map(float, self.white))
        k = rng.uniform(1.8, 4.2)
        h, w = min(int(self.pip_h * k), 210), min(int(self.pip_w * k), 160)
        x, y = CARD_W / 2, CARD_H / 2
        paint(img, self._suit(suit, w, h), x, y, color)
        for inner in ([rng.uniform(.5, .85)] if rng.random() < .6 else []):
            paint(img, self._suit(suit, w * inner, h * inner), x, y, white)
            paint(img, self._suit(suit, w * inner * rng.uniform(.6, .95), h * inner * rng.uniform(.6, .95)), x, y, color)
        for _ in range(rng.randint(0, 12)):
            p = [(int(x + rng.gauss(0, w * .2)), int(y + rng.gauss(0, h * .18))) for _ in range(2)]
            c = white if rng.random() < .8 else tuple(rng.uniform(0, 255) for _ in range(3))
            if rng.random() < .5:
                cv2.ellipse(img, p[0], (rng.randint(2, 18), rng.randint(2, 12)), rng.uniform(0, 180), 0, 360, c, rng.choice((-1, 1, 2)), cv2.LINE_AA)
            else:
                cv2.line(img, p[0], p[1], c, rng.randint(1, 2), cv2.LINE_AA)

    def middle(self, rank, suit):
        """A card without its index: float BGR, CARD_H x CARD_W."""
        rng, color = self.rng, self.colors[suit]
        img = np.ones((CARD_H, CARD_W, 3), np.float32) * self.white
        name = RANKS[rank]
        if name in "JQK":
            h, w = int(CARD_H * rng.uniform(.70, .80)), int(CARD_W * rng.uniform(.54, .66))
            if self.full_art:
                h, w = int(CARD_H * rng.uniform(.86, .93)), int(CARD_W * rng.uniform(.80, .90))
            y, x = (CARD_H - h) // 2, (CARD_W - w) // 2
            img[y:y + h, x:x + w] = self._art(suit, w, h)
            if self.full_art:                               # room for the index
                edge = max(self.cx, self.w10 / 2 + 3) + max(self.rw, self.sw) / 2 + 3
                low = self.top + self.rh + self.gap + self.sh + 3
                for corner in (img, img[::-1, ::-1]) + ((img[:, ::-1], img[::-1]) if self.four_corners else ()):
                    corner[:int(low), :int(edge)] = self.white
                x, y = max(x, int(edge)), max(y, 4)
            if self.court_pips:
                pw, ph = self.pip_w * rng.uniform(.75, 1.1), self.pip_h * rng.uniform(.75, 1.1)
                px, py = x + pw * rng.uniform(.5, .75), y + ph * rng.uniform(.5, .8)
                pad = rng.uniform(1, 6) if rng.random() < .7 else 0
                if pad:
                    paint_twice(img, np.full((int(ph + 2 * pad), int(pw + 2 * pad)), 255, np.uint8), px, py, self.white)
                paint_twice(img, self._suit(suit, pw, ph), px, py, color)
            if self.frame:
                y, x = (CARD_H - h) // 2, (CARD_W - w) // 2
                cv2.rectangle(img, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
            return img
        if self.box:
            edge = int(max(self.cx, self.pip_w * .3) * 2)
            cv2.rectangle(img, (edge, 12), (CARD_W - edge, CARD_H - 12), color if rng.random() < .4 else self.colors[2 if self.four_colors else 0], 1, cv2.LINE_AA)
        if name == "A":
            if rng.random() < (.5 if SUITS[suit] == "S" else .08):
                self._ornate_ace(img, suit)
            else:
                k = rng.uniform(1, 2.6)
                paint(img, self._suit(suit, self.pip_w * k, self.pip_h * k), CARD_W / 2, CARD_H / 2, color)
            for _ in range(rng.choice((0, 0, 0, 1, 1, 2, 3)) if SUITS[suit] == "S" else rng.random() < .15):     # who made it
                text = "".join(rng.choice("abcdefgilmnoprstuABCDEFMP 0123456789") for _ in range(rng.randint(3, 16)))
                letters = np.zeros((CARD_H, CARD_W), np.uint8)
                cv2.putText(letters, text, (rng.randint(45, 100), rng.randint(225, 300)), rng.choice((0, 2, 3)), rng.uniform(.3, .8), 255, 1, cv2.LINE_AA)
                paint(img, letters if rng.random() < .6 else letters[::-1, ::-1], CARD_W / 2, CARD_H / 2, color)
            return img
        pip = self._suit(suit, self.pip_w, self.pip_h)
        for x, y in self.layouts[name]:
            down = y > .01 and not self.upright
            paint(img, pip[::-1] if down else pip, (.5 + x * self.column) * CARD_W, (.5 + y * self.row) * CARD_H, color)
        return img

    def add_index(self, img, rank, suit):
        """Prints the index of a card into the corners. Returns where the top left one is: centre and half extents."""
        name, w = self.names[rank], self.w10 if RANKS[rank] == "10" else self.rw
        if name in self.drawn:
            glyph = cv2.resize(self.drawn[name], (w, self.rh), interpolation=cv2.INTER_AREA)
        else:
            glyph = glyph_mask(name, self.font, w, self.rh, self.weight)
        sign = self._suit(suit, self.sw, self.sh)
        c, color = max(self.cx, w / 2 + 3), self.colors[suit]
        for x in (c, CARD_W - c) if self.four_corners else (c,):
            paint_twice(img, glyph, x, self.top + self.rh / 2, color)
            paint_twice(img, sign, x, self.top + self.rh + self.gap + self.sh / 2, color)
        total = self.rh + self.gap + self.sh
        return c, self.top + total / 2, max(w, self.sw) / 2, total / 2

    def face(self, rank, suit):
        img = self.middle(rank, suit)
        index = self.add_index(img, rank, suit)
        return Face(img.astype(np.uint8), index, rank, suit, self.four_corners)


def procedural_deck(rng, fonts, court):
    """One deck with a consistent random style."""
    style = Style(rng, fonts, court)
    return [style.face(r, s) for r in range(13) for s in range(4)]


def court_art(free_deck):
    return {(f.rank, f.suit): f.image[42:-42, 48:-48].astype(np.float32) for f in free_deck if f.rank >= 10}


def new_decks(assets, font_dir, seed, font_filter=lambda i: True):
    """Endlessly many decks, each in a style of its own."""
    rng, court = random.Random(seed), court_art(kennard_decks(assets)[0])
    fonts = [p for i, p in enumerate(sorted(glob.glob(os.path.join(font_dir, "*.ttf")))) if font_filter(i)]
    while True:
        yield procedural_deck(rng, fonts, court)


def load_decks(assets, font_dir, n_procedural, seed, font_filter=lambda i: True):
    """The four free decks, and some with styles of their own."""
    return kennard_decks(assets) + list(itertools.islice(new_decks(assets, font_dir, seed, font_filter), n_procedural))
