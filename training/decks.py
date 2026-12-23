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
import glob
import io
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
PIPS = {
    "A": [(.5, .5)], "2": [(.5, .2), (.5, .8)], "3": [(.5, .2), (.5, .5), (.5, .8)],
    "4": [(.3, .2), (.7, .2), (.3, .8), (.7, .8)],
    "5": [(.3, .2), (.7, .2), (.5, .5), (.3, .8), (.7, .8)],
    "6": [(.3, .2), (.7, .2), (.3, .5), (.7, .5), (.3, .8), (.7, .8)],
    "7": [(.3, .2), (.7, .2), (.5, .35), (.3, .5), (.7, .5), (.3, .8), (.7, .8)],
    "8": [(.3, .2), (.7, .2), (.5, .35), (.3, .5), (.7, .5), (.5, .65), (.3, .8), (.7, .8)],
    "9": [(.3, .2), (.7, .2), (.3, .4), (.7, .4), (.5, .5), (.3, .6), (.7, .6), (.3, .8), (.7, .8)],
    "10": [(.3, .2), (.7, .2), (.5, .3), (.3, .4), (.7, .4), (.3, .6), (.7, .6), (.5, .7), (.3, .8), (.7, .8)],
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


def glyph_mask(text, font_path, w, h):
    """Rank glyph(s) cropped tight and stretched to w x h."""
    font = ImageFont.truetype(font_path, 160)
    im = Image.new("L", (600, 300), 0)
    ImageDraw.Draw(im).text((60, 40), text, font=font, fill=255)
    return np.array(im.crop(im.getbbox()).resize((w, h), Image.LANCZOS))


def paint(img, mask, cx, cy, color):
    h, w = mask.shape
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = mask[y0 - y:y1 - y, x0 - x:x1 - x, None].astype(np.float32) / 255
    roi = img[y0:y1, x0:x1]
    roi[:] = roi * (1 - a) + np.array(color, np.float32) * a


def ink(rng, suit, four_color):
    def j(c, s=18):
        return tuple(float(np.clip(v + rng.uniform(-s, s), 0, 255)) for v in c)
    if four_color and suit == "D":
        return j((190, 70, 20))
    if four_color and suit == "C":
        return j((40, 130, 20))
    return j((35, 25, 205), 28) if suit in "HD" else j((25, 25, 25))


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


def procedural_deck(rng, fonts, court):
    """One deck with a consistent random style. `court` = J/Q/K artwork by (rank, suit)."""
    font = rng.choice(fonts)
    four = rng.random() < .12
    rh = int(math.exp(rng.uniform(math.log(16), math.log(62))))     # rank height: small signs are the hard ones
    rw = int(rh * rng.uniform(.45, .85))                # rank width
    sh = int(rh * rng.uniform(.55, 1.0))                # suit height
    sw = int(sh * rng.uniform(.75, 1.0))
    gap = int(rng.uniform(2, 10))
    cx = max(rw, sw) / 2 + rng.uniform(5, 16)
    top = rng.uniform(8, 24)
    pip_h = int(rng.uniform(34, 54))
    inset = rng.uniform(-.03, .07)                       # pushes pips towards the middle
    white = np.array([rng.uniform(228, 255) for _ in range(3)], np.float32)
    frame = rng.random() < .5
    french = rng.random() < .4                          # 1 V D R instead of A J Q K
    four_corners = rng.random() < (.8 if french else .1)
    full_art = rng.random() < (.7 if french else .15)    # court art up to the index, with a big suit beside it
    shapes = random_suit_paths(rng)
    names = [{"A": "1", "J": "V", "Q": "D", "K": "R"}.get(r, r) if french else r for r in RANKS]
    if rng.random() < .1:
        white *= np.array([rng.uniform(.6, .9), rng.uniform(.85, 1), 1], np.float32)  # yellowed
    deck = []
    for r, rank in enumerate(RANKS):
        for s, suit in enumerate(SUITS):
            color = ink(rng, suit, four)
            img = np.ones((CARD_H, CARD_W, 3), np.float32) * white
            if rank in "JQK":
                art = court[(r, s)]
                h, w = int(CARD_H * rng.uniform(.70, .80)), int(CARD_W * rng.uniform(.54, .66))
                if full_art:
                    h, w = int(CARD_H * rng.uniform(.86, .93)), int(CARD_W * rng.uniform(.80, .90))
                y, x = y_art, x_art = (CARD_H - h) // 2, (CARD_W - w) // 2
                img[y:y + h, x:x + w] = cv2.resize(art, (w, h), interpolation=cv2.INTER_AREA)
                if frame:
                    cv2.rectangle(img, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
            else:
                scale = rng.uniform(1.0, 2.6) if rank == "A" else 1
                m = suit_mask(suit, int(pip_h * .82 * scale), int(pip_h * scale), shapes)
                for px, py in PIPS[rank]:
                    y = inset + py * (1 - 2 * inset)
                    paint(img, m if py <= .5 else m[::-1], (.5 + (px - .5) * .9) * CARD_W, y * CARD_H, color)
            w10 = int(rw * (rng.uniform(1.15, 1.6) if rank == "10" else 1))
            rm, sm = glyph_mask(names[r], font, w10, rh), suit_mask(suit, sw, sh, shapes)
            c = max(cx, w10 / 2 + 3)
            for _ in range(2):
                if full_art and rank in "JQK":
                    edge, low = c + max(w10, sw) / 2 + 3, top + rh + gap + sh + 3
                    for x in (0, CARD_W - edge) if four_corners else (0,):
                        cv2.rectangle(img, (int(x), 0), (int(x + edge), int(low)), tuple(map(float, white)), -1)
                    paint(img, suit_mask(suit, int(pip_h * .9), int(pip_h * 1.1), shapes), edge + pip_h * .5, top + pip_h * .6, color)
                    if frame:
                        cv2.rectangle(img, (x_art, y_art), (CARD_W - x_art, CARD_H - y_art), color, 1, cv2.LINE_AA)
                for x in (c, CARD_W - c) if four_corners else (c,):
                    paint(img, rm, x, top + rh / 2, color)
                    paint(img, sm, x, top + rh + gap + sh / 2, color)
                img = img[::-1, ::-1].copy()
            total = rh + gap + sh
            deck.append(Face(img.astype(np.uint8), (c, top + total / 2, max(w10, sw) / 2, total / 2), r, s, four_corners))
    return deck


def load_decks(assets, font_dir, n_procedural, seed, font_filter=lambda i: True):
    rng = random.Random(seed)
    base = kennard_decks(assets)
    court = {}
    for f in base[0]:
        if f.rank >= 10:
            court[(f.rank, f.suit)] = f.image[42:-42, 48:-48].astype(np.float32)
    fonts = [p for i, p in enumerate(sorted(glob.glob(os.path.join(font_dir, "*.ttf")))) if font_filter(i)]
    return base + [procedural_deck(rng, fonts, court) for _ in range(n_procedural)]
