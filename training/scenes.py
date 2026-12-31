"""Random card tables, drawn: the pictures the networks are trained on."""
import math

import cv2
import numpy as np

from decks import CARD_H, CARD_W, SUITS, paint, suit_mask

STRIDE = 4


def _noise(rng, h, w, cell):
    small = rng.standard_normal((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _pattern(rng, size):
    """Repeating dots, checks, stripes or weave, 0..1. Woven and printed cloth looks a lot like small print."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    a, tilt = rng.uniform(0, math.pi), rng.uniform(0, .002)
    depth = 1 + tilt * yy                               # cells shrink with distance
    u = (xx * math.cos(a) + yy * math.sin(a)) * depth
    v = (yy * math.cos(a) - xx * math.sin(a)) * depth
    period = math.exp(rng.uniform(math.log(5), math.log(45)))
    su, sv = np.sin(u * 2 * math.pi / period), np.sin(v * 2 * math.pi / period / rng.uniform(.6, 1.6))
    wave = [su + sv, su * sv * 2, su, np.maximum(su, sv), np.where(su * sv > 0, su, sv)][int(rng.integers(5))]
    return 1 / (1 + np.exp(np.clip(-(wave - rng.uniform(-.8, 1.2)) * rng.uniform(1, 8), -30, 30)))


def background(rng, size):
    base = np.array([rng.uniform(10, 200) for _ in range(3)], np.float32)
    kind = rng.random()
    if kind < .45:      # felt
        hue = rng.choice([[60, 110, 20], [120, 60, 20], [40, 30, 130], [45, 45, 45], [110, 90, 30]])
        base = np.array(hue, np.float32) * rng.uniform(.5, 1.5)
    img = np.ones((size, size, 3), np.float32) * base
    for cell, amp in ((2, rng.uniform(0, 9)), (9, rng.uniform(0, 12)), (70, rng.uniform(0, 35))):
        img += _noise(rng, size, size, cell)[..., None] * amp
    if kind > .8:       # wood-like streaks
        streak = cv2.resize(rng.standard_normal((size, 4)).astype(np.float32), (size, size))
        img += streak[..., None] * rng.uniform(5, 30)
    if rng.random() < .35:
        img += _pattern(rng, size)[..., None] * rng.uniform(-110, 110, 3).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < .08:                              # rows of single characters, like a keyboard
        step, c = int(rng.integers(18, 50)), tuple(float(v) for v in rng.uniform(0, 255, 3))
        for y in range(step, size, step):
            for x in range(0, size, step):
                cv2.putText(img, str(rng.choice(list("0123456789AJQKDVR"))), (x, y), 0, step / 50, c, 1, cv2.LINE_AA)
    for _ in range(rng.integers(0, 7)):   # table markings and clutter
        c = tuple(float(v) for v in rng.uniform(0, 255, 3))
        p = [tuple(int(v) for v in rng.integers(-40, size + 40, 2)) for _ in range(2)]
        t = int(rng.integers(1, 5))
        k = rng.integers(0, 4)
        if k == 0:
            cv2.line(img, p[0], p[1], c, t, cv2.LINE_AA)
        elif k == 1:
            cv2.circle(img, p[0], int(rng.integers(10, 120)), c, t if rng.random() < .7 else -1, cv2.LINE_AA)
        elif k == 2:
            cv2.rectangle(img, p[0], p[1], c, t if rng.random() < .7 else -1)
        else:           # digits and letters that are NOT card indices
            txt = "".join(rng.choice(list("0123456789AJQKBCEST"), int(rng.integers(1, 5))))
            cv2.putText(img, txt, p[0], int(rng.integers(0, 8)), float(rng.uniform(.4, 2)), c, t, cv2.LINE_AA)
    return img.astype(np.float32)


def _card_alpha():
    m = np.zeros((CARD_H, CARD_W), np.uint8)
    r = 13
    cv2.rectangle(m, (r, 1), (CARD_W - r, CARD_H - 2), 255, -1)
    cv2.rectangle(m, (1, r), (CARD_W - 2, CARD_H - r), 255, -1)
    for x in (r, CARD_W - r - 1):
        for y in (r, CARD_H - r - 1):
            cv2.circle(m, (x, y), r - 1, 255, -1, cv2.LINE_AA)
    return m


ALPHA = _card_alpha()


def _pose(rng, cx, cy, height, angle, tilt):
    """Homography card pixels -> scene pixels."""
    s = height / CARD_H
    c, n = math.cos(angle) * s, math.sin(angle) * s
    m = np.array([[c, -n, cx], [n, c, cy], [0, 0, 1]], np.float64) @ \
        np.array([[1, 0, -CARD_W / 2], [0, 1, -CARD_H / 2], [0, 0, 1]], np.float64)
    # Camera tilt: foreshorten along a fixed scene axis around the card centre.
    t = np.array([[1, 0, 0], [0, tilt[0], 0], [tilt[1] / 1000, tilt[2] / 1000, 1]], np.float64)
    a = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], np.float64)
    return a @ t @ np.linalg.inv(a) @ m


def _apply(h, x, y):
    v = h @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def _back(rng):
    img = np.ones((CARD_H, CARD_W, 3), np.uint8) * 245
    c = tuple(float(v) for v in rng.uniform(0, 200, 3))
    cv2.rectangle(img, (14, 14), (CARD_W - 14, CARD_H - 14), c, -1)
    step = int(rng.integers(8, 24))
    for i in range(-CARD_H, CARD_W + CARD_H, step):
        cv2.line(img, (i, 14), (i + CARD_H, CARD_H - 14), (235, 235, 235), 1, cv2.LINE_AA)
        cv2.line(img, (i, 14), (i - CARD_H, CARD_H - 14), (235, 235, 235), 1, cv2.LINE_AA)
    return img


class Table:
    """A picture of a table on which cards are laid one after the other, all about `height` pixels tall."""

    def __init__(self, rng, size, height):
        self.rng, self.size, self.height = rng, size, height
        self.img = background(rng, size)
        self.owner = np.zeros((size, size), np.uint8)       # the card that is on top at each pixel, counted from 1
        self.tilt = (rng.uniform(.6, 1), rng.uniform(-.8, .8), rng.uniform(-.8, .8))
        self.placed = []                                    # homography and face of each card
        self.even = rng.random() < .65                      # cards of the same white, with hardly an edge between them

    def put(self, image, x, y, angle, face=None):
        rng, size = self.rng, (self.size, self.size)
        h = _pose(rng, x, y, self.height * rng.uniform(.97, 1.03), angle, self.tilt)
        self.placed.append((h, face))
        warped = cv2.warpPerspective(image, h, size, flags=cv2.INTER_AREA if self.height < 200 else cv2.INTER_LINEAR)
        a = cv2.warpPerspective(ALPHA, h, size).astype(np.float32)[..., None] / 255
        if rng.random() < (.35 if self.even else .5):       # contact shadow
            d = float(rng.uniform(1, 5) * min(1, self.height / 150 + .2))
            sh = cv2.GaussianBlur(np.roll(a[..., 0], (int(d), int(d)), (0, 1)), (0, 0), d) * (rng.uniform(.02, .2) if self.even else rng.uniform(.1, .5))
            self.img = self.img * (1 - sh[..., None])
        self.img = self.img * (1 - a) + warped * a * (rng.uniform(.97, 1) if self.even else rng.uniform(.85, 1))
        self.img = self.img * (1 - 4 * a * (1 - a) * rng.uniform(0, .5))        # the edge of the paper
        self.owner[a[..., 0] > .5] = len(self.placed)

    def chip(self, x, y):
        """A casino chip. They have numbers and small suit signs on them, which are not cards."""
        rng, r = self.rng, max(4, int(self.height * self.rng.uniform(.16, .24)))
        img = np.zeros((2 * r + 1, 2 * r + 1, 3), np.uint8)
        main, light = (tuple(float(v) for v in c) for c in (rng.uniform(0, 255, 3), rng.uniform(190, 255, 3)))
        cv2.circle(img, (r, r), r, main, -1, cv2.LINE_AA)
        n, turn, sign = int(rng.integers(5, 9)), rng.uniform(0, 6), suit_mask(str(rng.choice(SUITS)), max(3, r // 4), max(3, r // 4))
        for i in range(n):
            a = turn + i * 2 * math.pi / n
            edge = cv2.ellipse2Poly((r, r), (r, r), 0, int(math.degrees(a)), int(math.degrees(a) + 130 / n), 5)
            cv2.fillConvexPoly(img, np.vstack([edge, [[int(r + .75 * (x - r)), int(r + .75 * (y - r))] for x, y in edge[::-1]]]), light, cv2.LINE_AA)
        cv2.circle(img, (r, r), int(r * .72), light if rng.random() < .4 else main, -1, cv2.LINE_AA)
        if rng.random() < .6:       # signs around the middle
            for i in range(n):
                a = turn + (i + .5) * 2 * math.pi / n
                paint(img, sign, r + .85 * r * math.cos(a), r + .85 * r * math.sin(a), light if rng.random() < .8 else (0, 0, 0))
        text, c = str(rng.choice(["1", "5", "10", "25", "100", "500"])), tuple(float(v) for v in rng.uniform(0, 255, 3))
        cv2.putText(img, text, (int(r - r * .22 * len(text)), int(r * 1.25)), int(rng.integers(0, 5)), r / 40, c, max(1, r // 14), cv2.LINE_AA)
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((r, r), float(rng.uniform(0, 360)), 1), (2 * r + 1, 2 * r + 1))
        mask = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        cv2.circle(mask, (r, r), r, 255, -1, cv2.LINE_AA)
        for i in range(int(rng.integers(1, 4))):    # a pile
            cx, cy = int(x + i * r * .06), int(y - i * r * .1)
            x0, y0, x1, y1 = max(cx - r, 0), max(cy - r, 0), min(cx + r + 1, self.size), min(cy + r + 1, self.size)
            if x1 <= x0 or y1 <= y0:
                return
            cut = slice(y0 - cy + r, y1 - cy + r), slice(x0 - cx + r, x1 - cx + r)
            a = mask[cut][..., None].astype(np.float32) / 255
            self.img[y0:y1, x0:x1] = self.img[y0:y1, x0:x1] * (1 - a) + img[cut] * a
            self.owner[y0:y1, x0:x1][mask[cut] > 127] = 255

    def clutter(self, n):
        """Chips and fingers."""
        rng, size = self.rng, self.size
        for _ in range(n):
            if rng.random() < .45:
                self.chip(*rng.uniform(0, size, 2))
                continue
            c = tuple(float(v) for v in ((rng.uniform(90, 170), rng.uniform(120, 190), rng.uniform(170, 245))
                                         if rng.random() < .5 else rng.uniform(0, 255, 3)))
            p = tuple(int(v) for v in rng.integers(0, size, 2))
            layer = np.zeros((size, size), np.uint8)
            r = self.height * rng.uniform(.06, .18)
            axes = (int(r * rng.uniform(1, 4)), int(r)) if rng.random() < .6 else (int(r * 1.3),) * 2
            cv2.ellipse(layer, p, axes, float(rng.uniform(0, 360)), 0, 360, 255, -1, cv2.LINE_AA)
            a = layer[..., None].astype(np.float32) / 255
            self.img = self.img * (1 - a) + np.array(c, np.float32) * (1 + .1 * _noise(rng, size, size, 20)[..., None]) * a
            self.owner[layer > 127] = 255

    def index(self, card, box, right=False, bottom=False):
        """Where an index of the card with this number is in the picture, and how much of it can be seen.
        `box` is that of the top left index: centre and half extents in card pixels."""
        h, (ix, iy, hw, hh) = self.placed[card - 1][0], box

        def at(x, y):
            return _apply(h, CARD_W - x if right else x, CARD_H - y if bottom else y)
        poly = np.array([at(ix + sx * hw, iy + sy * hh) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], np.float32)
        m = np.zeros((self.size, self.size), np.uint8)
        cv2.fillConvexPoly(m, poly.round().astype(np.int32), 1)
        seen = float(((self.owner == card) & (m > 0)).sum()) / max(cv2.contourArea(poly), 1)
        return *at(ix, iy), min(seen, 1.0)


def scene(rng, decks, size=320):
    """Returns uint8 BGR image and labels [(x, y, dx, dy, rank, suit, visible)]."""
    deck = decks[int(rng.integers(len(decks)))]
    height = math.exp(rng.uniform(math.log(50), math.log(520)))
    if rng.random() < .3:       # as the closer look shows them
        height = rng.uniform(270, 420)
    table = Table(rng, size, height)
    seats = rng.uniform(0, 2 * math.pi)
    n = int(rng.choice([0, 2, 3, 4, 5, 6, 8], p=[.04, .1, .16, .2, .2, .15, .15]))
    while len(table.placed) < n:
        k = int(min(n - len(table.placed), rng.integers(1, 5)))
        cx, cy = rng.uniform(0, size, 2)
        angle = seats + rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + rng.normal(0, .15)
        if rng.random() < .3:
            angle = rng.uniform(0, 2 * math.pi)
        # A hand: each card shifted so the previous index usually stays visible.
        step = np.array([rng.uniform(.08, .5), -rng.uniform(0, .5)]) * height * rng.choice([-1, 1], 2)
        fan = rng.uniform(-.2, .2) if rng.random() < .4 else 0
        for i in range(k):
            a = angle + fan * i + rng.normal(0, .03)
            d = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]) @ step * i
            if rng.random() < .06:
                table.put(_back(rng), cx + d[0], cy + d[1], a)
            else:
                f = deck[int(rng.integers(52))]
                table.put(f.image, cx + d[0], cy + d[1], a, f)
    table.clutter(int(rng.choice([0, 1, 2, 4], p=[.45, .25, .2, .1])))

    labels = []
    for card, (h, face) in enumerate(table.placed, 1):
        if face is None:
            continue
        cx, cy = _apply(h, CARD_W / 2, CARD_H / 2)
        for corner in ((0, 0), (1, 1), (1, 0), (0, 1)) if face.four_corners else ((0, 0), (1, 1)):
            x, y, seen = table.index(card, face.index, *corner)
            if -40 <= min(x, y) and max(x, y) <= size + 40:
                labels.append((x, y, cx - x, cy - y, face.rank, face.suit, seen))
    return degrade(rng, table.img, height), labels


def _electronics(rng, img):
    """What cameras do to edges and video does to colours: thin red lines come out grey, or even black."""
    light, red, blue = cv2.split(cv2.cvtColor(np.clip(img, 0, 255).astype(np.float32), cv2.COLOR_BGR2YCrCb))
    if rng.random() < .5:       # sharpened
        light = light + (light - cv2.GaussianBlur(light, (0, 0), rng.uniform(.6, 1.6))) * rng.uniform(.3, 2.2)
    if rng.random() < .75:      # fewer pixels for the colour than for the light
        k = rng.choice([2, 3, 4], p=[.7, .2, .1])
        h, w = light.shape
        red, blue = (cv2.resize(cv2.resize(c, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA), (w, h)) for c in (red, blue))
    return cv2.cvtColor(cv2.merge([light, red, blue]), cv2.COLOR_YCrCb2BGR)


def degrade(rng, img, height, least=70):
    """What light, lens, sensor and compression do to a picture. The cards in it may really have been smaller,
    but not shorter than `least` pixels."""
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    ang = rng.uniform(0, 2 * math.pi)
    img = img * (1 + rng.uniform(0, .45) * ((xx - .5) * math.cos(ang) + (yy - .5) * math.sin(ang)))[..., None]
    if rng.random() < .25:      # glare
        g = np.exp(-(((xx - rng.random()) ** 2 + (yy - rng.random()) ** 2) / rng.uniform(.005, .06)))
        img = img + g[..., None] * rng.uniform(20, 130)
    img = img * rng.uniform(.78, 1.15, 3).astype(np.float32)
    img = 255 * np.clip(img * rng.uniform(.38, 1.22) / 255, 0, 1) ** rng.uniform(.7, 1.5)
    img = 127 + (img - 127) * rng.uniform(.65, 1.1) + rng.uniform(-15, 15)
    k = height / 200
    if rng.random() < .55:
        img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(.3, 1.6) * max(k, .5)))
    if rng.random() < .25:
        n = int(rng.integers(3, max(4, int(9 * k) + 1)))
        ker = np.zeros((n, n), np.float32)
        ker[n // 2] = 1 / n
        ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), float(rng.uniform(0, 180)), 1), (n, n))
        img = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-3))
    f = 1.0
    if rng.random() < .5:       # a small card, enlarged at the end as the closer look does
        f = math.exp(rng.uniform(math.log(min(.9, max(.2, least / height))), math.log(.95)))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    img = img + rng.standard_normal(img.shape).astype(np.float32) * rng.uniform(0, 9)
    img = np.clip(_electronics(rng, img), 0, 255).astype(np.uint8)
    if rng.random() < .6:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [1, int(rng.integers(30, 95))])[1], 1)
    return img if f == 1 else cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
