"""Random card-table scenes with labels for the corner detector."""
import math

import cv2
import numpy as np

from decks import CARD_H, CARD_W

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


def scene(rng, decks, size=320):
    """Returns uint8 BGR image and labels [(x, y, dx, dy, rank, suit, visible)]."""
    img = background(rng, size)
    owner = np.zeros((size, size), np.uint8)
    deck = decks[int(rng.integers(len(decks)))]
    height = math.exp(rng.uniform(math.log(80), math.log(520)))
    if rng.random() < .3:       # as the closer look shows them
        height = rng.uniform(270, 420)
    tilt = (rng.uniform(.6, 1), rng.uniform(-.8, .8), rng.uniform(-.8, .8))
    table = rng.uniform(0, 2 * math.pi)
    placed = []

    def put(face_img, h, face=None):
        ident = len(placed) + 1
        warped = cv2.warpPerspective(face_img, h, (size, size), flags=cv2.INTER_AREA if height < 200 else cv2.INTER_LINEAR)
        a = cv2.warpPerspective(ALPHA, h, (size, size)).astype(np.float32)[..., None] / 255
        if rng.random() < .5:       # contact shadow
            d = float(rng.uniform(1, 5))
            sh = cv2.GaussianBlur(np.roll(a[..., 0], (int(d), int(d)), (0, 1)), (0, 0), d) * rng.uniform(.1, .5)
            img[:] = img * (1 - sh[..., None])
        img[:] = img * (1 - a) + warped * a * rng.uniform(.85, 1)
        owner[a[..., 0] > .5] = ident
        placed.append((h, face))

    n = int(rng.choice([0, 2, 3, 4, 5, 6, 8], p=[.04, .1, .16, .2, .2, .15, .15]))
    while len(placed) < n:
        k = int(min(n - len(placed), rng.integers(1, 5)))
        cx, cy = rng.uniform(0, size, 2)
        angle = table + rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + rng.normal(0, .15)
        if rng.random() < .3:
            angle = rng.uniform(0, 2 * math.pi)
        # A hand: each card shifted so the previous index usually stays visible.
        step = np.array([rng.uniform(.08, .5), -rng.uniform(0, .5)]) * height * rng.choice([-1, 1], 2)
        fan = rng.uniform(-.2, .2) if rng.random() < .4 else 0
        for i in range(k):
            a = angle + fan * i + rng.normal(0, .03)
            d = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]) @ step * i
            h = _pose(rng, cx + d[0], cy + d[1], height * rng.uniform(.97, 1.03), a, tilt)
            if rng.random() < .06:
                put(_back(rng), h)
            else:
                f = deck[int(rng.integers(52))]
                put(f.image, h, f)

    for _ in range(int(rng.choice([0, 1, 2], p=[.6, .25, .15]))):   # chips and fingers
        c = tuple(float(v) for v in ((rng.uniform(90, 170), rng.uniform(120, 190), rng.uniform(170, 245))
                                     if rng.random() < .5 else rng.uniform(0, 255, 3)))
        p = tuple(int(v) for v in rng.integers(0, size, 2))
        layer = np.zeros((size, size), np.uint8)
        r = height * rng.uniform(.06, .18)
        axes = (int(r * rng.uniform(1, 4)), int(r)) if rng.random() < .6 else (int(r * 1.3),) * 2
        cv2.ellipse(layer, p, axes, float(rng.uniform(0, 360)), 0, 360, 255, -1, cv2.LINE_AA)
        a = layer[..., None].astype(np.float32) / 255
        img = img * (1 - a) + np.array(c, np.float32) * (1 + .1 * _noise(rng, size, size, 20)[..., None]) * a
        owner[layer > 127] = 255

    labels = []
    for ident, (h, face) in enumerate(placed, 1):
        if face is None:
            continue
        ix, iy, hw, hh = face.index
        cx, cy = _apply(h, CARD_W / 2, CARD_H / 2)
        for mx, my in ((0, 0), (1, 1), (1, 0), (0, 1)) if face.four_corners else ((0, 0), (1, 1)):
            def f(x, y):
                return CARD_W - x if mx else x, CARD_H - y if my else y
            x, y = _apply(h, *f(ix, iy))
            poly = np.array([_apply(h, *f(ix + sx * hw, iy + sy * hh)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            if x < -40 or y < -40 or x > size + 40 or y > size + 40:
                continue
            area = max(cv2.contourArea(poly.astype(np.float32)), 1)
            m = np.zeros((size, size), np.uint8)
            cv2.fillConvexPoly(m, poly.round().astype(np.int32), 1)
            vis = float(((owner == ident) & (m > 0)).sum()) / area
            labels.append((x, y, cx - x, cy - y, face.rank, face.suit, min(vis, 1.0)))
    return _degrade(rng, img, height), labels


def _degrade(rng, img, height):
    size = img.shape[0]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    ang = rng.uniform(0, 2 * math.pi)
    img = img * (1 + rng.uniform(0, .45) * ((xx - .5) * math.cos(ang) + (yy - .5) * math.sin(ang)))[..., None]
    if rng.random() < .25:      # glare
        g = np.exp(-(((xx - rng.random()) ** 2 + (yy - rng.random()) ** 2) / rng.uniform(.005, .06)))
        img = img + g[..., None] * rng.uniform(20, 130)
    img = img * rng.uniform(.86, 1.14, 3).astype(np.float32)
    img = 255 * np.clip(img * rng.uniform(.45, 1.2) / 255, 0, 1) ** rng.uniform(.7, 1.5)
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
    if rng.random() < .3:       # low-resolution source scaled up
        f = rng.uniform(.5, .9)
        img = cv2.resize(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (size, size))
    img = np.clip(img + rng.standard_normal(img.shape).astype(np.float32) * rng.uniform(0, 9), 0, 255).astype(np.uint8)
    if rng.random() < .6:
        img = cv2.imdecode(cv2.imencode(".jpg", img, [1, int(rng.integers(30, 95))])[1], 1)
    return img
