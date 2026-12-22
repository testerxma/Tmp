"""Renders tests/data/table.mp4: two rounds dealt on a felt table.

  python make_demo.py --sheets DIR --fonts DIR --out ../tests/data

The deck style and the fonts are ones the network never saw during training.
"""
import argparse
import math
import subprocess

import cv2
import numpy as np

from decks import CARD_H, CARD_W, RANKS, SUITS, load_decks
from scenes import ALPHA, _noise, _pose

W, H, FPS, HEIGHT = 1280, 720, 30, 190
a = argparse.ArgumentParser()
a.add_argument("--sheets", required=True)
a.add_argument("--fonts", required=True)
a.add_argument("--out", required=True)
args = a.parse_args()
deck = load_decks(args.sheets, args.fonts, 3, 4242, lambda i: i % 7 == 0)[6]
faces = {RANKS[f.rank] + SUITS[f.suit]: f.image for f in deck}

SHOE = (1230, 60)
# card, time dealt, time taken away, resting place, angle in degrees
DEAL = [
    ("KH", 1.0, 13.0, (420, 540), 0), ("7S", 2.0, 13.0, (640, 170), 0), ("5D", 3.0, 13.0, (470, 505), 0),
    ("7S", 4.5, 13.0, (850, 540), 3),                    # same card as the dealer's, from another deck
    ("10C", 6.0, 13.0, (900, 505), 3), ("6H", 7.0, 13.0, (520, 470), 0),  # third card, over the first two
    ("QD", 10.0, 13.0, (690, 170), 0),
    ("7S", 18.5, 25.0, (640, 170), 0), ("AC", 19.5, 25.0, (420, 540), -4), ("9D", 20.5, 25.0, (470, 505), -4),
]
SECS = 27

rng = np.random.default_rng(5)
felt = np.array([60, 105, 25], np.float32) + _noise(rng, H, W, 2)[..., None] * 4 + _noise(rng, H, W, 160)[..., None] * 10
felt = np.clip(felt, 0, 255).astype(np.uint8)
cv2.ellipse(felt, (640, -250), (900, 640), 0, 0, 180, (120, 190, 200), 3, cv2.LINE_AA)
cv2.putText(felt, "CARD TABLE 10", (470, 350), cv2.FONT_HERSHEY_TRIPLEX, 1.3, (120, 190, 200), 2, cv2.LINE_AA)
for x in (440, 860):
    cv2.circle(felt, (x, 690), 60, (120, 190, 200), 2, cv2.LINE_AA)


def place(card, t):
    _, dealt, taken, (x, y), angle = card
    if t < dealt or t > taken + .7:
        return None
    k = min(1, (t - dealt) / .45)
    k = 1 - (1 - k) ** 3
    x, y = SHOE[0] + (x - SHOE[0]) * k, SHOE[1] + (y - SHOE[1]) * k
    if t > taken:                                       # swept off to the left
        x -= 2400 * (t - taken) ** 1.5
    return x, y, math.radians(angle) + (1 - k) * 1.2


def frame(t):
    img = felt.astype(np.float32)
    for card in DEAL:
        p = place(card, t)
        if p is None:
            continue
        h = _pose(rng, p[0], p[1], HEIGHT, p[2], (.93, 0, .15))
        m = cv2.warpPerspective(ALPHA, h, (W, H)).astype(np.float32)[..., None] / 255
        shadow = cv2.GaussianBlur(np.roll(m, (3, 3), (0, 1)), (0, 0), 3)[..., None]
        img = img * (1 - .35 * shadow)
        img = img * (1 - m) + cv2.warpPerspective(faces[card[0]], h, (W, H), flags=cv2.INTER_AREA) * m
    if 8.0 < t < 11.4:                                  # an arm rests over the middle hand
        s = min(1, (t - 8.0) / .3, (11.4 - t) / .3)
        y = int(H + 260 - 460 * s)
        cv2.ellipse(img, (480, y + 160), (150, 330), 8, 0, 360, (120, 150, 205), -1, cv2.LINE_AA)
    return img


enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                        "-i", "-", "-c:v", "libx264", "-crf", "27", "-pix_fmt", "yuv420p", f"{args.out}/table.mp4"], stdin=subprocess.PIPE)
for i in range(SECS * FPS):
    t = i / FPS
    img = (frame(t) + frame(t + .010) + frame(t + .020)) / 3   # shutter blur
    img = img * .92 + rng.standard_normal((H, W, 1)).astype(np.float32) * 3
    enc.stdin.write(np.clip(img, 0, 255).astype(np.uint8).tobytes())
enc.stdin.close()
enc.wait()
