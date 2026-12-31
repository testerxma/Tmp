"""Accuracy on real photos, through the finished program.

  python evaluate.py photos/*.jpg                       # one card each, and names like 10H__anything.jpg
  python evaluate.py --labels tables.txt photos         # photos of tables, fetched from Wikimedia Commons if missing

A card counts as sure from the confidence at which `cardeye run` would report it (see `sure` in the config).
A sure reading that is not on the table is a mistake, and the only thing that must never happen.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

SURE = .95
DECK = [r + s for r in "A 2 3 4 5 6 7 8 9 10 J Q K".split() for s in "SHDC"]
PROGRAM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../target/release/cardeye")


def fetch(name, path):
    """Slowly, and waiting for as long as the server asks when it is busy."""
    name = name.replace(" ", "_")
    h, quoted = hashlib.md5(name.encode()).hexdigest(), urllib.parse.quote(name)
    base = "https://upload.wikimedia.org/wikipedia/commons/"
    small, original = f"{base}thumb/{h[0]}/{h[:2]}/{quoted}/1920px-{quoted}", f"{base}{h[0]}/{h[:2]}/{quoted}"
    url = small
    for _ in range(20):
        time.sleep(5)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "photo-fetch/1.0"})
            data = urllib.request.urlopen(request, timeout=90).read()
            with open(path, "wb") as f:
                f.write(data)
            return
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(int(e.headers.get("retry-after") or 60))
            elif url == small:
                url = original                  # not larger than 1920 pixels
            else:
                raise
    raise SystemExit(f"{name}: the server is too busy")


def read_labels(path, folder):
    """Lines of `photo | cards with a corner in full view | cards that may be read or not`."""
    os.makedirs(folder, exist_ok=True)
    labels = {}
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            name, clear, partly = (part.strip() for part in line.split("|"))
            file = os.path.join(folder, name.replace(" ", "_"))
            if not os.path.exists(file):
                print("fetching", name, flush=True)
                fetch(name, file)
            labels[file] = Counter(DECK if clear == "ALL" else clear.split()), Counter(partly.split())
    return labels


a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("photos", nargs="+")
a.add_argument("--labels")
a.add_argument("--width", default="1280")
args = a.parse_args()
if args.labels:
    labels = read_labels(args.labels, args.photos[0])
else:
    labels = {p: (Counter([os.path.basename(p).split("__")[0]]), Counter()) for p in args.photos}

lines = subprocess.run([PROGRAM, "image", "--width", args.width, *labels], stdout=subprocess.PIPE, text=True, check=True).stdout
total = Counter()
for photo in map(json.loads, lines.splitlines()):
    clear, partly = labels[photo["file"]]
    sure = Counter(c["card"] for c in photo["cards"] if c["confidence"] >= SURE)
    wrong, missing = sure - (clear + partly), clear - sure
    total += Counter(cards=clear.total(), right=(sure & clear).total(), wrong=wrong.total())
    if wrong or missing:
        doubts = " ".join(f"{c['card']}:{c['confidence']:.2f}" for c in photo["cards"] if c["confidence"] < SURE)
        print(f"  {os.path.basename(photo['file'])[:50]:50} not sure of {' '.join(missing.elements()) or '-'} ({doubts})"
              + (f"  WRONG: {' '.join(wrong.elements())}" if wrong else ""))
print(f"{len(labels)} photos {args.width} pixels wide: {total['right']} of {total['cards']} cards right and sure, {total['wrong']} wrong and sure")
