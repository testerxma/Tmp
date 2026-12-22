#!/bin/sh
# Accuracy on photos of single cards, through the finished program.
#
#   ./evaluate.sh WIDTH photo.jpg...
#
# File names start with the true card and two underscores: 10H__anything.jpg
# "sure" is the confidence from which `cardeye run` would report a card (see `sure` in the config).
cd "$(dirname "$0")/.." || exit 1
width=$1
shift
./target/release/cardeye image --width "$width" "$@" | python3 -c '
import json, os, sys
SURE = 0.9
n = exact = found = wrong = twice = missed = 0
for line in sys.stdin:
    photo = json.loads(line)
    truth = os.path.basename(photo["file"]).split("__")[0]
    cards = [c["card"] for c in photo["cards"]]
    n += 1
    exact += cards == [truth]
    found += truth in cards
    sure = [c["card"] for c in photo["cards"] if c["confidence"] >= SURE]
    wrong += any(c != truth for c in sure)
    twice += sure.count(truth) > 1
    missed += truth not in sure
    if cards != [truth]:
        text = " ".join("%s:%.2f" % (c["card"], c["confidence"]) for c in photo["cards"])
        print("  ", truth, "read as", text or "nothing", " ", os.path.basename(photo["file"]))
print(f"{n} photos: right card found in {found} ({found / n:.0%}), and nothing else reported in {exact} ({exact / n:.0%})")
print(f"when sure: a wrong card in {wrong}, the right one twice in {twice}, the right one missing in {missed}")
'
