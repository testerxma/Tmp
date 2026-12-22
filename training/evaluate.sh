#!/bin/sh
# Accuracy on photos of single cards, through the finished program.
#
#   ./evaluate.sh WIDTH photo.jpg...
#
# File names start with the true card and two underscores: 10H__anything.jpg
cd "$(dirname "$0")/.." || exit 1
width=$1
shift
./target/release/cardeye image --width "$width" "$@" | python3 -c '
import json, os, sys
n = exact = found = 0
for line in sys.stdin:
    photo = json.loads(line)
    truth = os.path.basename(photo["file"]).split("__")[0]
    cards = [c["card"] for c in photo["cards"]]
    n += 1
    exact += cards == [truth]
    found += truth in cards
    if cards != [truth]:
        print("  ", truth, "read as", " ".join(cards) or "nothing", " ", os.path.basename(photo["file"]))
print(f"{n} photos: right card found in {found} ({found / n:.0%}), and nothing else reported in {exact} ({exact / n:.0%})")
'
