# cardeye

The camera part of the project. It watches a card table through a camera, a live
stream or a recording, and reports every change as one line of JSON. The rest of
the project reads those lines, or uses this crate directly.

One physical card gives exactly one `card_added`, even if a hand covers it, it is
pushed around, or an identical card from another deck lies next to it. Whoever
consumes the events can count without checking.

It does not guess. A card is reported only after a steady, sure reading over several
frames; otherwise it is reported as unclear, so that no error passes unnoticed.

## Setup

- [Rust](https://rustup.rs) 1.92 or newer
- [ffmpeg](https://ffmpeg.org) in `PATH` (`ffplay` too, for `--preview`)

```sh
cargo build --release      # the program is target/release/cardeye
```

The first build downloads ONNX Runtime. The card model is inside the program, so
nothing is downloaded when it runs.

## Use

```sh
cardeye devices                                             # names of the cameras
cardeye run --camera "USB Camera" --camera-size 1920x1080 --preview
cardeye run --stream rtmp://localhost/live/table            # a live stream
cardeye run --file game.mp4 --output events.jsonl --annotate checked.mp4
cardeye image photo.jpg                                     # test one photo
cardeye deck --camera "USB Camera" --record deck.mp4        # test your own deck, see below
```

Copy `cardeye.example.toml` to name the places on the table (dealer, players) and
to change the speed or the thresholds, then add `--config my-table.toml`.

### Check your own deck first

How well cards are read depends on the deck, the camera and the light. `cardeye deck` measures it
without anyone comparing anything: show it each of the 52 cards once, one after the other or several
together. A card that is misread then shows up twice, and its own value never.

```
51 of 52 cards were read.
Never read: 9S
9C was read 2 times, at 64 s and 70 s: one of them was probably 9S
The cards were about 210 pixels tall in the picture.
```

With `--record` the video is kept, to look at the moment in question or to improve the reading with it.

### Camera position

- Above the table, looking down. A tilt of 30 degrees is fine.
- Cards at least 100 pixels tall, more is better. Pictures up to 1920 pixels wide are read in full.
- The printed corner of each card must be visible. If the whole card is, its pips are read as well.
- Even light. Glare on glossy cards hides the print.

## Events

```json
{"event":"card_added","time":2.5,"id":2,"card":"7S","rank":"7","suit":"S","zone":"dealer",
 "x":0.5,"y":0.24,"size":0.25,"confidence":0.97,
 "table":[{"id":1,"card":"KH","zone":"left"},{"id":2,"card":"7S","zone":"dealer"}]}
```

(One line in reality.)

| event | meaning |
|---|---|
| `card_added` | a new card. Count these |
| `card_moved` | the same card lies somewhere else, perhaps in another `zone` |
| `card_removed` | out of sight for `remove_secs` |
| `card_returned` | a removed card is visible again: it was only covered. Not a new card |
| `card_corrected` | the value reported before was wrong. Same `id`; `was` holds the old value |
| `card_unclear` | a card lies there but cannot be read for certain. `card` is only the best guess: do not count it, ask a person. If it becomes clear, `card_added` follows with the same `id` |

`time` is in seconds from the start. `x`, `y` are fractions of the picture and
`size` a fraction of its height. `table` is everything on the table after the change.
Suits are `S` spades, `H` hearts, `D` diamonds, `C` clubs. Ranks are always written
`A 2 .. 10 J Q K`, also for French decks marked `1 V D R` and German ones marked `A B D K`.

From Rust:

```rust
let mut eye = cardeye::CardEye::new(config)?;
while let Some(frame) = frames.next_frame()? {
    for event in eye.process(&frame)? { /* ... */ }
}
```

## How it works

```
ffmpeg ──frames──> detector ──corners──> decode ──cards──> readers ──values──> tracker ──changes──> events
capture.rs         detector.rs           decode.rs         readers.rs          tracker.rs           event.rs
                      ^── closer.rs, in case of doubt ─────────┘
```

- **capture**: `ffmpeg` opens the source. A live source skips frames rather than
  falling behind, and is reopened when it drops.
- **detector**: a small network finds the printed corners, because in a hand of
  overlapping cards the corner is often all there is to see. Each corner also points
  at the centre of its card. Large pictures are searched at a smaller size, and large cards at half that size.
- **decode**: corners that form the rectangle of a card are one card, so two identical
  cards side by side stay two.
- **readers**: now that it is known how the card lies, two more networks read it in the full picture.
  One reads the index in each corner, upright and enlarged. The other looks at the pips, how many there are and
  what shape they have. It was trained on cards with a wrong index in their corners, so it cannot copy from
  the first one. On court cards it knows the suit, but not which court it is.
- **reading**: puts both together. One reader can settle the doubt of the other, for example whether a
  small blurred sign is a spade or a club. If they contradict each other the card is unclear.
- **closer**: if the two are not sure, the place is searched again: cut out, enlarged, and from four sides.
- **tracker**: weighs the readings of many frames, and decides what is a new card, a
  moved one, a misread, or unclear. A shaking or bumped camera moves all cards alike, and adds none.

## Status

Measured on real photos. The networks were trained on drawn cards only. "Sure" is a confidence of 0.95 or more
(`sure` in the configuration); only those cards are reported as `card_added`.

| | cards | right and sure | wrong but sure |
|---|---|---|---|
| one card per photo, French deck, by phone | 120 | 120 (100%) | 0 |
| hands and tables, 52 photos read for the first time | 299 | 256 (86%) | 2 (0.7%) |
| hands and tables, all 63 photos, this version | 399 | 358 (90%) | 1 (0.3%) |
| the same 63 photos as a shaken, noisy video | 399 | 337 (84%) | 0 |

- **What to expect** from a deck and a camera nobody has tried yet is the second row. After that the faults that
  showed there were fixed, so the other rows are a little too good. It is not 100%, and it cannot be promised.
- In the video 62 cards were not counted. 40 of them were reported as `card_unclear` with the right guess, the
  other 22 with a wrong guess or not at all. Most of them are partly covered, blurred or larger than the picture.
- By size, on the French deck: every card that is at least 70 pixels tall in the picture is read, with 55 to 70 pixels
  94%, with 40 to 55 pixels 69%. None of these was wrong. (`evaluate.py` counts one mistake there, a `4D` that is
  really lying at the edge of a photo of the `9S`.)
- Hard to read: spades and clubs whose sign in the corner is smaller than about 10 pixels, German decks with `B`
  for the jack, letters printed as a thin outline, cards that do not fit into the picture.
- The rendered video in `tests/data` is read without a mistake, from the file and as a live stream.
- About 100 ms per frame on 4 cores, up to 600 ms with 52 cards on the table. A live source skips what it cannot manage.
- Not tested yet: a real webcam. `cardeye deck` tells how well yours does.

The photos with several cards are from Wikimedia Commons (for example
[Blackjack](https://commons.wikimedia.org/wiki/Category:Blackjack) and
[Poker hands](https://commons.wikimedia.org/wiki/Category:Poker_hands)) and were labelled by eye.
`training/tables.txt` lists them, and `training/evaluate.py` repeats the measurement.

## Training

All three networks are trained only on rendered cards, from free artwork: the CC0 deck by
Adrian Kennard, and cards drawn in endlessly many styles with open fonts (`decks.py`). `scenes.py` lays
them on a table and adds what a real camera adds: tilt, shadows, chips, fingers, blur, noise, and the way
video stores colours, which makes thin red print look grey or black.

```sh
cd training
npm pack @heruka_urgyen/react-playing-cards && tar xzf heruka*.tgz     # CC0 card drawings
node render_deck.cjs package/src/images sheets                         # needs playwright
# put .ttf files with a variety of styles in fonts/
pip install torch opencv-python-headless numpy pillow cairosvg onnx
python train.py --sheets sheets --fonts fonts --out run --minutes 90   # finds the corners
python readers.py index --sheets sheets --fonts fonts --out run        # reads an index
python readers.py pips --sheets sheets --fonts fonts --out run         # reads the pips
python export.py corners run/model.pt ../models/cards.onnx
python export.py index run/index.pt ../models/index.onnx
python export.py pips run/pips.pt ../models/pips.onnx
```

If your own deck is read badly, that is the place to fix it: add its font to
`fonts/`, or its style to `Style` in `decks.py` (as was done for the `Q` of most decks, which no font has), and
train on with `--resume run/model.pt`. `export.py` can average the networks from before and after, which is how
`cards.onnx` was made. Then measure on real photos: a network that is better on drawn cards can be worse on them.

## Tests

```sh
cargo test
```

`tests/video.rs` runs everything on a rendered video of two dealt rounds, `tests/deck.rs` checks a deck
with the beginning of it, and `tests/stop.rs` makes sure that a stopped program lets go of the camera.
