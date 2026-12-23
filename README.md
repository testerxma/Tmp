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
```

Copy `cardeye.example.toml` to name the places on the table (dealer, players) and
to change the speed or the thresholds, then add `--config my-table.toml`.

### Camera position

- Above the table, looking down. A tilt of 30 degrees is fine.
- Cards 100 to 300 pixels tall in the analysed picture (1280 wide by default).
  `cardeye image` prints the `size` it measured.
- The printed corner of each card must be visible: that is what is read.
- Even light. Glare on glossy cards hides the corner.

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
`A 2 .. 10 J Q K`, also for French decks marked `1 V D R`.

From Rust:

```rust
let mut eye = cardeye::CardEye::new(config)?;
while let Some(frame) = frames.next_frame()? {
    for event in eye.process(&frame)? { /* ... */ }
}
```

## How it works

```
ffmpeg ──frames──> network ──corners──> decode ──cards──> tracker ──changes──> events
capture.rs         detector.rs          decode.rs         tracker.rs           event.rs
                        ^── closer.rs ──────┘
```

- **capture**: `ffmpeg` opens the source. A live source skips frames rather than
  falling behind, and is reopened when it drops.
- **detector**: a small network finds the printed corners, because in a hand of
  overlapping cards the corner is often all there is to see. Each corner also points
  at the centre of its card.
- **decode**: corners that form the rectangle of a card are one card, so two identical
  cards side by side stay two. If its corners are read differently it is one card in doubt.
- **closer**: every card that has not been reported yet is looked at again. It is cut out
  of the picture, brought to the size the network reads best, and read from four sides.
  The value most views agree on counts. Before this, 5 of the 79 new photos were read as
  a wrong card with confidence (640 pixels wide).
- **tracker**: weighs the readings of many frames, and decides what is a new card, a
  moved one, a misread, or unclear.

## Status

Measured on 120 phone photos of a French deck (`1 V D R`), one card each, on tables with
different light. 41 of them were used to tune the program, and to choose the network. No setting
was chosen on the other 79, but they are not quite unseen any more: they were measured several
times, and one fault that showed there was fixed (a card read differently on its two sides was
taken for two cards).

| picture width | wrong card reported as sure | right card, sure | unclear or not seen |
|---|---|---|---|
| 480 | 0 of 120 | 110 | 10 |
| 640 | 0 of 120 | 113 | 7 |
| 800 | 0 of 120 | 112 | 8 |
| 1000 | 0 of 120 | 111 | 9 |

- "Sure" is a confidence of 0.9 or more (`sure` in the configuration). No mistake in 120 photos
  does not mean there are none: with 79 new photos, up to about 4 in 100 would still be possible.
- The surest wrong reading had a confidence of 0.67, well below the limit of 0.9.
- Every photo that stayed unclear at one of the widths (13 of them) shows a spade, whose small sign
  in the corner can look like a club. Five are clearly shaken, and those are unclear at every width.
- On one ace the text printed on the card gave a second, doubtful reading at two of the widths.
- Two photos carry the wrong label in the collection (8♣ called 8♠); this is corrected here.
  In a third one a 4♦ in a pile at the edge is read too, rightly.
- The rendered video in `tests/data` is read without a mistake, from the file and as a live stream.
- About 90 to 100 ms per frame on 4 cores. While new cards are being read it is slower.
- Not tested yet: a real webcam, and real decks with `A J Q K` (only drawings of them).

## Training

The network is trained only on rendered cards, from free artwork: the CC0 deck by
Adrian Kennard and indices drawn with open fonts.

```sh
cd training
npm pack @heruka_urgyen/react-playing-cards && tar xzf heruka*.tgz     # CC0 card drawings
node render_deck.cjs package/src/images sheets                         # needs playwright
# put .ttf files with a variety of styles in fonts/
pip install torch opencv-python-headless numpy pillow cairosvg onnx
python train.py --sheets sheets --fonts fonts --out run --minutes 90
python export.py run/model.pt ../models/cards.onnx
```

If your own deck is read badly, that is the place to fix it: add its font to
`fonts/`, or its style to `procedural_deck` in `decks.py`, and train again with
`--resume run/model.pt`.

## Tests

```sh
cargo test
```

`tests/video.rs` runs everything on a rendered video of two dealt rounds.
