//! Finds the cards in one picture with the bundled neural network.

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::capture::Frame;
use crate::closer::{self, Memory, SIDE};
use crate::decode::{self, CHANNELS, Corner, Detection, PADDING};
use crate::readers::{Prints, Readers};
use crate::reading::Reading;

/// Trained by the scripts in `training/`, and built into the program.
const CORNERS: &[u8] = include_bytes!("../models/cards.onnx");
const INDEX: &[u8] = include_bytes!("../models/index.onnx");
const PIPS: &[u8] = include_bytes!("../models/pips.onnx");
/// The network halves its input four times.
const MULTIPLE: usize = 16;
/// A card whose value is less certain than this is not worth a guess.
const MIN_READABLE: f32 = 0.2;
/// Cards larger than this, in pixels of the picture they are looked for in, do not come out right.
const QUITE_LARGE: f32 = 240.0;
/// Not even their value does if they are this large.
const LARGE: f32 = 400.0;
/// Two views show the same corner if it is this close, in card sizes.
const SAME_CORNER: f32 = 0.1;

/// What the readers said about the cards in one picture. Corners are known by their place.
#[derive(Default)]
struct Read {
    index: Vec<((f32, f32), Reading)>,
    pips: Vec<(Vec<(f32, f32)>, Reading)>,
}

impl Read {
    fn add(&mut self, card: &Detection, prints: Prints, found: &[Corner]) {
        for (i, at) in card.corners.iter().enumerate() {
            // The network that found the corner has read it too. Not as well, but it is a second opinion.
            let rough = found.iter().find(|c| (c.x, c.y) == *at).map_or(Reading::UNKNOWN, |c| c.reading);
            // What does not look like a card must not be taken for one, however clear the print.
            let reading = prints.index.get(i).map_or(rough.trusted(0.5), |index| index.checked_by(&rough));
            self.index.retain(|(of, _)| of != at);
            self.index.push((*at, reading));
        }
        self.pips.push((card.corners.clone(), prints.pips));
    }

    fn pips_of(&self, card: &Detection) -> Option<Reading> {
        self.pips.iter().find(|(corners, _)| *corners == card.corners).map(|(_, reading)| *reading)
    }

    /// The corners that were found, with the values that were read.
    fn better(&self, found: &[Corner]) -> Vec<Corner> {
        let read = |c: &Corner| self.index.iter().find(|(at, _)| *at == (c.x, c.y)).map(|(_, reading)| *reading);
        found.iter().map(|c| read(c).map_or(c.clone(), |r| Corner::new(r, (c.x, c.y), c.to_center))).collect()
    }
}

/// How closely the cards of one picture are read.
#[derive(Clone, Copy)]
pub struct Care<'a> {
    /// A card is looked at from each of these angles, in degrees.
    pub angles: &'a [f32],
    /// How many times there is a closer look, at one card each. A card may need more than one,
    /// when it turns out to be larger or to lie elsewhere.
    pub cards: usize,
}

pub struct Detector {
    session: Session,
    readers: Readers,
    input: Vec<f32>,
    min_confidence: f32,
    search_width: u32,
}

impl Detector {
    /// `min_confidence` and `search_width` are explained in [`crate::config::Config`].
    pub fn new(min_confidence: f32, search_width: u32) -> Result<Self> {
        let environment = ort::init().with_telemetry(false).build().context("cannot start ONNX Runtime")?;
        let load = |model| -> Result<Session> {
            Session::builder(&environment)?.commit_from_memory(model).context("cannot load a card model")
        };
        let readers = Readers::new(load(INDEX)?, load(PIPS)?);
        Ok(Self { session: load(CORNERS)?, readers, input: vec![], min_confidence, search_width })
    }

    /// Cards inside `region` (x, y, width, height as fractions), in frame pixels.
    ///
    /// They are looked for in a smaller picture, but read in the full one: from close by, unless
    /// both readers are sure at once. Cards that are `known` are not read again.
    /// `memory` goes from one frame of a video to the next.
    pub fn detect(
        &mut self,
        frame: &Frame,
        region: [f32; 4],
        care: Care,
        known: impl Fn(&Detection) -> bool,
        memory: &mut Memory,
    ) -> Result<Vec<Detection>> {
        let area = pixels(frame, region);
        let shrink = area.shrink(self.search_width);
        let mut corners = self.search(frame, &area, shrink)?;
        if has_large_ones(&corners) {
            corners = with_large_ones(corners, self.search(frame, &area, 2 * shrink)?);
        }
        for c in &mut corners {
            let k = shrink as f32;
            (c.x, c.y) = (c.x * k + area.x as f32, c.y * k + area.y as f32);
            c.to_center = (c.to_center.0 * k, c.to_center.1 * k);
        }
        let mut cards = decode::merge(corners.clone());
        memory.forget_old(frame.time);
        if cards.iter().any(|d| memory.is_nothing(d)) {
            cards.retain(|d| memory.is_nothing(d));
            corners.retain(|c| !cards.iter().any(|d| d.corners.contains(&(c.x, c.y))));
            cards = decode::merge(corners.clone());
        }

        let mut read = Read::default();
        let mut looked_at: Vec<Detection> = vec![];
        loop {
            let new: Vec<_> = cards.iter().filter(|d| !known(d) && read.pips_of(d).is_none()).cloned().collect();
            if !new.is_empty() {
                let prints = self.readers.read(frame, [area.x, area.y, area.width, area.height], &new)?;
                for (card, prints) in new.iter().zip(prints) {
                    read.add(card, prints, &corners);
                }
                // Now that they are read better, corners may turn out to belong together.
                cards = decode::merge(read.better(&corners));
                continue;
            }
            let doubtful = |d: &&Detection| read.pips_of(d).is_some_and(|pips| !d.reading.is_confirmed_by(&pips));
            let open: Vec<_> = cards
                .iter()
                .filter(doubtful)
                .filter(|d| !looked_at.iter().any(|l| closer::same_view(l, d)))
                .cloned()
                .collect();
            let chosen = memory.choose(&open, care.cards - looked_at.len(), frame.time);
            if chosen.is_empty() {
                break;
            }
            let mut again = vec![];
            for card in &chosen {
                let found = self.look_closer(frame, &area, card, care.angles)?;
                let near = |c: &Corner, at: &(f32, f32)| (c.x - at.0).hypot(c.y - at.1) < SAME_CORNER * card.size;
                let is_card = card.corners.iter().any(|at| found.iter().any(|c| near(c, at)));
                memory.add(card.clone(), frame.time, is_card);
                again.extend(found);
            }
            // What was found again replaces what was found before.
            corners.retain(|c| {
                let at = (c.x, c.y);
                let of = cards.iter().find(|d| d.corners.contains(&at));
                of.is_some_and(|d| !chosen.contains(d)) || !chosen.iter().any(|d| closer::covers(d, at))
            });
            corners.extend(again);
            cards = decode::merge(read.better(&corners));
            looked_at.extend(chosen);
        }
        for card in &mut cards {
            if let Some(pips) = read.pips_of(card) {
                *card = card.clone().read_as(card.reading.and(&pips));
            }
        }
        cards.retain(|d| d.confidence >= MIN_READABLE);
        Ok(cards)
    }

    /// The corners in a picture `shrink` times smaller, in the pixels of that picture.
    fn search(&mut self, frame: &Frame, area: &Area, shrink: usize) -> Result<Vec<Corner>> {
        let [width, height] = [area.width, area.height].map(|side| (side / shrink).next_multiple_of(MULTIPLE));
        fill_input(&mut self.input, frame, area, shrink, width, height);
        Ok(self.corners(1, width, height)?.remove(0))
    }

    /// What the views of `card` agree on.
    fn look_closer(&mut self, frame: &Frame, area: &Area, card: &Detection, angles: &[f32]) -> Result<Vec<Corner>> {
        let region = [area.x, area.y, area.width, area.height];
        let views: Vec<_> = angles.iter().map(|angle| closer::view(card, *angle)).collect();
        let size = views[0].values();
        self.input.resize(views.len() * size, 0.0);
        std::thread::scope(|threads| {
            for (view, input) in views.iter().zip(self.input.chunks_exact_mut(size)) {
                threads.spawn(move || view.cut(input, frame, region));
            }
        });
        let found = self.corners(views.len(), SIDE, SIDE)?.into_iter().zip(&views).map(|(corners, view)| {
            let corners = corners.into_iter().map(|c| closer::corner_to_frame(view, c));
            corners.filter(|c| closer::covers(card, (c.x, c.y))).collect()
        });
        Ok(closer::agree(found.collect(), SAME_CORNER * card.size))
    }

    /// Runs the network on `self.input`, which holds several pictures of the same size.
    fn corners(&mut self, pictures: usize, width: usize, height: usize) -> Result<Vec<Vec<Corner>>> {
        let tensor = TensorRef::from_array_view(([pictures, 3, height, width], &self.input[..]))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (shape, cells) = outputs[0].try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[1] == CHANNELS as i64, "unexpected network output {shape:?}");
        let (rows, cols) = (shape[2] as usize, shape[3] as usize);
        let each = cells.chunks_exact(CHANNELS * rows * cols);
        Ok(each.map(|cells| decode::corners(cells, rows, cols, self.min_confidence)).collect())
    }
}

/// Whether a picture may show cards that are too large for the network: if there is one that comes out
/// quite large, or if nothing was found.
fn has_large_ones(corners: &[Corner]) -> bool {
    corners.is_empty() || corners.iter().any(|c| c.size() > QUITE_LARGE)
}

/// Corrects and completes large cards with what was found in a picture half as large. Only there the network
/// sees all of such a card, and can tell where its centre is.
fn with_large_ones(mut corners: Vec<Corner>, smaller: Vec<Corner>) -> Vec<Corner> {
    for c in smaller {
        let to_center = (2.0 * c.to_center.0, 2.0 * c.to_center.1);
        let c = Corner { x: 2.0 * c.x, y: 2.0 * c.y, to_center, ..c };
        let size = c.size();
        if size <= QUITE_LARGE {
            continue;
        }
        match corners.iter_mut().find(|o| (o.x - c.x).hypot(o.y - c.y) < SAME_CORNER * size) {
            Some(same) if size <= LARGE => same.to_center = to_center, // easier to read in the larger picture
            Some(same) => *same = c,
            None => corners.push(c),
        }
    }
    corners
}

#[derive(Debug, PartialEq)]
struct Area {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Area {
    /// How many times smaller this part of the picture is made to look for cards in it.
    /// Enough detail to find them is left, and a card that fills the picture is not too large for the network.
    fn shrink(&self, search_width: u32) -> usize {
        let (width, height) = (search_width as f32, search_width as f32 * 0.75);
        (self.width as f32 / width).max(self.height as f32 / height).round().max(1.0) as usize
    }
}

fn pixels(frame: &Frame, [x, y, w, h]: [f32; 4]) -> Area {
    let span = |start: f32, length: f32, size: usize| {
        let first = ((start * size as f32) as usize).min(size - 1);
        let count = (length * size as f32).round() as usize;
        (first, count.clamp(1, size - first))
    };
    let ((x, width), (y, height)) = (span(x, w, frame.width), span(y, h, frame.height));
    Area { x, y, width, height }
}

/// Interleaved bytes to one plane per colour, `shrink` times smaller and padded to `width` x `height`.
fn fill_input(input: &mut Vec<f32>, frame: &Frame, area: &Area, shrink: usize, width: usize, height: usize) {
    input.clear();
    input.resize(3 * width * height, PADDING);
    let share = 1.0 / (shrink * shrink) as f32;
    let cols = area.width / shrink;
    let mut sums = vec![0u32; cols * 3];
    for row in 0..area.height / shrink {
        sums.fill(0);
        for line in 0..shrink {
            let from = ((area.y + row * shrink + line) * frame.width + area.x) * 3;
            let pixels = frame.rgb[from..from + cols * shrink * 3].chunks_exact(shrink * 3);
            for (sum, block) in sums.chunks_exact_mut(3).zip(pixels) {
                for p in block.chunks_exact(3) {
                    (sum[0], sum[1], sum[2]) = (sum[0] + p[0] as u32, sum[1] + p[1] as u32, sum[2] + p[2] as u32);
                }
            }
        }
        for (channel, plane) in input.chunks_exact_mut(width * height).enumerate() {
            let line = &mut plane[row * width..row * width + cols];
            for (to, sum) in line.iter_mut().zip(sums[channel..].iter().step_by(3)) {
                *to = *sum as f32 * share;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_region_is_cut_out_and_padded() {
        // 4x2 picture whose red channel counts the pixels.
        let rgb = (0..8u8).flat_map(|i| [i, 100, 200]).collect();
        let frame = Frame { width: 4, height: 2, rgb, time: 0.0 };
        let area = pixels(&frame, [0.5, 0.5, 0.5, 0.5]);
        assert_eq!(area, Area { x: 2, y: 1, width: 2, height: 1 });
        let mut input = vec![];
        fill_input(&mut input, &frame, &area, 1, 3, 2);
        assert_eq!(input[..6], [6.0, 7.0, PADDING, PADDING, PADDING, PADDING]);
        assert_eq!(input[6..8], [100.0, 100.0]);
        assert_eq!(input[12..14], [200.0, 200.0]);
    }

    #[test]
    fn a_picture_is_made_smaller_by_averaging() {
        // 5x2 picture whose red channel counts the pixels in tens.
        let rgb = (0..10u8).flat_map(|i| [10 * i, 100, 200]).collect();
        let frame = Frame { width: 5, height: 2, rgb, time: 0.0 };
        let mut input = vec![];
        fill_input(&mut input, &frame, &Area { x: 0, y: 0, width: 5, height: 2 }, 2, 3, 1);
        // The averages of 0 1 5 6 and 2 3 7 8. What is left over at the edge is not worth a pixel.
        assert_eq!(input, [30.0, 50.0, PADDING, 100.0, 100.0, PADDING, 200.0, 200.0, PADDING]);
    }

    #[test]
    fn large_pictures_are_searched_at_a_smaller_size() {
        let shrink = |width, height| Area { x: 0, y: 0, width, height }.shrink(960);
        assert_eq!([shrink(640, 360), shrink(1280, 720)], [1, 1]);
        assert_eq!([shrink(1920, 1080), shrink(2560, 1440), shrink(3840, 2160)], [2, 3, 4]);
        assert_eq!(shrink(1080, 1920), 3, "upright pictures of a phone");
        assert_eq!(Area { x: 0, y: 0, width: 1920, height: 1080 }.shrink(1920), 1, "if small cards must be found");
    }

    #[test]
    fn a_region_up_to_the_edge_stays_inside_the_picture() {
        let frame = Frame { width: 1279, height: 719, rgb: vec![], time: 0.0 };
        for region in [[0.0, 0.0, 1.0, 1.0], [0.333, 0.777, 0.667, 0.223], [0.999, 0.999, 0.001, 0.001]] {
            let a = pixels(&frame, region);
            assert!(a.width > 0 && a.height > 0 && a.x + a.width <= 1279 && a.y + a.height <= 719, "{a:?}");
        }
    }

    #[test]
    fn corners_that_are_read_better_are_grouped_again() {
        // Real corners of one five of spades. The first one was taken for a diamond when it was found.
        let sure = |card: &str| Reading::of(card.parse().unwrap(), 0.99);
        let found = vec![
            Corner::new(sure("5D"), (436.0, 272.0), (102.0, 137.0)),
            Corner::new(sure("5S"), (728.0, 493.0), (-105.0, -104.0)),
        ];
        let cards = decode::merge(found.clone());
        assert_eq!(cards.len(), 2, "so far they look like two cards");
        let mut read = Read::default();
        for card in &cards {
            read.add(card, Prints { index: vec![sure("5S")], pips: sure("5S") }, &found);
        }
        let better = decode::merge(read.better(&found));
        assert_eq!(better.len(), 1);
        assert!(read.pips_of(&better[0]).is_none(), "it is read once more, now that both corners are known");
    }

    #[test]
    fn print_that_is_not_on_a_card_stays_in_doubt() {
        let sign = Corner::new(Reading::of("7S".parse().unwrap(), 0.99), (100.0, 100.0), (40.0, 50.0));
        let found = vec![sign];
        let mut read = Read::default();
        read.add(&decode::merge(found.clone())[0], Prints { index: vec![], pips: Reading::UNKNOWN }, &found);
        let cards = decode::merge(read.better(&found));
        assert_eq!(cards[0].card.to_string(), "7S");
        assert!(cards[0].confidence < 0.6, "{cards:?}");
    }

    #[test]
    fn a_card_too_large_for_the_network_is_taken_from_the_smaller_picture() {
        let corner = |x: f32, y: f32, dx: f32| Corner::new(Reading::of("7S".parse().unwrap(), 0.9), (x, y), (dx, 0.0));
        // In the larger picture the vector of a very large card comes out too short.
        let (small, cut_short) = (corner(300.0, 100.0, 100.0), corner(705.0, 100.0, 160.0));
        assert!(!has_large_ones(std::slice::from_ref(&small)));
        assert!(has_large_ones(&[small.clone(), cut_short.clone()]) && has_large_ones(&[]));
        let smaller = vec![corner(151.0, 50.0, 45.0), corner(350.0, 50.0, 125.0)];
        assert_eq!(with_large_ones(vec![small.clone(), cut_short], smaller), [small, corner(700.0, 100.0, 250.0)]);
    }

    #[test]
    fn quite_large_cards_are_measured_in_the_smaller_picture_and_read_in_the_larger_one() {
        let corner = |card: &str, (x, y): (f32, f32), dx: f32| {
            Corner::new(Reading::of(card.parse().unwrap(), 0.9), (x, y), (dx, 0.0))
        };
        let found = vec![corner("KH", (300.0, 100.0), 125.0)];
        let missed = corner("7S", (350.0, 50.0), 75.0);
        let small = corner("2D", (450.0, 50.0), 30.0);
        let smaller = vec![corner("4H", (151.0, 50.0), 85.0), missed, small];
        let expected = [corner("KH", (300.0, 100.0), 170.0), corner("7S", (700.0, 100.0), 150.0)];
        assert_eq!(with_large_ones(found, smaller), expected);
    }
}
