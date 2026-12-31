//! Turns raw network output into cards.
//!
//! The network looks for card *indices* (the rank and suit printed in a corner),
//! because in a real hand the corner is often the only visible part of a card.
//! Each index also points at the centre of its card, which is how the
//! corners of one card are recognised as a single card.

use crate::card::Card;
use crate::reading::Reading;

/// Network output channels per cell. See `training/model.py`.
pub const CHANNELS: usize = 22;
/// Input pixels per output cell.
pub const STRIDE: f32 = 4.0;
/// Colour where there is no picture: the value the network treats as zero.
pub const PADDING: f32 = 128.0;
const VECTOR_UNIT: f32 = 64.0;

/// One visible card index, in input pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Corner {
    pub reading: Reading,
    /// The likeliest card, and how sure it is from 0 to 1. Both follow from the reading.
    pub card: Card,
    pub confidence: f32,
    pub x: f32,
    pub y: f32,
    /// Vector from the index to the centre of the card.
    pub to_center: (f32, f32),
    /// Whether it has been seen from close by.
    pub seen_closely: bool,
}

impl Corner {
    /// Size of the card this corner seems to belong to, measured like that of a [`Detection`].
    pub fn size(&self) -> f32 {
        size(self)
    }

    /// Whether both can have the same value.
    fn fits(&self, other: &Self) -> bool {
        self.card == other.card || self.reading.fits(&other.reading)
    }

    pub fn new(reading: Reading, (x, y): (f32, f32), to_center: (f32, f32)) -> Self {
        Self { card: reading.card(), confidence: reading.confidence(), reading, x, y, to_center, seen_closely: false }
    }
}

/// One physical card seen in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    /// Doubtful when the corners disagree.
    pub reading: Reading,
    /// The likeliest card, and how sure it is from 0 to 1. Both follow from the reading.
    pub card: Card,
    pub confidence: f32,
    /// Whether two different prints, the index and the pips, both show this value.
    pub proven: bool,
    /// Card centre.
    pub x: f32,
    pub y: f32,
    /// Distance between the card's two indices, a little less than its height.
    pub size: f32,
    /// Where the visible indices are: up to two, or four on French decks.
    pub corners: Vec<(f32, f32)>,
}

impl Detection {
    pub fn new(reading: Reading, (x, y): (f32, f32), size: f32, corners: Vec<(f32, f32)>) -> Self {
        Self { card: reading.card(), confidence: reading.confidence(), proven: false, reading, x, y, size, corners }
    }

    /// Whether this is something in the picture on `card`, and no card itself: it lies on that card, but no
    /// card is so much smaller than another one at the same place.
    pub fn is_artwork_of(&self, card: &Self) -> bool {
        let on_it = |at: &(f32, f32)| distance(*at, (card.x, card.y)) < 0.5 * card.size;
        card.corners.len() > 1 && self.size < 0.5 * card.size && self.corners.iter().all(on_it)
    }

    /// The same card, but with another value.
    pub fn read_as(self, reading: Reading) -> Self {
        Self::new(reading, (self.x, self.y), self.size, self.corners)
    }
}

/// Reads corners out of a `CHANNELS x rows x cols` output.
/// `min_visible` is how clearly there must be a corner at all, whatever its value.
pub fn corners(cells: &[f32], rows: usize, cols: usize, min_visible: f32) -> Vec<Corner> {
    assert_eq!(cells.len(), CHANNELS * rows * cols, "unexpected network output size");
    let plane = rows * cols;
    let heat = &cells[..plane];
    let mut out = vec![];
    for row in 0..rows {
        for col in 0..cols {
            let i = row * cols + col;
            if heat[i] < min_visible || !is_peak(heat, rows, cols, row, col) {
                continue;
            }
            let at = |c: usize| cells[c * plane + i];
            let reading =
                Reading { ranks: std::array::from_fn(|r| at(5 + r)), suits: std::array::from_fn(|s| at(18 + s)) };
            let place = ((col as f32 + 0.5 + at(1)) * STRIDE, (row as f32 + 0.5 + at(2)) * STRIDE);
            out.push(Corner::new(reading, place, (at(3) * VECTOR_UNIT, at(4) * VECTOR_UNIT)));
        }
    }
    out
}

/// Highest cell of its 3x3 neighbourhood. Of equal neighbours the first one wins.
fn is_peak(heat: &[f32], rows: usize, cols: usize, row: usize, col: usize) -> bool {
    let i = row * cols + col;
    for r in row.saturating_sub(1)..(row + 2).min(rows) {
        for c in col.saturating_sub(1)..(col + 2).min(cols) {
            let j = r * cols + c;
            if heat[j] > heat[i] || (heat[j] == heat[i] && j < i) {
                return false;
            }
        }
    }
    true
}

/// Groups corners that belong to the same physical card.
pub fn merge(mut corners: Vec<Corner>) -> Vec<Detection> {
    // One index can fire twice, a few pixels apart. Keep the surer reading.
    corners.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut kept: Vec<Corner> = vec![];
    for c in corners {
        let near = |k: &Corner| distance((k.x, k.y), (c.x, c.y)) <= 0.1 * size(k).min(size(&c));
        if kept.iter().any(near) {
            continue;
        }
        match kept.iter_mut().find(|k| is_beside(k, &c)) {
            // The index is farther out than the pips.
            Some(k) if size(&c) > size(k) => *k = c,
            Some(_) => {}
            None => kept.push(c),
        }
    }

    let mut found = vec![];
    while let Some(members) = most_complete_card(&kept) {
        found.push(to_detection(&members.iter().map(|i| &kept[*i]).collect::<Vec<_>>()));
        kept = kept.into_iter().enumerate().filter(|(i, _)| !members.contains(i)).map(|(_, c)| c).collect();
    }
    found.extend(pair_up(&kept).iter().map(|members| to_detection(members)));
    found
}

/// Whether one of these is an index and the other a pip next to it, taken for one: they have the same value and are
/// close together, and yet point to the same centre. The indices of two cards would be as far apart as the centres.
fn is_beside(a: &Corner, b: &Corner) -> bool {
    let center = |c: &Corner| (c.x + c.to_center.0, c.y + c.to_center.1);
    let apart = distance((a.x, a.y), (b.x, b.y));
    a.fits(b) && apart < 0.22 * size(a).min(size(b)) && distance(center(a), center(b)) < 0.6 * apart
}

/// How far a vector may be off the true one, as a fraction of its length: with nothing but
/// two opposite corners to go by, and when more corners complete the rectangle of a card.
const MAX_MISFIT: f32 = 0.42;
const MAX_MISFIT_COMPLETED: f32 = 0.65;

/// How well a card explains the corners: whether two opposite ones are alike, how many have
/// that value, how many it has in all, and how well the vectors fit.
type Rank = (bool, usize, usize, f32);

/// The card that explains most corners: two opposite ones with the same value, and on French decks
/// also those where such a card has its other two. Returns their indices.
///
/// Opposite corners with different values are one misread card too if another corner completes the
/// rectangle. Such a card is only considered when no other is left. Where the vectors are far off, three
/// corners must have the same value, or all four must be there.
///
/// Positions are precise and vectors are not, so a card's shape decides, not where the vectors end.
fn most_complete_card(corners: &[Corner]) -> Option<Vec<usize>> {
    let mut best: Option<(Rank, Vec<usize>)> = None;
    for (i, a) in corners.iter().enumerate() {
        for (j, b) in corners.iter().enumerate().skip(i + 1) {
            let alike = a.fits(b);
            let center = ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
            let misfit = misfit(a, center).max(misfit(b, center));
            if misfit > MAX_MISFIT_COMPLETED {
                continue;
            }
            // Of any value: a corner that lies there cannot be another card's, because
            // whichever of the two cards is on top would hide a corner of the other.
            let others = (0..corners.len()).filter(|k| *k != i && *k != j && is_vertex(&corners[*k], a, center));
            let (left, right): (Vec<usize>, Vec<usize>) = others.partition(|k| is_left(&corners[*k], a, center));
            let reach = distance((a.x, a.y), center);
            let mut members = vec![i, j];
            for side in [left, right] {
                let off = |k: &usize| (distance((corners[*k].x, corners[*k].y), center) / reach - 1.0).abs();
                let fit = |k: &usize| (corners[*k].fits(a), -off(k));
                members.extend(side.into_iter().max_by(|k, l| fit(k).partial_cmp(&fit(l)).expect("numbers")));
            }
            let same = members.iter().filter(|k| corners[**k].fits(a)).count();
            let enough = if misfit > MAX_MISFIT {
                // Cards laid out in rows have corners like that too, but not with the same value.
                same >= 3 || (same == 2 && members.len() == 4)
            } else {
                members.len() >= 2 + usize::from(!alike)
            };
            if !enough {
                continue;
            }
            let rank = (alike, same, members.len(), -misfit);
            if best.as_ref().is_none_or(|(r, _)| rank > *r) {
                best = Some((rank, members));
            }
        }
    }
    best.map(|(_, members)| members)
}

/// How far off the vector of `c` is if its card is centred at `center`, relative to the distance.
fn misfit(c: &Corner, center: (f32, f32)) -> f32 {
    distance((c.x + c.to_center.0, c.y + c.to_center.1), center) / distance((c.x, c.y), center).max(f32::EPSILON)
}

/// Whether `c` lies where the card with corner `a` and centre `center` has one of its other corners.
fn is_vertex(c: &Corner, a: &Corner, center: (f32, f32)) -> bool {
    let to_c = (c.x - center.0, c.y - center.1);
    let to_a = (a.x - center.0, a.y - center.1);
    let (long, half) = (to_c.0.hypot(to_c.1), to_a.0.hypot(to_a.1));
    // The diagonals between the indices of a card cross at about 64 degrees, seen at a flat angle at up to
    // 90. But then it can also be the corner of a card laid crosswise, so its value has to be the same.
    // Seen from close by, the nearer half of a card is larger.
    let (least, longest) = if c.fits(a) { (0.0, 1.3) } else { (0.25, 1.15) };
    let diagonals = (to_c.0 * to_a.0 + to_c.1 * to_a.1).abs() / (long * half).max(f32::EPSILON);
    let inward = -(to_c.0 * c.to_center.0 + to_c.1 * c.to_center.1) / (long * size(c) / 2.0).max(f32::EPSILON);
    (0.7..longest).contains(&(long / half.max(f32::EPSILON))) && (least..0.7).contains(&diagonals) && inward > 0.5
}

fn is_left(c: &Corner, a: &Corner, center: (f32, f32)) -> bool {
    (a.x - center.0) * (c.y - center.1) - (a.y - center.1) * (c.x - center.0) < 0.0
}

/// Groups what is left: neighbouring corners of half-covered cards, and opposite ones that disagree.
fn pair_up(corners: &[Corner]) -> Vec<Vec<&Corner>> {
    let mut pairs = vec![];
    for (i, a) in corners.iter().enumerate() {
        for (j, b) in corners.iter().enumerate().skip(i + 1) {
            if let Some(gap) = same_card(a, b) {
                pairs.push((gap, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("distances are numbers"));
    let mut group: Vec<usize> = (0..corners.len()).collect();
    for (_, i, j) in pairs {
        let (gi, gj) = (group[i], group[j]);
        let members = |g: usize| (0..corners.len()).filter(|k| group[*k] == g).collect::<Vec<_>>();
        let (left, right) = (members(gi), members(gj));
        let fits = left.iter().all(|a| right.iter().all(|b| same_card(&corners[*a], &corners[*b]).is_some()));
        if gi != gj && fits {
            right.into_iter().for_each(|k| group[k] = gi);
        }
    }
    (0..corners.len())
        .map(|g| (0..corners.len()).filter(|k| group[*k] == g).map(|k| &corners[k]).collect::<Vec<_>>())
        .filter(|members| !members.is_empty())
        .collect()
}

/// Whether two corners can be of one card, as a rank: lower is likelier.
///
/// Corners read as different cards can still be one card with a misread. Two cards
/// laid crosswise share a centre too, but their corners are then a right angle apart.
fn same_card(a: &Corner, b: &Corner) -> Option<(bool, f32)> {
    let cos = cos_between(a, b);
    let misread = !a.fits(b);
    let (_, gap) = meet(a, b, if misread { 1.2 } else { 1.7 });
    let fits = match () {
        _ if misread => gap < 0.08 && cos.abs() > 0.2,
        // Two covered cards with the same value hardly ever lie so that just these two corners can be seen.
        _ if cos < OPPOSITE => gap < 0.4,
        _ => gap < 0.25,
    };
    (fits && cos < 0.8).then_some((misread, gap))
}

/// Corners that point in directions with a smaller cosine than this are opposite ones.
const OPPOSITE: f32 = -0.8;

/// Where two corners best agree on a centre: the factor to stretch both vectors by, and how far
/// apart the two centres then are, in card sizes. The network knows the direction of the centre
/// better than the distance, which it underestimates on large cards, equally for all corners.
fn meet(a: &Corner, b: &Corner, max_stretch: f32) -> (f32, f32) {
    let apart = (a.x - b.x, a.y - b.y);
    let turn = (a.to_center.0 - b.to_center.0, a.to_center.1 - b.to_center.1);
    let best = -(apart.0 * turn.0 + apart.1 * turn.1) / (turn.0 * turn.0 + turn.1 * turn.1).max(f32::EPSILON);
    let k = best.clamp(0.85, max_stretch);
    let gap = (apart.0 + k * turn.0).hypot(apart.1 + k * turn.1) / (k * size(a).max(size(b))).max(f32::EPSILON);
    (k, gap)
}

fn to_detection(corners: &[&Corner]) -> Detection {
    let opposite =
        corners.iter().enumerate().flat_map(|(i, a)| corners[i + 1..].iter().map(move |b| (*a, *b))).find(|(a, b)| {
            let center = ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0);
            let limit = if corners.len() > 2 { MAX_MISFIT_COMPLETED } else { MAX_MISFIT };
            misfit(a, center).max(misfit(b, center)) <= limit || cos_between(a, b) < OPPOSITE
        });
    let (x, y, size) = match opposite {
        // Two opposite corners fix the centre better than any estimate.
        Some((a, b)) => ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0, distance((a.x, a.y), (b.x, b.y))),
        None => {
            let k = if corners.len() > 1 { meet(corners[0], corners[1], 1.7).0 } else { 1.0 };
            let mean = |f: &dyn Fn(&Corner) -> f32| corners.iter().map(|c| f(c)).sum::<f32>() / corners.len() as f32;
            (mean(&|c| c.x + k * c.to_center.0), mean(&|c| c.y + k * c.to_center.1), k * mean(&size))
        }
    };
    let reading = Reading::of_same_print(&corners.iter().map(|c| c.reading).collect::<Vec<_>>());
    Detection::new(reading, (x, y), size, corners.iter().map(|c| (c.x, c.y)).collect())
}

/// Cosine of the angle between the directions in which two corners see their centre.
fn cos_between(a: &Corner, b: &Corner) -> f32 {
    let dot = a.to_center.0 * b.to_center.0 + a.to_center.1 * b.to_center.1;
    4.0 * dot / (size(a) * size(b)).max(f32::EPSILON)
}

fn size(c: &Corner) -> f32 {
    2.0 * c.to_center.0.hypot(c.to_center.1)
}

fn distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(s: &str) -> Card {
        s.parse().unwrap()
    }

    fn corner(c: &str, x: f32, y: f32, dx: f32, dy: f32) -> Corner {
        reading(c, 0.9, x, y, dx, dy)
    }

    /// Output grid with nothing in it, plus a way to draw an index.
    struct Grid {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    }

    impl Grid {
        fn new(rows: usize, cols: usize) -> Self {
            Self { data: vec![0.0; CHANNELS * rows * cols], rows, cols }
        }

        fn set(&mut self, channel: usize, row: usize, col: usize, v: f32) {
            self.data[(channel * self.rows + row) * self.cols + col] = v;
        }

        fn index(&mut self, row: usize, col: usize, heat: f32, rank: usize, suit: usize) {
            self.set(0, row, col, heat);
            self.set(5 + rank, row, col, 1.0);
            self.set(18 + suit, row, col, 1.0);
        }

        fn corners(&self) -> Vec<Corner> {
            corners(&self.data, self.rows, self.cols, 0.4)
        }
    }

    #[test]
    fn a_peak_becomes_a_corner_in_input_pixels() {
        let mut g = Grid::new(20, 30);
        g.index(10, 7, 0.9, 12, 1);
        g.set(1, 10, 7, 0.25);
        g.set(2, 10, 7, -0.25);
        g.set(3, 10, 7, 0.5);
        g.set(4, 10, 7, 1.0);
        let found = g.corners();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].card, card("KH"));
        // Cell 7 covers pixels 28..32, so its centre is 30, moved by a quarter cell.
        assert_eq!((found[0].x, found[0].y), (31.0, 41.0));
        assert_eq!(found[0].to_center, (32.0, 64.0));
    }

    #[test]
    fn the_shoulder_of_a_peak_is_not_a_second_corner() {
        let mut g = Grid::new(20, 30);
        g.index(10, 7, 0.9, 0, 0);
        g.index(10, 8, 0.8, 0, 0);
        g.index(9, 7, 0.7, 0, 0);
        assert_eq!(g.corners().len(), 1);
    }

    #[test]
    fn a_plateau_of_equal_values_gives_one_corner() {
        let mut g = Grid::new(20, 30);
        g.index(10, 7, 0.9, 0, 0);
        g.index(10, 8, 0.9, 0, 0);
        assert_eq!(g.corners().len(), 1);
    }

    #[test]
    fn a_peak_on_the_border_is_found() {
        let mut g = Grid::new(20, 30);
        g.index(0, 0, 0.9, 0, 0);
        g.index(19, 29, 0.9, 1, 0);
        assert_eq!(g.corners().len(), 2);
    }

    #[test]
    fn a_clear_index_with_an_unreadable_rank_is_kept_for_the_second_reader() {
        let mut g = Grid::new(20, 30);
        g.set(0, 5, 5, 0.95);
        for r in 0..13 {
            g.set(5 + r, 5, 5, 1.0 / 13.0);
        }
        g.set(18, 5, 5, 1.0);
        let found = g.corners();
        assert_eq!(found.len(), 1);
        assert!(found[0].confidence < 0.1);
    }

    #[test]
    fn corners_that_may_have_the_same_value_are_treated_as_if_they_had() {
        // The vectors are rough, and each corner leaves it open whether it is a spade or a club.
        let doubt = |spade: f32| Reading { suits: [spade, 0.0, 0.0, 1.0 - spade], ..Reading::of(card("7S"), 1.0) };
        let found = merge(vec![
            Corner::new(doubt(0.55), (100.0, 100.0), (52.0, 52.0)),
            Corner::new(doubt(0.45), (180.0, 220.0), (-52.0, -52.0)),
        ]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!((found[0].x, found[0].y), (140.0, 160.0), "in the middle between two opposite corners");
    }

    #[test]
    fn both_corners_of_a_card_make_one_card() {
        let found = merge(vec![corner("7S", 100.0, 100.0, 40.0, 60.0), corner("7S", 182.0, 218.0, -40.0, -60.0)]);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].corners.len(), 2);
        assert!((found[0].x - 141.0).abs() < 1.0 && (found[0].y - 159.0).abs() < 1.0, "{:?}", found[0]);
    }

    #[test]
    fn a_card_with_an_index_in_all_four_corners_is_one_card() {
        // French decks. The estimated centres disagree a little, as in practice.
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 42.0, 60.0),
            corner("7S", 180.0, 100.0, -40.0, 57.0),
            corner("7S", 180.0, 220.0, -36.0, -60.0),
            corner("7S", 100.0, 220.0, 40.0, -62.0),
        ]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].corners.len(), 4);
        assert!((found[0].x - 140.0).abs() < 2.0 && (found[0].y - 160.0).abs() < 2.0, "{:?}", found[0]);
        assert!((found[0].size - 144.0).abs() < 5.0, "{:?}", found[0]);
    }

    #[test]
    fn corners_that_all_underestimate_the_distance_are_still_one_card() {
        // Seen on real photos of large cards: right direction, a third too short.
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 27.0, 40.0),
            corner("7S", 180.0, 100.0, -26.0, 40.0),
            corner("7S", 180.0, 220.0, -27.0, -41.0),
            corner("7S", 100.0, 220.0, 25.0, -40.0),
        ]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!((found[0].x - 140.0).abs() < 2.0 && (found[0].y - 160.0).abs() < 2.0, "{:?}", found[0]);
    }

    #[test]
    fn four_corners_read_on_real_photos_are_one_card() {
        // As the network read them: the corners are in the right place, but the vectors are rough.
        let photos = [
            ("10H", [(382, 398, 301, 485), (238, 414, 338, 481), (394, 598, 320, 539), (266, 618, 337, 528)]),
            ("2H", [(298, 322, 390, 416), (410, 322, 331, 407), (298, 506, 390, 408), (414, 506, 315, 400)]),
            ("2S", [(162, 234, 262, 334), (398, 234, 310, 327), (158, 610, 246, 523), (390, 614, 289, 516)]),
            ("4H", [(274, 350, 346, 397), (362, 350, 319, 432), (402, 486, 327, 431), (298, 498, 342, 423)]),
            ("6H", [(386, 314, 298, 398), (266, 318, 359, 395), (390, 510, 323, 421), (270, 514, 337, 427)]),
            ("8H", [(406, 250, 412, 360), (142, 258, 259, 366), (146, 686, 190, 569), (414, 686, 301, 573)]),
            ("AS", [(250, 218, 363, 309), (486, 222, 373, 324), (250, 598, 323, 506), (486, 602, 385, 515)]),
            ("KS", [(238, 326, 285, 376), (362, 334, 293, 379), (358, 530, 316, 472), (234, 534, 281, 494)]),
        ];
        for (name, read) in photos {
            let at = |(x, y, cx, cy): (i32, i32, i32, i32)| {
                corner(name, x as f32, y as f32, (cx - x) as f32, (cy - y) as f32)
            };
            let found = merge(read.map(at).to_vec());
            assert_eq!(found.len(), 1, "{name}: {found:?}");
            assert_eq!(found[0].corners.len(), 4, "{name}");
        }
    }

    #[test]
    fn a_misread_corner_where_the_card_must_have_one_is_not_another_card() {
        // Two real photos: a jack whose top left V was read as D, and a five read as a three.
        let jack = merge(vec![
            reading("QH", 0.79, 230.0, 302.0, 66.0, 70.0),
            reading("JH", 0.92, 382.0, 302.0, -75.0, 72.0),
            reading("JH", 0.84, 234.0, 546.0, 77.0, -82.0),
        ]);
        assert_eq!(jack.len(), 1, "{jack:?}");
        assert_eq!(jack[0].card, card("JH"));
        assert!(jack[0].confidence < 0.8, "the doubt must show: {jack:?}");
        let five = merge(vec![
            reading("5S", 1.0, 170.0, 234.0, 90.0, 116.0),
            reading("5S", 0.5, 406.0, 250.0, -33.0, 97.0),
            reading("3S", 0.62, 150.0, 622.0, 65.0, -109.0),
            reading("5S", 0.99, 390.0, 634.0, -88.0, -117.0),
        ]);
        assert_eq!(five.len(), 1, "{five:?}");
        assert_eq!(five[0].card, card("5S"));
    }

    #[test]
    fn a_card_with_no_two_opposite_corners_alike_is_one_card_in_doubt() {
        // Two real photos: the spade was read as a club in the two corners on one side.
        let seven = [
            reading("7S", 0.60, 457.0, 279.0, 101.0, 101.0),
            reading("7C", 0.57, 675.0, 309.0, -139.0, 79.0),
            reading("7S", 0.73, 426.0, 407.0, 122.0, -67.0),
            reading("7C", 0.81, 651.0, 446.0, -111.0, -111.0),
        ];
        let five = [
            reading("5S", 0.42, 347.0, 194.0, 89.0, 57.0),
            reading("5C", 0.61, 540.0, 229.0, -108.0, 44.0),
            reading("5S", 0.60, 326.0, 310.0, 96.0, -47.0),
            reading("5C", 0.60, 513.0, 342.0, -69.0, -69.0),
        ];
        for (corners, (x, y)) in [(seven, (552.0, 360.0)), (five, (431.0, 269.0))] {
            let found = merge(corners.to_vec());
            assert_eq!(found.len(), 1, "{found:?}");
            assert!(distance((found[0].x, found[0].y), (x, y)) < 10.0, "{found:?}");
            assert!(found[0].confidence < 0.6, "the doubt must show: {found:?}");
            // One of the corners may be covered.
            for hidden in 0..4 {
                let visible: Vec<_> = (0..4).filter(|i| *i != hidden).map(|i| corners[i].clone()).collect();
                let found = merge(visible);
                assert_eq!(found.len(), 1, "without corner {hidden}: {found:?}");
                assert!(found[0].confidence < 0.8, "without corner {hidden}: {found:?}");
            }
        }
    }

    #[test]
    fn a_very_large_card_with_no_two_opposite_corners_alike_is_one_card() {
        // A real photo. On a card this large the vectors are less than half as long as they should be.
        let five = merge(vec![
            reading("5S", 0.48, 305.0, 414.0, 86.0, 136.0),
            reading("3S", 0.50, 686.0, 399.0, 28.0, 143.0),
            reading("5S", 0.51, 338.0, 1061.0, -93.0, -151.0),
            reading("3S", 0.58, 739.0, 1026.0, -78.0, -135.0),
        ]);
        assert_eq!(five.len(), 1, "{five:?}");
        assert!((700.0..780.0).contains(&five[0].size), "{five:?}");
        assert!(five[0].confidence < 0.6, "the doubt must show: {five:?}");
    }

    #[test]
    fn a_tiny_card_inside_another_one_is_artwork() {
        let seen = |at: (f32, f32), size: f32, corners: &[(f32, f32)]| {
            Detection::new(Reading::of("7S".parse().unwrap(), 0.9), at, size, corners.to_vec())
        };
        // A real jack from close by, and something in its picture.
        let jack = seen((640.0, 360.0), 620.0, &[(460.0, 107.0), (820.0, 613.0)]);
        assert!(seen((600.0, 300.0), 65.0, &[(580.0, 275.0)]).is_artwork_of(&jack));
        assert!(!seen((600.0, 300.0), 500.0, &[(580.0, 275.0)]).is_artwork_of(&jack), "a card lying on it");
        assert!(!seen((1000.0, 300.0), 65.0, &[(980.0, 275.0)]).is_artwork_of(&jack), "beside it");
        assert!(!jack.is_artwork_of(&jack));
        let covered = seen((640.0, 360.0), 620.0, &[(460.0, 107.0)]);
        assert!(!seen((600.0, 300.0), 65.0, &[(580.0, 275.0)]).is_artwork_of(&covered), "its size is only a guess");
    }

    #[test]
    fn a_card_that_fills_the_picture_is_one_card() {
        // Real photos, cut so tightly that the network sees no edges and takes the cards for wider ones.
        let two = merge(vec![
            corner("2H", 714.0, 138.0, 478.0, 412.0),
            corner("2H", 1202.0, 142.0, -440.0, 398.0),
            corner("2H", 708.0, 936.0, 470.0, -430.0),
            corner("2H", 1206.0, 938.0, -374.0, -576.0),
        ]);
        assert_eq!(two.len(), 1, "{two:?}");
        assert!((two[0].x - 957.0).abs() < 5.0 && (two[0].y - 538.0).abs() < 5.0, "{two:?}");
        // This one is seen at an angle too.
        let seven = merge(vec![
            corner("7H", 1070.0, 196.0, -214.0, 344.0),
            corner("7H", 604.0, 248.0, 490.0, 272.0),
            corner("7H", 1348.0, 854.0, -596.0, -266.0),
            corner("7H", 794.0, 954.0, 234.0, -360.0),
        ]);
        assert_eq!(seven.len(), 1, "{seven:?}");
    }

    #[test]
    fn corners_of_several_cards_in_a_grid_are_not_one_large_card() {
        // Real corners of a deck laid out in rows: of a seven, of the seven above it, and of the six beside it.
        // They form the rectangle of a card twice as large, but the vectors say otherwise.
        let found = merge(vec![
            corner("7H", 588.0, 578.0, -38.0, -52.0),
            corner("7H", 510.0, 324.0, 38.0, 51.0),
            corner("6H", 414.0, 472.0, 38.0, 52.0),
        ]);
        assert_eq!(found.len(), 3, "{found:?}");
    }

    #[test]
    fn two_cards_side_by_side_with_a_misread_corner_each_stay_two() {
        // Their four corners form a rectangle too, but a wider one than that of a card.
        let two = merge(vec![
            reading("7S", 0.9, 100.0, 100.0, 80.0, 128.0),
            reading("7C", 0.9, 260.0, 356.0, -80.0, -128.0),
            reading("4H", 0.9, 320.0, 100.0, 80.0, 128.0),
            reading("4D", 0.9, 480.0, 356.0, -80.0, -128.0),
        ]);
        assert_eq!(two.len(), 2, "{two:?}");
        assert!(two.iter().all(|d| d.confidence < 0.6 && (290.0..310.0).contains(&d.size)), "{two:?}");
    }

    #[test]
    fn a_card_half_under_another_one_stays_a_card_of_its_own() {
        // Two French cards of a hand: of the lower one the two corners on the left are visible.
        let hand = merge(vec![
            corner("7C", 140.0, 100.0, 80.0, 128.0),
            corner("7C", 300.0, 100.0, -80.0, 128.0),
            corner("7C", 140.0, 356.0, 80.0, -128.0),
            corner("7C", 300.0, 356.0, -80.0, -128.0),
            corner("7S", 90.0, 100.0, 80.0, 128.0),
            corner("7S", 90.0, 356.0, 80.0, -128.0),
        ]);
        assert_eq!(hand.len(), 2, "{hand:?}");
        assert!(hand.iter().all(|d| d.confidence > 0.89), "{hand:?}");
    }

    #[test]
    fn identical_four_cornered_cards_with_rough_vectors_stay_two() {
        // Side by side with hardly a gap, then half on top of each other.
        for (dx, hidden) in [(105.0, false), (45.0, true)] {
            let mut read = vec![];
            for (x, lower) in [(100.0, true), (100.0 + dx, false)] {
                read.push(corner("7S", x, 100.0, 52.0, 58.0));
                read.push(corner("7S", x, 220.0, 47.0, -66.0));
                if !(lower && hidden) {
                    read.push(corner("7S", x + 80.0, 100.0, -30.0, 52.0));
                    read.push(corner("7S", x + 80.0, 220.0, -34.0, -48.0));
                }
            }
            let found = merge(read);
            assert_eq!(found.len(), 2, "moved by {dx}: {found:?}");
        }
    }

    #[test]
    fn the_right_one_of_two_close_corners_completes_a_card() {
        // Two sevens on top of each other, 21 px apart. The lower one shows a single corner.
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 40.0, 60.0),
            corner("7S", 180.0, 100.0, -40.0, 60.0),
            corner("7S", 180.0, 220.0, -40.0, -60.0),
            corner("7S", 100.0, 220.0, 40.0, -60.0),
            reading("7S", 0.99, 195.0, 85.0, -40.0, 60.0),
        ]);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].corners.contains(&(180.0, 100.0)), "{found:?}");
    }

    #[test]
    fn a_card_laid_crosswise_over_another_stays_a_card_of_its_own() {
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 40.0, 60.0),
            corner("7S", 180.0, 220.0, -40.0, -60.0),
            corner("6D", 202.0, 121.0, -60.0, 41.0),
            corner("6D", 82.0, 201.0, 58.0, -40.0),
        ]);
        assert_eq!(found.len(), 2, "{found:?}");
    }

    #[test]
    fn three_of_four_corners_are_still_one_card_in_the_right_place() {
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 40.0, 60.0),
            corner("7S", 180.0, 100.0, -40.0, 60.0),
            corner("7S", 180.0, 220.0, -40.0, -60.0),
        ]);
        assert_eq!(found.len(), 1);
        assert!((found[0].x - 140.0).abs() < 2.0 && (found[0].y - 160.0).abs() < 2.0, "{:?}", found[0]);
    }

    #[test]
    fn a_card_with_one_visible_corner_is_still_a_card() {
        let found = merge(vec![corner("7S", 100.0, 100.0, 40.0, 60.0)]);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].x, found[0].y), (140.0, 160.0));
    }

    #[test]
    fn opposite_corners_that_point_past_each_other_are_one_card() {
        // Real readings of a small four of clubs, all of it visible.
        for (one, other) in [
            ((935.0, 677.0, 60.0, 30.0), (1014.0, 783.0, -43.0, -50.0)),
            ((932.0, 682.0, 56.0, 24.0), (1009.0, 787.0, -47.0, -55.0)),
            ((937.0, 677.0, 61.0, 27.0), (1016.0, 780.0, -48.0, -48.0)),
        ] {
            let at = |(x, y, dx, dy)| reading("4C", 0.98, x, y, dx, dy);
            let found = merge(vec![at(one), at(other)]);
            assert_eq!(found.len(), 1, "{found:?}");
            let middle = ((one.0 + other.0) / 2.0, (one.1 + other.1) / 2.0);
            assert_eq!((found[0].x, found[0].y), middle, "opposite corners show exactly where the centre is");
        }
    }

    #[test]
    fn two_identical_cards_side_by_side_stay_two() {
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 40.0, 60.0),
            corner("7S", 180.0, 220.0, -40.0, -60.0),
            corner("7S", 220.0, 100.0, 40.0, 60.0),
            corner("7S", 300.0, 220.0, -40.0, -60.0),
        ]);
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn a_pip_next_to_the_index_is_not_another_index() {
        // Real readings of an eight of clubs: both corners, and the pip beside one of them, which points to the same centre.
        let found = merge(vec![
            reading("8C", 1.0, 824.0, 372.0, 36.0, 52.0),
            reading("8C", 1.0, 892.0, 480.0, -33.0, -56.0),
            reading("8C", 0.9, 875.0, 477.0, -24.0, -57.0),
        ]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].corners.len(), 2);
        // The same with the other corner covered.
        let found =
            merge(vec![reading("8C", 1.0, 892.0, 480.0, -33.0, -56.0), reading("8C", 0.9, 875.0, 477.0, -24.0, -57.0)]);
        assert_eq!(found.len(), 1, "{found:?}");
    }

    #[test]
    fn two_identical_overlapping_cards_stay_two() {
        // The lower card shows only its top-left index, 20 px away from the upper card's.
        let found = merge(vec![
            corner("7S", 100.0, 100.0, 40.0, 60.0),
            corner("7S", 120.0, 100.0, 40.0, 60.0),
            corner("7S", 200.0, 220.0, -40.0, -60.0),
        ]);
        assert_eq!(found.len(), 2);
        assert_eq!(found.iter().map(|d| d.corners.len()).sum::<usize>(), 3);
    }

    fn reading(c: &str, confidence: f32, x: f32, y: f32, dx: f32, dy: f32) -> Corner {
        Corner::new(Reading::of(card(c), confidence), (x, y), (dx, dy))
    }

    #[test]
    fn corners_of_one_card_that_disagree_give_one_card_with_a_doubt() {
        let found =
            merge(vec![reading("6S", 0.95, 100.0, 100.0, 40.0, 60.0), reading("9S", 0.60, 180.0, 220.0, -40.0, -60.0)]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].card, card("6S"));
        assert!(found[0].confidence < 0.7, "{found:?}");
    }

    #[test]
    fn corners_of_one_french_card_that_disagree_give_one_card() {
        let found = merge(vec![
            reading("6S", 0.9, 100.0, 100.0, 40.0, 60.0),
            reading("6S", 0.9, 180.0, 100.0, -40.0, 60.0),
            reading("9S", 0.6, 180.0, 220.0, -40.0, -60.0),
            reading("6S", 0.9, 100.0, 220.0, 40.0, -60.0),
        ]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!((found[0].card, found[0].corners.len()), (card("6S"), 4));
    }

    #[test]
    fn a_faint_corner_that_is_there_is_kept_with_low_confidence() {
        let mut g = Grid::new(20, 30);
        g.set(0, 5, 5, 0.6);
        g.set(5, 5, 5, 0.5);
        g.set(18, 5, 5, 1.0);
        let found = g.corners();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].confidence, 0.5, "how sure the value is, not how visible the corner is");
    }

    #[test]
    fn a_doubt_between_two_suits_is_passed_on() {
        let mut g = Grid::new(20, 30);
        g.index(5, 5, 0.9, 6, 0);
        g.set(18, 5, 5, 0.6);
        g.set(21, 5, 5, 0.4);
        let found = g.corners();
        assert_eq!((found[0].card, found[0].reading.suits), (card("7S"), [0.6, 0.0, 0.0, 0.4]));
        let found = merge(vec![found[0].clone()]);
        assert_eq!((found[0].confidence, found[0].reading.suits), (0.6, [0.6, 0.0, 0.0, 0.4]));
    }

    #[test]
    fn a_blurred_corner_does_not_spoil_a_clear_one() {
        let found =
            merge(vec![reading("6S", 0.99, 100.0, 100.0, 40.0, 60.0), reading("6S", 0.4, 180.0, 220.0, -40.0, -60.0)]);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].confidence > 0.98, "{found:?}");
    }

    #[test]
    fn different_cards_with_the_same_centre_stay_two() {
        let found = merge(vec![corner("7S", 100.0, 100.0, 40.0, 60.0), corner("6D", 200.0, 120.0, -60.0, 40.0)]);
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn a_four_corner_card_seen_at_a_flat_angle_is_one_card() {
        // From a photo: the far side is shorter, and the card looks almost square.
        let corners = [(255.0, 338.0), (396.0, 334.0), (424.0, 512.0), (238.0, 520.0)];
        let found = merge(corners.map(|(x, y)| corner("9H", x, y, 0.8 * (330.0 - x), 0.8 * (425.0 - y))).to_vec());
        assert_eq!(found.len(), 1, "{found:?}");
        assert_eq!(found[0].corners.len(), 4);
    }
}
