//! Turns raw network output into cards.
//!
//! The network looks for card *indices* (the rank and suit printed in a corner),
//! because in a real hand the corner is often the only visible part of a card.
//! Each index also points at the centre of its card, which is how the
//! corners of one card are recognised as a single card.

use crate::card::Card;

/// Network output channels per cell. See `training/model.py`.
pub const CHANNELS: usize = 22;
/// Input pixels per output cell.
pub const STRIDE: f32 = 4.0;
const VECTOR_UNIT: f32 = 64.0;
/// A corner whose value is less certain than this is not worth a guess.
const MIN_READABLE: f32 = 0.2;

/// One visible card index, in input pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Corner {
    pub card: Card,
    pub x: f32,
    pub y: f32,
    /// Vector from the index to the centre of the card.
    pub to_center: (f32, f32),
    /// How sure the value is, from 0 to 1.
    pub confidence: f32,
}

/// One physical card seen in one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Detection {
    pub card: Card,
    /// Card centre.
    pub x: f32,
    pub y: f32,
    /// Distance between the card's two indices, a little less than its height.
    pub size: f32,
    /// How sure the value is, from 0 to 1. Lower when the corners disagree.
    pub confidence: f32,
    /// Where the visible indices are: up to two, or four on French decks.
    pub corners: Vec<(f32, f32)>,
}

/// Reads corners out of a `CHANNELS x rows x cols` output.
/// `min_visible` is how clearly there must be a corner at all, whatever its value.
pub fn corners(cells: &[f32], rows: usize, cols: usize, min_visible: f32) -> Vec<Corner> {
    assert_eq!(cells.len(), CHANNELS * rows * cols, "unexpected network output size");
    let plane = rows * cols;
    let heat = &cells[..plane];
    let best = |channels: std::ops::Range<usize>, i: usize| {
        channels
            .clone()
            .map(|c| (c - channels.start, cells[c * plane + i]))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("channel range is not empty")
    };
    let mut out = vec![];
    for row in 0..rows {
        for col in 0..cols {
            let i = row * cols + col;
            if heat[i] < min_visible || !is_peak(heat, rows, cols, row, col) {
                continue;
            }
            let (rank, rank_p) = best(5..18, i);
            let (suit, suit_p) = best(18..22, i);
            let confidence = rank_p * suit_p;
            if confidence < MIN_READABLE {
                continue;
            }
            let at = |c: usize| cells[c * plane + i];
            out.push(Corner {
                card: Card::new(rank, suit),
                x: (col as f32 + 0.5 + at(1)) * STRIDE,
                y: (row as f32 + 0.5 + at(2)) * STRIDE,
                to_center: (at(3) * VECTOR_UNIT, at(4) * VECTOR_UNIT),
                confidence,
            });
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
        if kept.iter().all(|k| distance((k.x, k.y), (c.x, c.y)) > 0.1 * size(k).min(size(&c))) {
            kept.push(c);
        }
    }

    // Corners of one card point at the same centre from different sides.
    let mut pairs = vec![];
    for (i, a) in kept.iter().enumerate() {
        for (j, b) in kept.iter().enumerate().skip(i + 1) {
            if let Some(gap) = same_card(a, b) {
                pairs.push((gap, i, j));
            }
        }
    }
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("distances are numbers"));
    let mut group: Vec<usize> = (0..kept.len()).collect();
    for (_, i, j) in pairs {
        let (gi, gj) = (group[i], group[j]);
        let members = |g: usize| (0..kept.len()).filter(|k| group[*k] == g).collect::<Vec<_>>();
        let (left, right) = (members(gi), members(gj));
        let fits = left.iter().all(|a| right.iter().all(|b| same_card(&kept[*a], &kept[*b]).is_some()));
        if gi != gj && fits {
            right.into_iter().for_each(|k| group[k] = gi);
        }
    }
    (0..kept.len())
        .map(|g| (0..kept.len()).filter(|k| group[*k] == g).map(|k| &kept[k]).collect::<Vec<_>>())
        .filter(|members| !members.is_empty())
        .map(|members| to_detection(&members))
        .collect()
}

/// Whether two corners can be of one card, as a rank: lower is likelier.
///
/// Corners read as different cards can still be one card with a misread. Two cards
/// laid crosswise share a centre too, but their corners are then a right angle apart.
fn same_card(a: &Corner, b: &Corner) -> Option<(bool, f32)> {
    let cos = cos_between(a, b);
    let misread = a.card != b.card;
    let (_, gap) = meet(a, b, if misread { 1.2 } else { 1.7 });
    let fits = if misread { gap < 0.08 && cos.abs() > 0.2 } else { gap < 0.25 };
    (fits && cos < 0.8).then_some((misread, gap))
}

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
    let opposite = corners
        .iter()
        .enumerate()
        .flat_map(|(i, a)| corners[i + 1..].iter().map(move |b| (*a, *b)))
        .find(|(a, b)| cos_between(a, b) < -0.85);
    let (x, y, size) = match opposite {
        // Two opposite corners fix the centre better than any estimate.
        Some((a, b)) => ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0, distance((a.x, a.y), (b.x, b.y))),
        None => {
            let k = if corners.len() > 1 { meet(corners[0], corners[1], 1.7).0 } else { 1.0 };
            let mean = |f: &dyn Fn(&Corner) -> f32| corners.iter().map(|c| f(c)).sum::<f32>() / corners.len() as f32;
            (mean(&|c| c.x + k * c.to_center.0), mean(&|c| c.y + k * c.to_center.1), k * mean(&size))
        }
    };
    let votes = |card: Card| corners.iter().filter(|c| c.card == card).map(|c| c.confidence).sum::<f32>();
    let best = corners.iter().max_by(|a, b| votes(a.card).total_cmp(&votes(b.card))).expect("a group has members");
    let agreement = votes(best.card) / corners.iter().map(|c| c.confidence).sum::<f32>();
    let surest = corners.iter().filter(|c| c.card == best.card).map(|c| c.confidence).fold(0.0, f32::max);
    Detection {
        card: best.card,
        x,
        y,
        size,
        confidence: surest * agreement,
        corners: corners.iter().map(|c| (c.x, c.y)).collect(),
    }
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
        Corner { card: card(c), x, y, to_center: (dx, dy), confidence: 0.9 }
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
    fn a_clear_index_with_an_unreadable_rank_is_dropped() {
        let mut g = Grid::new(20, 30);
        g.set(0, 5, 5, 0.95);
        for r in 0..13 {
            g.set(5 + r, 5, 5, 1.0 / 13.0);
        }
        g.set(18, 5, 5, 1.0);
        assert!(g.corners().is_empty());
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
        Corner { confidence, ..corner(c, x, y, dx, dy) }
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
    fn different_cards_with_the_same_centre_stay_two() {
        let found = merge(vec![corner("7S", 100.0, 100.0, 40.0, 60.0), corner("6D", 200.0, 120.0, -60.0, 40.0)]);
        assert_eq!(found.len(), 2);
    }
}
