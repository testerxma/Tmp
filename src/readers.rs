//! The two readers that look at a card whose place and direction are known.
//!
//! One reads the index in each corner, upright and enlarged. The other looks at the middle of the card, at how
//! many pips there are and what shape they have, but never at the corners. Two readers of different prints
//! hardly ever make the same mistake.

use anyhow::Result;
use ort::session::Session;
use ort::value::TensorRef;

use crate::capture::Frame;
use crate::decode::Detection;
use crate::reading::Reading;
use crate::view::View;

/// Size of the views the networks are given.
const CARD_VIEW: [usize; 2] = [112, 160];
const INDEX_VIEW: [usize; 2] = [80, 112];
/// What is shown in there. The same numbers are in `training/readers.py`: height of the card as a fraction
/// of its view, and of the view of an index as a fraction of the card.
const CARD_IN_VIEW: f32 = 0.86;
const VIEW_OF_INDEX: f32 = 0.4;
/// Angle between the long side of a card and the line from its centre to an index, in degrees, and length
/// of that line as a fraction of the height.
const INDEX_ANGLE: f32 = 38.5;
const INDEX_REACH: f32 = 0.46;
/// Outputs of a network that names a card: ranks and suits.
const NAMES: usize = 13 + 4;

/// What was read on one card.
#[derive(Clone, Debug, PartialEq)]
pub struct Prints {
    /// In each of its corners, in their order. Empty if this does not look like a card.
    pub index: Vec<Reading>,
    /// In the middle. On court cards that tells the suit, but not whether it is a jack, a queen or a king.
    /// On a card that is partly covered it only tells the suit, because some pips may be hidden.
    pub pips: Reading,
}

pub struct Readers {
    index: Session,
    pips: Session,
    input: Vec<f32>,
}

impl Readers {
    pub fn new(index: Session, pips: Session) -> Self {
        Self { index, pips, input: vec![] }
    }

    pub fn read(&mut self, frame: &Frame, region: [usize; 4], cards: &[Detection]) -> Result<Vec<Prints>> {
        let poses: Vec<[Pose; 2]> = cards.iter().map(poses).collect();
        let views: Vec<_> = poses.iter().flatten().map(Pose::card).collect();
        let pips = run(&mut self.pips, &mut self.input, frame, region, &views)?;
        // Only one of the two poses of a card is right, and only there the network recognises a card.
        let upright = |out: &Vec<f32>| out[NAMES];
        let best: Vec<_> = poses
            .iter()
            .zip(pips.chunks_exact(2))
            .map(
                |(poses, out)| {
                    if upright(&out[0]) > upright(&out[1]) { (poses[0], &out[0]) } else { (poses[1], &out[1]) }
                },
            )
            .collect();

        let views: Vec<_> =
            best.iter().zip(cards).flat_map(|((p, _), d)| d.corners.iter().map(|c| p.index(*c))).collect();
        let mut index = run(&mut self.index, &mut self.input, frame, region, &views)?.into_iter();
        let prints = best.iter().zip(cards).map(|((_, out), card)| {
            let own: Vec<_> = index.by_ref().take(card.corners.len()).map(|out| reading(&out)).collect();
            let pips = reading(out).trusted(upright(out));
            let ranks = if opposite(card).is_some() { pips.ranks } else { Reading::UNKNOWN.ranks };
            Prints { index: if upright(out) > 0.5 { own } else { vec![] }, pips: Reading { ranks, ..pips } }
        });
        Ok(prints.collect())
    }
}

/// What a network says about each of the views, which are all of the same size.
fn run(
    session: &mut Session,
    input: &mut Vec<f32>,
    frame: &Frame,
    region: [usize; 4],
    views: &[View],
) -> Result<Vec<Vec<f32>>> {
    let Some(first) = views.first() else {
        return Ok(vec![]);
    };
    input.resize(views.len() * first.values(), 0.0);
    for (view, input) in views.iter().zip(input.chunks_exact_mut(first.values())) {
        view.cut(input, frame, region);
    }
    let tensor = TensorRef::from_array_view(([views.len(), 3, first.height, first.width], &input[..]))?;
    let outputs = session.run(ort::inputs![tensor])?;
    let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
    anyhow::ensure!(shape.len() == 2 && shape[1] as usize >= NAMES, "unexpected network output {shape:?}");
    Ok(values.chunks_exact(shape[1] as usize).map(<[f32]>::to_vec).collect())
}

fn reading(out: &[f32]) -> Reading {
    Reading { ranks: std::array::from_fn(|r| out[r]), suits: std::array::from_fn(|s| out[13 + s]) }
}

/// One way a card may be lying.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    center: (f32, f32),
    /// From there towards the middle of a short side, one pixel long.
    up: (f32, f32),
    /// How tall the card is.
    height: f32,
}

impl Pose {
    /// The whole card upright, or upside down, which looks the same.
    fn card(&self) -> View {
        let [width, height] = CARD_VIEW;
        self.view(self.center, self.up, self.height / CARD_IN_VIEW / height as f32, width, height)
    }

    /// The index at this place. It is upright seen from its own end of the card.
    fn index(&self, at: (f32, f32)) -> View {
        let [width, height] = INDEX_VIEW;
        let above = (at.0 - self.center.0) * self.up.0 + (at.1 - self.center.1) * self.up.1 > 0.0;
        let up = if above { self.up } else { (-self.up.0, -self.up.1) };
        self.view(at, up, self.height * VIEW_OF_INDEX / height as f32, width, height)
    }

    fn view(&self, center: (f32, f32), up: (f32, f32), scale: f32, width: usize, height: usize) -> View {
        View { center, right: (-up.1 * scale, up.0 * scale), width, height }
    }
}

/// Two corners of this card with its centre exactly between them. If there are any, all of it is likely to be visible.
fn opposite(card: &Detection) -> Option<[(f32, f32); 2]> {
    let is_opposite =
        |a: &(f32, f32), b: &(f32, f32)| (a.0 + b.0 - 2.0 * card.x).hypot(a.1 + b.1 - 2.0 * card.y) < 0.03 * card.size;
    let mut firsts = card.corners.iter().enumerate();
    firsts.find_map(|(i, a)| Some([*a, *card.corners[i + 1..].iter().find(|b| is_opposite(a, b))?]))
}

/// The two ways a card may be lying given where its indices were found.
fn poses(card: &Detection) -> [Pose; 2] {
    let center = (card.x, card.y);
    let from_center = |c: (f32, f32)| (c.0 - center.0, c.1 - center.1);
    let pair = opposite(card);
    let first = pair.map_or(card.corners[0], |[a, _]| a);
    let third = card.corners.iter().find(|c| **c != first && pair.is_none_or(|[_, b]| **c != b));
    let a = from_center(first);
    // Each of these may lead from the centre to the middle of a short side of the card: its top or its bottom.
    let ups = match (pair, third) {
        // Three corners: two sides meet in one of them, a short and a long one.
        (Some([_, b]), Some(c)) => {
            let (b, c) = (from_center(b), from_center(*c));
            [(a.0 + c.0, a.1 + c.1), (b.0 + c.0, b.1 + c.1)]
        }
        // Two corners at the ends of one side, which may be either.
        (None, Some(c)) => {
            let c = from_center(*c);
            [(a.0 + c.0, a.1 + c.1), (-a.1 - c.1, a.0 + c.0)]
        }
        // One corner, or two opposite ones: the left or the right one of a short side.
        (_, None) => [INDEX_ANGLE, -INDEX_ANGLE].map(|angle| {
            let (sin, cos) = angle.to_radians().sin_cos();
            (a.0 * cos - a.1 * sin, a.0 * sin + a.1 * cos)
        }),
    };
    let height = a.0.hypot(a.1) / INDEX_REACH;
    ups.map(|up| {
        let length = up.0.hypot(up.1).max(f32::EPSILON);
        Pose { center, up: (up.0 / length, up.1 / length), height }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card of this height lying at (500, 400), turned by `turn` degrees, with these of its indices found:
    /// 0 is the top left one, then clockwise. `angle` is that between the long side and the line to an index.
    fn card(height: f32, turn: f32, angle: f32, found: &[usize]) -> Detection {
        let reach = INDEX_REACH * height;
        let corners = found.iter().map(|i| {
            let a = (turn + [-angle, angle, 180.0 - angle, 180.0 + angle][*i]).to_radians();
            (500.0 + reach * a.sin(), 400.0 - reach * a.cos())
        });
        Detection::new(Reading::UNKNOWN, (500.0, 400.0), 2.0 * reach, corners.collect())
    }

    /// Whether a card like that lies in this pose, or upside down, and is seen in full.
    fn is_upright(pose: &Pose, height: f32, turn: f32) -> bool {
        let [w, h] = CARD_VIEW.map(|side| side as f32);
        let top = pose.card().to_frame((w / 2.0, h * (1.0 - CARD_IN_VIEW) / 2.0));
        let (sin, cos) = turn.to_radians().sin_cos();
        let edge = (height / 2.0 * sin, -height / 2.0 * cos);
        [1.0, -1.0].iter().any(|side| (top.0 - 500.0 - side * edge.0).hypot(top.1 - 400.0 - side * edge.1) < 2.0)
    }

    #[test]
    fn one_of_two_poses_is_how_the_card_lies() {
        for turn in [0.0, 30.0, 90.0, 200.0] {
            for found in [&[0, 2][..], &[2, 0], &[1, 3]] {
                let poses = poses(&card(350.0, turn, INDEX_ANGLE, found));
                assert!(poses.iter().any(|p| is_upright(p, 350.0, turn)), "{turn} {found:?} {poses:?}");
            }
        }
    }

    #[test]
    fn three_indices_show_exactly_how_the_card_lies() {
        // Whatever the shape of the rectangle they form.
        for angle in [30.0, 38.0, 46.0] {
            for found in [&[0, 1, 2, 3][..], &[3, 1, 0], &[2, 3, 1]] {
                let poses = poses(&card(200.0, 25.0, angle, found));
                assert!(poses.iter().any(|p| is_upright(p, 200.0, 25.0)), "{angle} {found:?} {poses:?}");
            }
        }
    }

    #[test]
    fn a_covered_card_lies_the_way_its_corner_points() {
        for turn in [0.0, 110.0] {
            for found in [&[0][..], &[1], &[2], &[3]] {
                let poses = poses(&card(300.0, turn, INDEX_ANGLE, found));
                assert!(poses.iter().any(|p| is_upright(p, 300.0, turn)), "{turn} {found:?} {poses:?}");
            }
        }
    }

    #[test]
    fn two_indices_on_one_side_show_how_the_card_lies() {
        for angle in [30.0, 38.0, 46.0] {
            for found in [&[0, 1][..], &[1, 2], &[3, 0]] {
                let poses = poses(&card(300.0, 40.0, angle, found));
                assert!(poses.iter().any(|p| is_upright(p, 300.0, 40.0)), "{angle} {found:?} {poses:?}");
            }
        }
    }

    #[test]
    fn every_index_is_shown_upright_seen_from_its_end_of_the_card() {
        let card = card(300.0, 30.0, INDEX_ANGLE, &[0, 1, 2, 3]);
        let pose = poses(&card).into_iter().find(|p| is_upright(p, 300.0, 30.0)).unwrap();
        let (sin, cos) = 30f32.to_radians().sin_cos();
        for (i, at) in card.corners.iter().enumerate() {
            let view = pose.index(*at);
            assert_eq!(view.center, *at);
            // The top edge of the view is a fifth of the card's height away, towards the nearest short side.
            let top = view.to_frame((INDEX_VIEW[0] as f32 / 2.0, 0.0));
            let up = if i < 2 { (sin, -cos) } else { (-sin, cos) };
            let expected = (at.0 + 60.0 * up.0, at.1 + 60.0 * up.1);
            assert!((top.0 - expected.0).hypot(top.1 - expected.1) < 0.5, "corner {i}: {top:?} {expected:?}");
        }
    }
}
