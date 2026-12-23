//! A second, closer look at a card.
//!
//! In the whole picture a card may be small, large or lying at any angle, and the network
//! misreads some of those. So the surroundings of a card are cut out, brought to the size the
//! network reads best and turned several ways. What most of these views agree on is hardly ever wrong.

use crate::capture::Frame;
use crate::card::Card;
use crate::decode::{Corner, Detection, PADDING};

/// Side of a view, in pixels.
pub const SIDE: usize = 416;
/// Size of the card in a view, measured like [`Detection::size`]. What the network reads best.
const CARD: f32 = 320.0;
/// How far from the centre of its card a corner may be for a view to show all of it, in card sizes.
const REACH: f32 = 0.62;
/// How many of the views must show a corner for it to be there.
const MIN_VIEWS: f32 = 0.5;

/// How long a spot where nothing was found is left alone.
const DISMISS_SECS: f64 = 0.5;

/// A square piece of the picture around one card, scaled and turned.
pub struct View {
    center: (f32, f32),
    /// Where one pixel to the right in the view leads in the picture.
    right: (f32, f32),
}

impl View {
    /// `angle` is in degrees.
    pub fn new(card: &Detection, angle: f32) -> Self {
        let scale = card.size.max(1.0) / CARD;
        let (sin, cos) = angle.to_radians().sin_cos();
        Self { center: (card.x, card.y), right: (scale * cos, scale * sin) }
    }

    pub fn vector_to_frame(&self, (x, y): (f32, f32)) -> (f32, f32) {
        (x * self.right.0 - y * self.right.1, x * self.right.1 + y * self.right.0)
    }

    pub fn to_frame(&self, (x, y): (f32, f32)) -> (f32, f32) {
        let middle = SIDE as f32 / 2.0;
        let (x, y) = self.vector_to_frame((x - middle, y - middle));
        (self.center.0 + x, self.center.1 + y)
    }

    pub fn corner_to_frame(&self, c: Corner) -> Corner {
        let (x, y) = self.to_frame((c.x, c.y));
        Corner { x, y, to_center: self.vector_to_frame(c.to_center), ..c }
    }

    /// Fills `input` with this view, one plane per colour. Outside `region`
    /// (x, y, width, height in pixels) there is nothing to see.
    pub fn cut(&self, input: &mut Vec<f32>, frame: &Frame, region: [usize; 4]) {
        // Where the picture is made smaller, several of its pixels go into one.
        let samples = self.right.0.hypot(self.right.1).ceil().max(1.0) as usize;
        let share = 1.0 / (samples * samples) as f32;
        let part = |k: usize| (k as f32 + 0.5) / samples as f32;
        let within: Vec<_> =
            (0..samples * samples).map(|i| self.vector_to_frame((part(i % samples), part(i / samples)))).collect();
        input.clear();
        input.resize(3 * SIDE * SIDE, 0.0);
        let (red, rest) = input.split_at_mut(SIDE * SIDE);
        let (green, blue) = rest.split_at_mut(SIDE * SIDE);
        for row in 0..SIDE {
            let start = self.to_frame((0.0, row as f32));
            let line = row * SIDE..(row + 1) * SIDE;
            let pixels = red[line.clone()].iter_mut().zip(&mut green[line.clone()]).zip(&mut blue[line]);
            for (col, ((r, g), b)) in pixels.enumerate() {
                let (x, y) = (start.0 + col as f32 * self.right.0, start.1 + col as f32 * self.right.1);
                for (dx, dy) in &within {
                    let color = sample(frame, region, (x + dx, y + dy));
                    *r += color[0] * share;
                    *g += color[1] * share;
                    *b += color[2] * share;
                }
            }
        }
    }
}

/// Colour at a point, blended from the four pixels around it.
#[inline]
fn sample(frame: &Frame, [left, top, width, height]: [usize; 4], (x, y): (f32, f32)) -> [f32; 3] {
    let (x, y) = (x - left as f32, y - top as f32);
    if !(x >= 0.0 && y >= 0.0 && x < width as f32 && y < height as f32) {
        return [PADDING; 3];
    }
    let (x, y) = ((x - 0.5).clamp(0.0, (width - 1) as f32), (y - 0.5).clamp(0.0, (height - 1) as f32));
    // `as i32` is much faster than `as usize`.
    let (col, row) = (x as i32 as usize, y as i32 as usize);
    let (fx, fy) = (x - col as f32, y - row as f32);
    let (right, down) = (if col + 1 < width { 3 } else { 0 }, if row + 1 < height { frame.width * 3 } else { 0 });
    let first = ((top + row) * frame.width + left + col) * 3;
    let upper = &frame.rgb[first..first + right + 3];
    let lower = &frame.rgb[first + down..first + down + right + 3];
    std::array::from_fn(|c| {
        let blend = |line: &[u8]| line[c] as f32 * (1.0 - fx) + line[right + c] as f32 * fx;
        blend(upper) * (1.0 - fy) + blend(lower) * fy
    })
}

/// Whether the views of `card` show the index at `(x, y)` whole.
pub fn covers(card: &Detection, (x, y): (f32, f32)) -> bool {
    (x - card.x).hypot(y - card.y) < REACH * card.size
}

/// Whether the views of `a` are as good as views of `b`.
pub fn same_view(a: &Detection, b: &Detection) -> bool {
    (a.x - b.x).hypot(a.y - b.y) < 0.1 * a.size && (0.8..1.25).contains(&(b.size / a.size))
}

/// Spots that looked like a card in the whole picture, but not from close by. Artwork does that,
/// in every frame, and need not be looked at each time.
#[derive(Default)]
pub struct Dismissed(Vec<(Detection, f64)>);

impl Dismissed {
    pub fn add(&mut self, spot: Detection, time: f64) {
        self.0.push((spot, time));
    }

    pub fn contains(&self, d: &Detection) -> bool {
        self.0.iter().any(|(spot, _)| spot.card == d.card && same_view(spot, d))
    }

    pub fn forget_old(&mut self, now: f64) {
        self.0.retain(|(_, time)| now - time < DISMISS_SECS);
    }
}

/// One corner for each index that at least half of the views show, with the value most of them read.
/// Corners closer than `near` are the same one.
pub fn agree(views: Vec<Vec<Corner>>, near: f32) -> Vec<Corner> {
    let needed = MIN_VIEWS * views.len() as f32;
    let mut groups: Vec<Vec<Corner>> = vec![];
    for view in views {
        let known = groups.len();
        for c in view {
            let gap = |g: &Vec<Corner>| (g[0].x - c.x).hypot(g[0].y - c.y);
            let nearest = groups[..known].iter_mut().min_by(|a, b| gap(a).total_cmp(&gap(b)));
            match nearest.filter(|g| gap(g) < near) {
                Some(group) => group.push(c),
                None => groups.push(vec![c]),
            }
        }
    }
    groups.into_iter().filter(|g| g.len() as f32 >= needed).map(|g| average(&g)).collect()
}

fn average(readings: &[Corner]) -> Corner {
    let mean = |f: fn(&Corner) -> f32| readings.iter().map(f).sum::<f32>() / readings.len() as f32;
    let votes = |card: Card| readings.iter().filter(|c| c.card == card).map(|c| c.confidence).sum::<f32>();
    let best = readings.iter().map(|c| c.card).max_by(|a, b| votes(*a).total_cmp(&votes(*b)));
    let card = best.expect("a group has members");
    Corner {
        card,
        x: mean(|c| c.x),
        y: mean(|c| c.y),
        to_center: (mean(|c| c.to_center.0), mean(|c| c.to_center.1)),
        confidence: votes(card) / readings.len() as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detection(x: f32, y: f32, size: f32) -> Detection {
        Detection { card: "7S".parse().unwrap(), x, y, size, confidence: 0.5, corners: vec![] }
    }

    fn close(a: (f32, f32), b: (f32, f32)) -> bool {
        (a.0 - b.0).hypot(a.1 - b.1) < 0.01
    }

    #[test]
    fn a_view_shows_the_card_in_its_middle_at_the_best_size() {
        let v = View::new(&detection(300.0, 200.0, 160.0), 90.0);
        let middle = SIDE as f32 / 2.0;
        assert!(close(v.to_frame((middle, middle)), (300.0, 200.0)));
        // Half the size of the card is 80 pixels in the picture. Turned by a quarter.
        let edge = v.to_frame((middle + CARD / 2.0, middle));
        assert!(close(edge, (300.0, 280.0)), "{edge:?}");
        let vector = v.vector_to_frame((CARD, 0.0));
        assert!(close(vector, (0.0, 160.0)), "{vector:?}");
    }

    /// Black, but for a white square of 10 pixels around (50, 30).
    fn picture() -> Frame {
        let white = |x: i32, y: i32| (45..55).contains(&x) && (25..35).contains(&y);
        let rgb = (0..60 * 100).flat_map(|i| [if white(i % 100, i / 100) { 255 } else { 0 }; 3]).collect();
        Frame { width: 100, height: 60, rgb, time: 0.0 }
    }

    #[test]
    fn a_view_is_cut_out_of_the_picture() {
        for (size, angle) in [(CARD / 4.0, 0.0), (CARD / 4.0, 90.0), (CARD * 2.0, 0.0)] {
            let v = View::new(&detection(50.0, 30.0, size), angle);
            let mut input = vec![];
            v.cut(&mut input, &picture(), [0, 0, 100, 60]);
            assert_eq!(input.len(), 3 * SIDE * SIDE);
            let at = |dx: f32| input[SIDE / 2 * SIDE + (SIDE as f32 / 2.0 + dx * CARD / size) as usize];
            assert_eq!(at(3.0), 255.0, "inside the square, card size {size}");
            assert_eq!(at(8.0), 0.0, "beside the square, card size {size}");
        }
    }

    #[test]
    fn nothing_outside_the_region_is_seen() {
        let v = View::new(&detection(50.0, 30.0, CARD), 0.0);
        let mut input = vec![];
        v.cut(&mut input, &picture(), [50, 0, 50, 60]);
        let middle = SIDE / 2 * SIDE + SIDE / 2;
        assert_eq!((input[middle - 2], input[middle + 2]), (PADDING, 255.0));
    }

    fn corner(card: &str, x: f32, confidence: f32) -> Corner {
        Corner { card: card.parse().unwrap(), x, y: 10.0, to_center: (30.0, 40.0), confidence }
    }

    #[test]
    fn the_views_vote_on_the_value_of_a_corner() {
        let views =
            vec![vec![corner("AC", 10.0, 1.0)], vec![corner("AS", 11.0, 1.0)], vec![corner("AC", 12.0, 0.7)], vec![]];
        let found = agree(views, 5.0);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].card, "AC".parse().unwrap());
        assert!((found[0].x - 11.0).abs() < 0.01);
        assert_eq!(found[0].to_center, (30.0, 40.0));
        assert!((found[0].confidence - 1.7 / 3.0).abs() < 0.01, "one view disagrees: {}", found[0].confidence);
    }

    #[test]
    fn what_few_views_see_is_not_there() {
        let views = vec![vec![corner("AC", 10.0, 1.0)], vec![], vec![], vec![]];
        assert!(agree(views, 5.0).is_empty());
    }

    #[test]
    fn two_corners_stay_two() {
        let views = vec![vec![corner("AC", 10.0, 1.0), corner("AC", 60.0, 1.0)]; 3];
        assert_eq!(agree(views, 5.0).len(), 2);
    }

    #[test]
    fn a_card_that_turns_out_to_lie_elsewhere_or_be_larger_needs_another_look() {
        let first = detection(100.0, 100.0, 200.0);
        assert!(same_view(&first, &detection(110.0, 100.0, 210.0)));
        assert!(!same_view(&first, &detection(140.0, 100.0, 200.0)));
        assert!(!same_view(&first, &detection(100.0, 100.0, 300.0)));
        assert!(!same_view(&first, &detection(100.0, 100.0, 130.0)));
    }

    #[test]
    fn a_spot_where_nothing_was_found_is_left_alone_for_a_while() {
        let mut dismissed = Dismissed::default();
        let spot = detection(100.0, 100.0, 200.0);
        dismissed.add(spot.clone(), 10.0);
        dismissed.forget_old(10.4);
        assert!(dismissed.contains(&detection(104.0, 100.0, 210.0)));
        assert!(!dismissed.contains(&detection(150.0, 100.0, 200.0)), "another place");
        assert!(!dismissed.contains(&Detection { card: "7C".parse().unwrap(), ..spot.clone() }), "another value");
        dismissed.forget_old(10.6);
        assert!(!dismissed.contains(&spot), "a card may have been laid there since");
    }
}
