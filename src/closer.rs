//! A second, closer look at a card.
//!
//! In the whole picture a card may be small, large or lying at any angle, and the network
//! misreads some of those. So the surroundings of a card are cut out, brought to the size the
//! network reads best and turned several ways. What most of these views agree on is hardly ever wrong.

use crate::decode::{Corner, Detection};
use crate::reading::Reading;
use crate::view::View;

/// Side of a view, in pixels.
pub const SIDE: usize = 416;
/// Size of the card in a view, measured like [`Detection::size`]. What the network reads best.
const CARD: f32 = 320.0;
/// How far from the centre of its card a corner may be for a view to show all of it, in card sizes.
const REACH: f32 = 0.62;
/// Two views show the same corner if it is this close, in card sizes.
pub const SAME_CORNER: f32 = 0.1;
/// How many of the views must show a corner for it to be there.
const MIN_VIEWS: f32 = 0.5;

/// How long a spot where nothing was found is left alone.
const DISMISS_SECS: f64 = 0.5;
/// How long a card may have to wait for its turn.
const WAIT_SECS: f64 = 5.0;
/// After this many looks at a card that is still not read for certain there is a pause before the next one.
const TRIES: u32 = 15;
const REST_SECS: f64 = 0.5;

/// The surroundings of `card`, turned by `angle` degrees.
pub fn view(card: &Detection, angle: f32) -> View {
    let scale = card.size.max(1.0) / CARD;
    let (sin, cos) = angle.to_radians().sin_cos();
    View { center: (card.x, card.y), right: (scale * cos, scale * sin), width: SIDE, height: SIDE }
}

pub fn corner_to_frame(view: &View, c: Corner) -> Corner {
    let ((x, y), to_center) = (view.to_frame((c.x, c.y)), view.vector_to_frame(c.to_center));
    Corner { x, y, to_center, ..c }
}

/// Whether the views of `card` show the index at `(x, y)` whole.
pub fn covers(card: &Detection, (x, y): (f32, f32)) -> bool {
    (x - card.x).hypot(y - card.y) < REACH * card.size
}

/// Whether the views of `a` are as good as views of `b`.
pub fn same_view(a: &Detection, b: &Detection) -> bool {
    (a.x - b.x).hypot(a.y - b.y) < 0.1 * a.size && (0.8..1.25).contains(&(b.size / a.size))
}

/// The spots that were looked at lately.
#[derive(Default)]
pub struct Memory(Vec<Look>);

struct Look {
    spot: Detection,
    time: f64,
    /// Whether there was a card.
    found: bool,
    /// How often this card has been looked at here.
    times: u32,
}

impl Look {
    /// Whether this was a look at `d`: the same value at the same place.
    fn shows(&self, d: &Detection) -> bool {
        self.spot.card == d.card && same_view(&self.spot, d)
    }
}

impl Memory {
    pub fn add(&mut self, spot: Detection, time: f64, found: bool) {
        let times = 1 + self.before(&spot).map_or(0, |l| l.times);
        self.0.retain(|l| !l.shows(&spot));
        self.0.push(Look { spot, time, found, times });
    }

    fn before(&self, d: &Detection) -> Option<&Look> {
        self.0.iter().find(|l| l.shows(d))
    }

    /// Whether this looked like a card before, but not from close by. Artwork does that,
    /// in every frame, and need not be looked at each time.
    pub fn is_nothing(&self, d: &Detection) -> bool {
        self.before(d).is_some_and(|l| !l.found)
    }

    /// The cards to look at if there is only time for `most` of them: first those that had to wait longest.
    /// Those that could not be read in many tries get a rest in between.
    pub fn choose(&self, cards: &[Detection], most: usize, now: f64) -> Vec<Detection> {
        let last_look = |d: &Detection| {
            self.0.iter().filter(|l| same_view(&l.spot, d)).map(|l| l.time).fold(f64::NEG_INFINITY, f64::max)
        };
        let rests = |d: &&Detection| self.before(d).is_some_and(|l| l.times >= TRIES && now - l.time < REST_SECS);
        let mut waiting: Vec<_> = cards.iter().filter(|d| !rests(d)).map(|d| (last_look(d), d)).collect();
        waiting.sort_by(|a, b| a.0.total_cmp(&b.0));
        waiting.into_iter().take(most).map(|(_, d)| d.clone()).collect()
    }

    pub fn forget_old(&mut self, now: f64) {
        self.0.retain(|l| now - l.time < if l.found { WAIT_SECS } else { DISMISS_SECS });
    }
}

/// `corners`, of which `cards` were made up, after a look at the `chosen` ones. What was `found` replaces what was
/// there before, except for the corners of other cards, and those an earlier look has shown.
pub fn replace(corners: Vec<Corner>, cards: &[Detection], chosen: &[Detection], found: Vec<Corner>) -> Vec<Corner> {
    let stays = |c: &Corner| {
        let at = (c.x, c.y);
        let of_another = cards.iter().any(|d| d.corners.contains(&at) && !chosen.contains(d));
        let is_same = |o: &Corner| (o.x - c.x).hypot(o.y - c.y) < SAME_CORNER * c.size();
        of_another || !chosen.iter().any(|d| covers(d, at)) || (c.seen_closely && !found.iter().any(is_same))
    };
    let mut left: Vec<_> = corners.into_iter().filter(stays).collect();
    left.extend(found);
    left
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
    let reading = Reading::mean(&readings.iter().map(|c| (c.reading, 1.0)).collect::<Vec<_>>());
    let to_center = (mean(|c| c.to_center.0), mean(|c| c.to_center.1));
    Corner { seen_closely: true, ..Corner::new(reading, (mean(|c| c.x), mean(|c| c.y)), to_center) }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use super::*;

    fn detection(x: f32, y: f32, size: f32) -> Detection {
        Detection::new(Reading::of("7S".parse().unwrap(), 0.5), (x, y), size, vec![])
    }

    #[test]
    fn a_view_shows_the_card_in_its_middle_at_the_best_size() {
        let close = |a: (f32, f32), b: (f32, f32)| (a.0 - b.0).hypot(a.1 - b.1) < 0.01;
        let v = view(&detection(300.0, 200.0, 160.0), 90.0);
        let middle = SIDE as f32 / 2.0;
        assert!(close(v.to_frame((middle, middle)), (300.0, 200.0)));
        // Half the size of the card is 80 pixels in the picture. Turned by a quarter.
        let edge = v.to_frame((middle + CARD / 2.0, middle));
        assert!(close(edge, (300.0, 280.0)), "{edge:?}");
        let mut c = corner("7S", middle, 1.0);
        (c.y, c.to_center) = (middle, (CARD, 0.0));
        let c = corner_to_frame(&v, c);
        assert!(close((c.x, c.y), (300.0, 200.0)) && close(c.to_center, (0.0, 160.0)), "{c:?}");
    }

    fn corner(card: &str, x: f32, confidence: f32) -> Corner {
        Corner::new(Reading::of(card.parse().unwrap(), confidence), (x, 10.0), (30.0, 40.0))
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
        assert!((found[0].confidence - 1.7 / 3.0).abs() < 0.03, "one view disagrees: {}", found[0].confidence);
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
        let mut memory = Memory::default();
        let spot = detection(100.0, 100.0, 200.0);
        memory.add(spot.clone(), 10.0, false);
        memory.forget_old(10.4);
        assert!(memory.is_nothing(&detection(104.0, 100.0, 210.0)));
        assert!(!memory.is_nothing(&detection(150.0, 100.0, 200.0)), "another place");
        let other = spot.clone().read_as(Reading::of("7C".parse().unwrap(), 0.5));
        assert!(!memory.is_nothing(&other), "another value");
        memory.forget_old(10.6);
        assert!(!memory.is_nothing(&spot), "a card may have been laid there since");
    }

    #[test]
    fn cards_take_turns_when_there_are_too_many_to_look_at() {
        let mut memory = Memory::default();
        let cards = [0.0, 300.0, 600.0].map(|x| detection(x, 100.0, 200.0));
        memory.add(cards[0].clone(), 1.0, true);
        memory.add(cards[1].clone(), 1.1, true);
        let x = |chosen: Vec<Detection>| chosen.iter().map(|d| d.x).collect::<Vec<_>>();
        assert_eq!(x(memory.choose(&cards, 2, 1.2)), [600.0, 0.0], "the new one, then the one seen longest ago");
        memory.add(cards[2].clone(), 1.2, true);
        memory.add(detection(4.0, 100.0, 204.0), 1.2, true);
        assert_eq!(x(memory.choose(&cards, 1, 1.3)), [300.0]);
        assert_eq!(memory.choose(&cards, 9, 1.3).len(), 3);
        assert!(!memory.is_nothing(&cards[0]), "there was a card");
    }

    #[test]
    fn a_card_that_cannot_be_read_is_looked_at_less_often_after_a_while() {
        let mut memory = Memory::default();
        let card = detection(100.0, 100.0, 200.0);
        let (mut looks, mut time) = (vec![], 0.0);
        while time < 6.0 {
            memory.forget_old(time);
            if !memory.choose(std::slice::from_ref(&card), 4, time).is_empty() {
                memory.add(card.clone(), time, true);
                looks.push(time);
            }
            time += 0.1;
        }
        let within = |from: f64, to: f64| looks.iter().filter(|t| (from..to).contains(*t)).count();
        assert!(within(0.0, 1.0) >= 9, "at first in every frame: {looks:?}");
        assert!((1..=3).contains(&within(4.0, 5.0)), "later now and then: {looks:?}");
        let another = card.read_as(Reading::of("KD".parse().unwrap(), 0.5));
        assert_eq!(memory.choose(&[another], 4, time).len(), 1, "a card laid on top is looked at at once");
    }

    #[test]
    fn what_a_look_finds_replaces_what_was_there_before() {
        let card = |corners: &[&Corner]| Detection {
            corners: corners.iter().map(|c| (c.x, c.y)).collect(),
            ..detection(50.0, 50.0, 200.0)
        };
        let (rough, again) = (corner("7S", 40.0, 0.5), corner("AS", 42.0, 0.9));
        let looked_at = card(&[&rough]);
        let looks = |corners: &[Corner], found: &[Corner]| {
            replace(corners.to_vec(), from_ref(&looked_at), from_ref(&looked_at), found.to_vec())
        };
        assert_eq!(looks(from_ref(&rough), from_ref(&again)), *from_ref(&again));
        assert_eq!(looks(from_ref(&rough), &[]), [], "not a card, seen from close by");
        let elsewhere = corner("KD", 900.0, 0.5);
        assert_eq!(looks(&[rough.clone(), elsewhere.clone()], &[]), [elsewhere]);
        // The view of the card shows part of another one, which was not looked at.
        let other = corner("2C", 90.0, 0.5);
        let cards = [looked_at.clone(), card(&[&other])];
        let left = replace(vec![rough, other.clone()], &cards, &cards[..1], vec![again.clone()]);
        assert_eq!(left, [other, again]);
    }

    #[test]
    fn a_corner_that_one_look_has_shown_is_not_lost_in_the_next() {
        let shown = agree(vec![vec![corner("JH", 40.0, 0.9)]], 5.0).remove(0);
        let card = Detection { corners: vec![(shown.x, shown.y)], ..detection(50.0, 50.0, 200.0) };
        let cards = [card];
        assert_eq!(replace(vec![shown.clone()], &cards, &cards, vec![]), *from_ref(&shown));
        let again = corner("JH", 42.0, 0.95);
        assert_eq!(replace(vec![shown], &cards, &cards, vec![again.clone()]), [again]);
    }
}
