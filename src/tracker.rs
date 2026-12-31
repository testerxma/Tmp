//! Follows physical cards over time.
//!
//! The rule everything here serves: one physical card on the table produces
//! exactly one `card_added`, whatever hands, blur or misreads happen meanwhile.
//! Whoever consumes the events can then count without checking.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::card::Card;

/// A card as the tracker sees it. Positions and sizes share one unit (pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct Sighting {
    pub card: Card,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub confidence: f32,
    /// Whether two different prints, the index and the pips, both show this value.
    pub proven: bool,
    /// Where its printed corners were read.
    pub corners: Vec<(f32, f32)>,
}

/// Times are in seconds, distances in card sizes.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrackerConfig {
    /// Frames a card must be read in before it is reported.
    pub confirm_hits: u32,
    /// Time a card must have been visible before it is reported.
    pub confirm_secs: f64,
    /// Time out of sight before a card is reported as removed.
    pub remove_secs: f64,
    /// How long a removed card is remembered, in case something was only covering it.
    pub return_secs: f64,
    /// Once no card has been visible for this long the table counts as cleared.
    pub clear_secs: f64,
    /// How sure the reading must be on average, from 0 to 1. Below it a card is only reported as unclear.
    pub sure: f32,
    /// A card that cannot be read for this long is reported as unclear.
    pub unclear_secs: f64,
    /// Farthest a card may be moved and still be recognised as the same one.
    pub max_move: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            confirm_hits: 3,
            confirm_secs: 0.3,
            remove_secs: 2.0,
            return_secs: 60.0,
            clear_secs: 4.0,
            sure: 0.95,
            unclear_secs: 1.5,
            max_move: 2.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Change {
    /// A new physical card. Happens once per card.
    CardAdded,
    /// A known card is lying somewhere else now.
    CardMoved,
    /// A known card has been out of sight for a while.
    CardRemoved,
    /// A removed card is visible again: it had only been covered. Not a new card.
    CardReturned,
    /// The value reported before was wrong. Same card, same id, new value.
    CardCorrected,
    /// Something is lying there but its value cannot be told. `card` is only the best guess.
    CardUnclear,
}

/// A card on the table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tracked {
    pub id: u64,
    pub card: Card,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub confidence: f32,
    /// The value reported before, if it had to be corrected.
    pub was: Option<Card>,
}

/// Fraction of frames a card must be read in before it is believed, or reported as unclear.
const MIN_HIT_RATE: f32 = 0.6;
const MIN_UNCLEAR_RATE: f32 = 0.3;
/// A reading nobody has reported yet is forgotten after this long out of sight.
const FORGET_SECS: f64 = 0.5;
/// Centres closer than this (in card sizes) count as the same spot.
const SAME_SPOT: f32 = 0.12;
/// The same for two readings of the same value in one frame.
const SAME_PLACE: f32 = 0.15;
/// Corners closer than this (in card sizes) are the same printed corner.
const SAME_CORNER: f32 = 0.06;
/// The same with a shaking camera, for two readings that are never visible together.
const NEAR_SPOT: f32 = 0.2;
const NEAR_CORNER: f32 = 0.12;
/// A card replacing a similar one at the same spot must last this many times longer to be believed.
const REPLACE_FACTOR: f64 = 2.5;
/// Of two readings that take turns at one spot, the believed one must be this much stronger.
const DOMINANCE: f32 = 4.0;
/// Weight of the newest frame in the running averages.
const NEWEST: f32 = 0.1;
/// Movement (in card sizes) that is worth reporting, and movement that counts as lying still.
const MOVED: f32 = 0.25;
const STILL: f32 = 0.05;
/// A card that moves more than this between two frames is too blurred to be believed. More than the others, that is:
/// if all of them move alike it is the camera that shakes.
const BLURRED: f32 = 0.15;
/// Farther than this no card slides from one frame to the next. The same value seen there is another card or a
/// misread, unless it stays there and the old place stays empty.
const STEP: f32 = 0.35;

/// A known card is read thoroughly once in so many frames.
const CHECK_AGAIN: u64 = 8;

/// One reading followed over time. A misread makes a second track at the same spot.
struct Track {
    /// To tell it from all others.
    key: u64,
    /// `id` is 0 until something about it has been reported. `confidence` is the average of the readings.
    state: Tracked,
    confirmed: bool,
    first_seen: f64,
    last_seen: f64,
    /// When it was last read on its way to another place.
    moving_at: f64,
    hits: u32,
    frames: u32,
    /// In how many of them two different prints showed this value.
    proofs: u32,
    /// Like the average confidence, but frames without a reading count as zero.
    strength: f32,
    /// In how many frames each other reading around here (by its key) was visible as well: two real cards.
    beside: HashMap<u64, u32>,
    /// Position last told to the consumer, and the corners read there.
    reported: ((f32, f32), Vec<(f32, f32)>),
    /// All corners read since the card was last moved.
    corners: Vec<(f32, f32)>,
}

impl Track {
    fn new(key: u64, time: f64, s: &Sighting) -> Self {
        Self {
            key,
            state: Tracked { id: 0, card: s.card, x: s.x, y: s.y, size: s.size, confidence: s.confidence, was: None },
            confirmed: false,
            first_seen: time,
            last_seen: time,
            moving_at: f64::NEG_INFINITY,
            hits: 1,
            frames: 0,
            proofs: s.proven as u32,
            strength: 0.0,
            beside: HashMap::new(),
            reported: ((s.x, s.y), s.corners.clone()),
            corners: s.corners.clone(),
        }
    }

    /// Takes in a new reading of this card. `blurred` if it was moving too fast.
    fn read_again(&mut self, time: f64, s: &Sighting, blurred: bool) {
        if let Some((dx, dy)) = self.shift(s) {
            self.state = Tracked { x: self.state.x + dx, y: self.state.y + dy, ..self.state };
            self.corners.iter_mut().for_each(|c| *c = (c.0 + dx, c.1 + dy));
        } else {
            self.state = Tracked { x: s.x, y: s.y, size: s.size, ..self.state };
            self.corners = s.corners.clone();
        }
        self.last_seen = time;
        self.hits += 1;
        self.proofs += s.proven as u32;
        self.state.confidence += (s.confidence - self.state.confidence) * NEWEST.max(1.0 / self.hits as f32);
        if !self.confirmed && blurred {
            // Start over: only what is read from a card at rest counts.
            (self.first_seen, self.hits, self.frames) = (time, 1, 0);
            self.beside.clear();
        }
    }

    fn distance(&self, x: f32, y: f32) -> f32 {
        (self.state.x - x).hypot(self.state.y - y) / self.state.size.max(1.0)
    }

    /// How far this card must have moved to give the reading `s`, in card sizes.
    fn moved_to(&self, s: &Sighting) -> f32 {
        let (dx, dy) = self.movement(s);
        dx.hypot(dy) / self.state.size.max(1.0)
    }

    /// The same in pixels to the right and down.
    fn movement(&self, s: &Sighting) -> (f32, f32) {
        self.shift(s).unwrap_or_else(|| self.way_to((s.x, s.y), &s.corners))
    }

    /// How far it is to a place given by a centre and corners. If there is only one corner the centre is a guess,
    /// but the corner is exact.
    fn way_to(&self, (x, y): (f32, f32), corners: &[(f32, f32)]) -> (f32, f32) {
        let length = |way: &(f32, f32)| way.0.hypot(way.1);
        let from_center = (x - self.state.x, y - self.state.y);
        let from_corners = self.corners.iter().flat_map(|a| corners.iter().map(move |b| (b.0 - a.0, b.1 - a.1)));
        let guessed = corners.len() < 2 || self.corners.len() < 2;
        let ways = from_corners.filter(|_| guessed).chain([from_center]);
        ways.min_by(|a, b| length(a).total_cmp(&length(b))).unwrap_or(from_center)
    }

    fn distance_to_reported(&self) -> f32 {
        let (dx, dy) = self.way_to(self.reported.0, &self.reported.1);
        dx.hypot(dy) / self.state.size.max(1.0)
    }

    /// Whether `s` is about as large as this card. If not, it is made up of corners of several cards.
    fn is_as_large(&self, s: &Sighting) -> bool {
        s.corners.len() < 2 || self.corners.len() < 2 || (0.75..1.33).contains(&(s.size / self.state.size.max(1.0)))
    }

    fn report_place(&mut self) {
        self.reported = ((self.state.x, self.state.y), self.corners.clone());
    }

    /// Between the two corners that are closest to each other, in card sizes.
    fn corner_distance(&self, others: &[(f32, f32)]) -> f32 {
        let pairs = self.corners.iter().flat_map(|a| others.iter().map(move |b| (a.0 - b.0).hypot(a.1 - b.1)));
        pairs.fold(f32::INFINITY, f32::min) / self.state.size.max(1.0)
    }

    /// If `s` shows only some of the known corners, how far these have shifted, in pixels. The camera is shaking a
    /// little, and the rest of the card is covered.
    fn shift(&self, s: &Sighting) -> Option<(f32, f32)> {
        if s.corners.len() >= self.corners.len() {
            return None;
        }
        let mut shift = (0.0, 0.0);
        for c in &s.corners {
            let gap = |known: &(f32, f32)| (c.0 - known.0).hypot(c.1 - known.1);
            let known = self.corners.iter().min_by(|a, b| gap(a).total_cmp(&gap(b)))?;
            if gap(known) >= NEAR_CORNER * self.state.size {
                return None;
            }
            let n = s.corners.len() as f32;
            shift = (shift.0 + (c.0 - known.0) / n, shift.1 + (c.1 - known.1) / n);
        }
        Some(shift)
    }

    fn shares_corner(&self, other: &Track) -> bool {
        self.corner_distance(&other.corners) < SAME_CORNER
    }

    fn is_near(&self, other: &Track) -> bool {
        self.distance(other.state.x, other.state.y) < NEAR_SPOT || self.corner_distance(&other.corners) < NEAR_CORNER
    }

    /// Whether one of the two values may be a misread of the other. Not if neither the rank nor the suit is the
    /// same, or if both values are proven.
    fn looks_like(&self, other: &Track) -> bool {
        let (a, b) = (self.state.card, other.state.card);
        (a.rank() == b.rank() || a.suit() == b.suit()) && (self.proofs < 2 || other.proofs < 2)
    }

    /// Whether both were visible at once in several frames.
    fn seen_with(&self, other: &Track) -> bool {
        self.beside.get(&other.key).is_some_and(|frames| *frames >= 2)
    }

    /// Whether `other` can be another reading of the same card. Two readings visible together
    /// are two cards, unless they come from the same printed corner.
    fn is_rival(&self, other: &Track) -> bool {
        let same_spot = self.distance(other.state.x, other.state.y) < SAME_SPOT;
        // A card that has been reported can be hidden by a new one that lies almost at the same place.
        let near = !self.confirmed && !other.confirmed && self.is_near(other);
        self.shares_corner(other) || (!self.seen_with(other) && (same_spot || near))
    }
}

/// What most of these movements have in common: that of the camera. Too few cards tell nothing about it.
fn common(movements: Vec<(f32, f32)>) -> (f32, f32) {
    if movements.len() < 3 {
        return (0.0, 0.0);
    }
    let median = |part: fn(&(f32, f32)) -> f32| {
        let mut parts: Vec<f32> = movements.iter().map(part).collect();
        parts.sort_by(f32::total_cmp);
        parts[parts.len() / 2]
    };
    (median(|m| m.0), median(|m| m.1))
}

pub struct Tracker {
    config: TrackerConfig,
    tracks: Vec<Track>,
    /// Removed cards that may only be covered, with the time they were last seen.
    covered: Vec<(f64, Tracked)>,
    last_card_seen: f64,
    next_id: u64,
    next_key: u64,
    /// Time of the last frame, and how many there were.
    now: f64,
    updates: u64,
}

impl Tracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: vec![],
            covered: vec![],
            last_card_seen: f64::NEG_INFINITY,
            next_id: 1,
            next_key: 0,
            now: f64::NEG_INFINITY,
            updates: 0,
        }
    }

    /// Feeds the cards read in the frame at `time` and returns what changed.
    pub fn update(&mut self, time: f64, seen: &[Sighting]) -> Vec<(Change, Tracked)> {
        let mut events = vec![];
        (self.now, self.updates) = (time, self.updates + 1);
        self.match_sightings(time, seen, &mut events);
        self.weigh(time);
        self.confirm(time, &mut events);
        self.expire(time, &mut events);
        events
    }

    /// Cards on the table right now, oldest first.
    pub fn cards(&self) -> Vec<Tracked> {
        let mut out: Vec<_> = self.tracks.iter().filter(|t| t.confirmed).map(|t| t.state).collect();
        out.sort_by_key(|t| t.id);
        out
    }

    /// Whether `s` is only one more reading of a card that has been reported, at the place where it lies, and
    /// a rough reading will do. Every few frames it will not: a similar card may have taken that place.
    pub fn knows(&self, s: &Sighting) -> bool {
        let known = |t: &&Track| t.confirmed && t.state.card == s.card && t.moved_to(s) < MOVED;
        self.tracks.iter().find(known).is_some_and(|t| {
            let was_hidden = t.last_seen < self.now;
            let doubted = self.tracks.iter().any(|o| !o.confirmed && t.is_near(o));
            !was_hidden && !doubted && !(self.updates + t.key).is_multiple_of(CHECK_AGAIN)
        })
    }

    /// Pairs each sighting with the nearest track of the same card, or starts a new track.
    fn match_sightings(&mut self, time: f64, seen: &[Sighting], events: &mut Vec<(Change, Tracked)>) {
        // A corner of a known card, but with a wrong idea of where the centre is.
        let known_corner = |s: &Sighting| self.tracks.iter().any(|t| t.state.card == s.card && t.shift(s).is_some());
        let known_corners: Vec<bool> = seen.iter().map(known_corner).collect();
        let mut pairs = vec![];
        let step = STEP.min(self.config.max_move);
        for (i, t) in self.tracks.iter().enumerate() {
            for (j, s) in seen.iter().enumerate() {
                let moved = t.moved_to(s);
                if t.state.card == s.card && moved <= step && t.is_as_large(s) {
                    pairs.push((moved, i, j));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut taken = vec![false; seen.len()];
        let mut matched = vec![false; self.tracks.len()];
        pairs.retain(|(_, i, j)| {
            let free = !taken[*j] && !matched[*i];
            if free {
                (taken[*j], matched[*i]) = (true, true);
            }
            free
        });
        let camera = common(pairs.iter().map(|(_, i, j)| self.tracks[*i].movement(&seen[*j])).collect());
        for (moved, i, j) in pairs {
            let t = &mut self.tracks[i];
            let (dx, dy) = t.movement(&seen[j]);
            let blurred = (dx - camera.0).hypot(dy - camera.1) > BLURRED * t.state.size;
            t.read_again(time, &seen[j], blurred);
            if t.confirmed && moved < STILL && t.distance_to_reported() > MOVED {
                t.report_place();
                events.push((Change::CardMoved, t.state));
            }
        }
        // Two cards with the same value cannot lie so close together and both be seen: it is the same one twice.
        let twins = |a: &Sighting, b: &Sighting| {
            a.card == b.card && (a.x - b.x).hypot(a.y - b.y) < SAME_PLACE * a.size.max(b.size)
        };
        let is_better = |j: usize, i: usize| (seen[j].corners.len(), i) > (seen[i].corners.len(), j);
        for (i, s) in seen.iter().enumerate().filter(|(i, _)| !taken[*i] && !known_corners[*i]) {
            if !(0..seen.len()).any(|j| j != i && twins(&seen[j], s) && (taken[j] || is_better(j, i))) {
                self.next_key += 1;
                self.tracks.push(Track::new(self.next_key, time, s));
            }
        }
    }

    /// Updates the averages, now that all readings of this frame are in.
    fn weigh(&mut self, time: f64) {
        for i in 0..self.tracks.len() {
            let t = &self.tracks[i];
            let seen = t.last_seen == time;
            let beside: Vec<u64> =
                self.others(i).filter(|o| seen && o.last_seen == time && t.is_near(o)).map(|o| o.key).collect();
            let t = &mut self.tracks[i];
            t.frames += 1;
            t.strength += (if seen { t.state.confidence } else { 0.0 } - t.strength) * NEWEST;
            beside.into_iter().for_each(|key| *t.beside.entry(key).or_default() += 1);
        }
    }

    fn others(&self, i: usize) -> impl Iterator<Item = &Track> {
        self.tracks.iter().enumerate().filter(move |(j, _)| *j != i).map(|(_, o)| o)
    }

    /// Reports new cards once they have been read steadily and beyond doubt.
    fn confirm(&mut self, time: f64, events: &mut Vec<(Change, Tracked)>) {
        for i in 0..self.tracks.len() {
            let t = &self.tracks[i];
            if t.confirmed || t.last_seen < time {
                continue;
            }
            let rivals: Vec<&Track> = self.others(i).filter(|o| t.is_rival(o)).collect();
            let below = rivals.iter().find(|o| o.confirmed);
            let covers = below.is_some_and(|b| b.last_seen < t.first_seen);
            let age = time - t.first_seen + 1e-6;

            let steady = t.hits >= self.config.confirm_hits && t.hits as f32 >= MIN_HIT_RATE * t.frames as f32;
            let dominant =
                rivals.iter().filter(|o| !(covers && o.confirmed)).all(|o| t.strength >= DOMINANCE * o.strength);
            let alike = below.filter(|b| t.looks_like(b));
            let needed = self.config.confirm_secs * if alike.is_some() { REPLACE_FACTOR } else { 1.0 };
            if steady && dominant && t.state.confidence >= self.config.sure && age >= needed {
                // Seen less often than the new value, the old one was the misread. Unless this card came here
                // from another place.
                let corrected = alike.filter(|b| b.hits <= t.hits && self.came_from(t).is_none()).map(|b| b.state);
                self.believe(i, corrected, events);
                continue;
            }

            let readings = t.hits + rivals.iter().map(|o| o.hits).sum::<u32>();
            // A corner that contradicts a card still readable elsewhere deserves a warning of its own.
            let explains = |o: &&Track| o.state.id != 0 && !(o.confirmed && t.seen_with(o));
            let reported = t.state.id != 0 || rivals.iter().any(explains);
            if !reported && age >= self.config.unclear_secs && readings as f32 >= MIN_UNCLEAR_RATE * t.frames as f32 {
                let id = self.new_id();
                let t = &mut self.tracks[i];
                t.state.id = id;
                events.push((Change::CardUnclear, t.state));
            }
        }
        // Readings that lost against a believed one.
        self.tracks.retain(|t| t.hits > 0);
    }

    /// The reported card that `t` may be after it was moved: the nearest one with this value that has not been
    /// seen at its own place since.
    fn came_from(&self, t: &Track) -> Option<usize> {
        let distance = |o: &Track| t.distance(o.state.x, o.state.y);
        let can_be = |o: &Track| {
            o.confirmed
                && o.state.card == t.state.card
                && o.last_seen < t.first_seen
                && distance(o) <= self.config.max_move
        };
        let from = self.tracks.iter().enumerate().filter(|(_, o)| can_be(o));
        from.min_by(|a, b| distance(a.1).total_cmp(&distance(b.1))).map(|(i, _)| i)
    }

    /// Reports track `i` as a card, and drops the other readings of it.
    fn believe(&mut self, i: usize, corrected: Option<Tracked>, events: &mut Vec<(Change, Tracked)>) {
        let mut id = self.tracks[i].state.id;
        for j in 0..self.tracks.len() {
            let rival = j != i && self.tracks[i].is_rival(&self.tracks[j]);
            let o = &mut self.tracks[j];
            if rival && (!o.confirmed || corrected.is_some()) {
                id = id.max(o.state.id);
                o.hits = 0; // dropped at the end of `confirm`
                o.last_seen = f64::NEG_INFINITY;
            }
        }
        let t = &self.tracks[i];
        let known = self.covered.iter().position(|(_, c)| c.card == t.state.card && t.distance(c.x, c.y) < MOVED);
        let from = self.came_from(t);
        let change = if let Some(wrong) = corrected {
            id = wrong.id;
            Change::CardCorrected
        } else if let Some(from) = from {
            if id != 0 {
                events.push((Change::CardRemoved, t.state)); // the unclear card reported here is this one
            }
            let old = &mut self.tracks[from];
            id = old.state.id;
            (old.hits, old.last_seen) = (0, f64::NEG_INFINITY);
            Change::CardMoved
        } else if let Some(k) = known {
            id = self.covered.swap_remove(k).1.id;
            Change::CardReturned
        } else {
            Change::CardAdded
        };
        if id == 0 {
            id = self.new_id();
        }
        let t = &mut self.tracks[i];
        t.confirmed = true;
        t.report_place();
        t.state = Tracked { id, was: corrected.map(|c| c.card), ..t.state };
        events.push((change, t.state));
    }

    fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }

    /// Drops what has been out of sight for too long.
    fn expire(&mut self, time: f64, events: &mut Vec<(Change, Tracked)>) {
        for i in 0..self.tracks.len() {
            // An unclear card stays reported for as long as anything can be read at its spot.
            let t = &self.tracks[i];
            if t.confirmed || t.state.id == 0 || t.last_seen == time {
                continue;
            }
            let takes_over = |o: &Track| !o.confirmed && o.state.id == 0 && o.last_seen == time && t.is_near(o);
            if let Some(heir) = self.tracks.iter().position(takes_over) {
                self.tracks[heir].state.id = self.tracks[i].state.id;
                self.tracks[i].state.id = 0;
            }
        }
        // A card that is read elsewhere now, but not steadily yet, is being moved.
        let moving: Vec<usize> =
            self.tracks.iter().filter(|t| !t.confirmed).filter_map(|t| self.came_from(t)).collect();
        moving.into_iter().for_each(|i| self.tracks[i].moving_at = time);
        let (config, covered) = (&self.config, &mut self.covered);
        self.tracks.retain(|t| {
            let unseen = time - t.last_seen.max(t.moving_at);
            if t.state.id == 0 {
                return unseen <= FORGET_SECS;
            }
            if unseen > config.remove_secs {
                events.push((Change::CardRemoved, t.state));
                if t.confirmed {
                    covered.push((t.last_seen, t.state));
                }
                return false;
            }
            true
        });
        for t in self.tracks.iter().filter(|t| t.confirmed) {
            self.last_card_seen = self.last_card_seen.max(t.last_seen);
        }
        // An empty table means a new round: the next cards are new even at old places.
        if time - self.last_card_seen > self.config.clear_secs {
            self.covered.clear();
        }
        self.covered.retain(|(last_seen, _)| time - last_seen <= self.config.return_secs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Change::*;

    const SIZE: f32 = 100.0;

    fn at(card: &str, x: f32, y: f32) -> Sighting {
        let corners = vec![(x - 30.0, y - 40.0), (x + 30.0, y + 40.0)];
        Sighting { card: card.parse().unwrap(), x, y, size: SIZE, confidence: 0.98, proven: false, corners }
    }

    /// Only the corner at `corner` is readable, and the centre is a rough estimate.
    fn one_corner(card: &str, corner: (f32, f32), x: f32, y: f32) -> Sighting {
        Sighting { corners: vec![corner], ..at(card, x, y) }
    }

    /// Plays frames at 10 fps and collects events as "added 7S #1".
    struct Table {
        tracker: Tracker,
        time: f64,
    }

    impl Table {
        fn new() -> Self {
            Self::with(TrackerConfig::default())
        }

        fn with(config: TrackerConfig) -> Self {
            Self { tracker: Tracker::new(config), time: 0.0 }
        }

        fn show(&mut self, secs: f64, seen: &[Sighting]) -> Vec<String> {
            let mut out = vec![];
            for _ in 0..(secs * 10.0).round() as usize {
                self.time += 0.1;
                for (change, t) in self.tracker.update(self.time, seen) {
                    let verb = match change {
                        CardAdded => "added",
                        CardMoved => "moved",
                        CardRemoved => "removed",
                        CardReturned => "returned",
                        CardCorrected => "corrected",
                        CardUnclear => "unclear",
                    };
                    out.push(format!("{verb} {} #{}", t.card, t.id));
                }
            }
            out
        }
    }

    #[test]
    fn a_card_is_added_once_however_long_it_stays() {
        let mut t = Table::new();
        assert_eq!(t.show(10.0, &[at("7S", 200.0, 200.0)]), ["added 7S #1"]);
    }

    #[test]
    fn a_misread_of_a_couple_of_frames_is_never_reported() {
        let mut t = Table::new();
        assert!(t.show(0.2, &[at("7S", 200.0, 200.0)]).is_empty());
        assert!(t.show(5.0, &[]).is_empty());
        assert!(t.tracker.cards().is_empty());
    }

    #[test]
    fn rare_scattered_misreads_do_not_add_up_to_a_card() {
        let mut t = Table::new();
        for _ in 0..20 {
            assert!(t.show(0.1, &[at("7S", 200.0, 200.0)]).is_empty());
            assert!(t.show(0.7, &[]).is_empty());
        }
    }

    #[test]
    fn a_card_read_as_two_different_values_in_turn_is_one_card() {
        // Flickers between 6 and 9 at the same spot, never both in one frame.
        let mut t = Table::new();
        let mut events = t.show(1.0, &[at("6S", 200.0, 200.0)]);
        for _ in 0..20 {
            events.extend(t.show(0.3, &[at("9S", 201.0, 200.0)]));
            events.extend(t.show(0.3, &[at("6S", 200.0, 200.0)]));
        }
        assert_eq!(events, ["added 6S #1"]);
    }

    #[test]
    fn a_hand_passing_over_a_card_changes_nothing() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert!(t.show(1.5, &[]).is_empty());
        assert!(t.show(1.0, &[at("7S", 200.0, 200.0)]).is_empty());
    }

    #[test]
    fn a_card_taken_away_is_removed_once() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert_eq!(t.show(10.0, &[]), ["removed 7S #1"]);
        assert!(t.tracker.cards().is_empty());
    }

    #[test]
    fn a_card_covered_for_long_returns_instead_of_being_added_again() {
        let mut t = Table::new();
        let other = || at("KD", 600.0, 200.0);
        t.show(1.0, &[at("7S", 200.0, 200.0), other()]);
        assert_eq!(t.show(5.0, &[other()]), ["removed 7S #1"]);
        assert_eq!(t.show(1.0, &[at("7S", 203.0, 200.0), other()]), ["returned 7S #1"]);
    }

    #[test]
    fn the_same_card_after_the_table_was_cleared_is_a_new_one() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        t.show(5.0, &[]);
        assert_eq!(t.show(1.0, &[at("7S", 200.0, 200.0)]), ["added 7S #2"]);
    }

    #[test]
    fn a_card_slid_across_the_table_keeps_its_id() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        let mut events = vec![];
        for i in 1..=10 {
            events.extend(t.show(0.1, &[at("7S", 200.0 + 30.0 * i as f32, 200.0)]));
        }
        events.extend(t.show(1.0, &[at("7S", 500.0, 200.0)]));
        assert_eq!(events, ["moved 7S #1"], "one report, once it lies still");
        assert_eq!(t.tracker.cards()[0].x, 500.0);
    }

    #[test]
    fn a_card_blurred_while_moving_keeps_its_id() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        t.show(0.5, &[]);
        assert_eq!(t.show(1.0, &[at("7S", 350.0, 200.0)]), ["moved 7S #1"]);
    }

    #[test]
    fn a_misread_elsewhere_does_not_lead_a_card_away() {
        // Another card nearby is taken for the seven now and then, but never for sure. Once this happens
        // just when the seven itself is missed.
        let other = || Sighting { confidence: 0.8, ..at("7S", 350.0, 200.0) };
        let mut t = Table::new();
        let mut events = t.show(1.0, &[at("7S", 200.0, 200.0)]);
        for _ in 0..5 {
            events.extend(t.show(0.1, &[other()]));
            events.extend(t.show(0.6, &[at("7S", 200.0, 200.0), other()]));
            events.extend(t.show(0.3, &[at("7S", 200.0, 200.0)]));
        }
        events.retain(|e| !e.starts_with("unclear"));
        assert_eq!(events, ["added 7S #1"]);
        assert_eq!(t.tracker.cards()[0].x, 200.0);
    }

    #[test]
    fn corners_of_other_cards_do_not_lead_a_card_away() {
        // The corner of a card and one of its neighbour are taken for one large card, and then the neighbour
        // is misread as this card.
        let mixed = Sighting { size: 200.0, corners: vec![(230.0, 240.0), (290.0, 160.0)], ..at("7S", 240.0, 190.0) };
        let neighbour = Sighting { confidence: 0.8, ..at("7S", 320.0, 200.0) };
        let mut t = Table::new();
        let mut events = t.show(1.0, &[at("7S", 200.0, 200.0)]);
        for _ in 0..5 {
            events.extend(t.show(0.1, std::slice::from_ref(&mixed)));
            events.extend(t.show(0.1, std::slice::from_ref(&neighbour)));
            events.extend(t.show(0.5, &[at("7S", 200.0, 200.0), neighbour.clone()]));
        }
        events.retain(|e| !e.starts_with("unclear"));
        assert_eq!(events, ["added 7S #1"]);
        assert_eq!(t.tracker.cards()[0].x, 200.0);
    }

    #[test]
    fn a_card_that_was_moved_quickly_keeps_its_id_and_its_old_place_is_free() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert_eq!(t.show(1.0, &[at("7S", 380.0, 200.0)]), ["moved 7S #1"]);
        assert_eq!(t.show(5.0, &[at("7S", 380.0, 200.0), at("KD", 200.0, 200.0)]), ["added KD #2"]);
    }

    #[test]
    fn a_card_that_is_carried_around_for_long_is_still_the_same() {
        // It is read on the way too, but every time somewhere else.
        let mut t = Table::new();
        let mut events = t.show(1.0, &[at("7S", 200.0, 200.0)]);
        for i in 0..30 {
            let (sin, cos) = (0.4 * i as f32).sin_cos();
            events.extend(t.show(0.1, &[at("7S", 200.0 + 150.0 * cos, 200.0 + 150.0 * sin)]));
        }
        events.extend(t.show(1.0, &[at("7S", 380.0, 200.0)]));
        assert_eq!(events, ["added 7S #1", "moved 7S #1"]);
    }

    #[test]
    fn a_bumped_camera_moves_all_cards() {
        // Each card appears where the one next to it was before, and the last one leaves the picture.
        let row = |x: f32| [at("7S", x, 200.0), at("KD", x + 120.0, 200.0), at("3H", x + 240.0, 200.0)];
        let mut t = Table::new();
        assert_eq!(t.show(0.5, &row(200.0)), ["added 7S #1", "added KD #2", "added 3H #3"]);
        let mut events = t.show(3.0, &row(320.0)[..2]);
        events.sort();
        assert_eq!(events, ["moved 7S #1", "moved KD #2", "removed 3H #3"]);
    }

    #[test]
    fn the_farthest_move_can_be_set() {
        let mut t = Table::with(TrackerConfig { max_move: 0.1, ..Default::default() });
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert_eq!(t.show(1.0, &[at("7S", 230.0, 200.0)]), ["added 7S #2"]);
    }

    #[test]
    fn a_similar_card_in_the_place_of_a_known_one_is_noticed() {
        // At first glance the new card looks like the old one. Only a thorough reading tells them apart.
        let (glance, thorough) = (at("5S", 200.0, 200.0), at("5C", 200.0, 200.0));
        let mut t = Table::new();
        assert_eq!(t.show(2.0, std::slice::from_ref(&glance)), ["added 5S #1"]);
        let mut events = vec![];
        for _ in 0..30 {
            let known = t.tracker.knows(&glance);
            events.extend(t.show(0.1, std::slice::from_ref(if known { &glance } else { &thorough })));
        }
        assert_eq!(events, ["added 5C #2", "removed 5S #1"]);
    }

    #[test]
    fn known_cards_are_seldom_read_thoroughly() {
        let card = at("5S", 200.0, 200.0);
        let mut t = Table::new();
        t.show(1.0, std::slice::from_ref(&card));
        let thorough = (0..100).filter(|_| {
            t.show(0.1, std::slice::from_ref(&card));
            !t.tracker.knows(&card)
        });
        let times = thorough.count();
        assert!((5..=25).contains(&times), "{times} of 100 frames");
        // It was out of sight for a moment: who knows what lies there now.
        t.show(0.1, &[]);
        assert!(!t.tracker.knows(&card));
    }

    #[test]
    fn a_corner_found_by_itself_is_not_another_card() {
        // Real readings of one card with a shaking camera. In two of the frames its second corner points to a
        // wrong centre, so that it looks like another card.
        type Reading = ((f32, f32), f32, &'static [(f32, f32)]);
        let frames: [&[Reading]; 14] = [
            &[((835.0, 80.0), 124.0, &[(799.0, 29.0), (870.0, 130.0)])],
            &[((841.0, 80.0), 124.0, &[(805.0, 29.0), (877.0, 131.0)])],
            &[((839.0, 73.0), 125.0, &[(803.0, 22.0), (875.0, 125.0)])],
            &[((868.0, 77.0), 139.0, &[(797.0, 32.0), (868.0, 133.0)])],
            &[((851.0, 64.0), 126.0, &[(801.0, 26.0)])],
            &[((850.0, 71.0), 129.0, &[(805.0, 25.0)])],
            &[((838.0, 77.0), 125.0, &[(803.0, 25.0), (874.0, 128.0)])],
            &[((856.0, 80.0), 141.0, &[(805.0, 32.0)]), ((903.0, 79.0), 123.0, &[(876.0, 134.0)])],
            &[((835.0, 74.0), 125.0, &[(799.0, 22.0), (870.0, 125.0)])],
            &[((835.0, 79.0), 124.0, &[(799.0, 28.0), (870.0, 130.0)])],
            &[((840.0, 80.0), 125.0, &[(804.0, 29.0), (877.0, 131.0)])],
            &[((838.0, 73.0), 125.0, &[(802.0, 22.0), (875.0, 124.0)])],
            &[((833.0, 82.0), 124.0, &[(797.0, 32.0), (869.0, 133.0)])],
            &[((836.0, 77.0), 125.0, &[(801.0, 26.0), (872.0, 128.0)])],
        ];
        let mut t = Table::new();
        let mut events = vec![];
        for readings in frames.iter().chain(&frames[7..]).chain(&frames[7..]) {
            let seen = readings.iter().map(|((x, y), size, corners)| Sighting {
                size: *size,
                corners: corners.to_vec(),
                ..at("10S", *x, *y)
            });
            events.extend(t.show(0.1, &seen.collect::<Vec<_>>()));
        }
        assert_eq!(events, ["added 10S #1"]);
    }

    #[test]
    fn a_shaking_camera_does_not_keep_cards_from_being_added() {
        // Held by hand: from frame to frame everything jumps, by up to a quarter of a card.
        let mut t = Table::new();
        let mut events = vec![];
        for (dx, dy) in [(0.0, 0.0), (20.0, 5.0), (3.0, -10.0), (-18.0, 4.0), (5.0, 12.0), (-9.0, -9.0), (12.0, 3.0)] {
            let seen = [("7S", 200.0), ("KD", 400.0), ("3H", 600.0)].map(|(card, x)| at(card, x + dx, 200.0 + dy));
            events.extend(t.show(0.1, &seen));
        }
        events.sort();
        assert_eq!(events, ["added 3H #3", "added 7S #1", "added KD #2"]);
    }

    #[test]
    fn a_slightly_shaking_camera_does_not_keep_a_single_card_from_being_added() {
        let mut t = Table::new();
        let mut events = vec![];
        for x in [200.0, 211.0, 199.0, 209.0, 198.0, 210.0, 200.0] {
            events.extend(t.show(0.1, &[at("7S", x, 200.0)]));
        }
        assert_eq!(events, ["added 7S #1"]);
    }

    #[test]
    fn a_card_dealt_onto_the_table_waits_until_it_rests_even_beside_others() {
        let mut t = Table::new();
        let others = [at("KD", 400.0, 200.0), at("3H", 600.0, 200.0)];
        t.show(1.0, &others);
        for i in 0..10 {
            let mut seen = others.to_vec();
            seen.push(at("7C", 200.0, 600.0 - 25.0 * i as f32));
            assert!(t.show(0.1, &seen).is_empty(), "blurred cards are misread");
        }
    }

    #[test]
    fn an_identical_card_laid_close_to_a_known_one_is_added() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert_eq!(t.show(1.0, &[at("7S", 200.0, 200.0), at("7S", 230.0, 200.0)]), ["added 7S #2"]);
    }

    #[test]
    fn cards_turned_over_onto_one_pile_twice_a_second_are_all_counted() {
        let mut t = Table::new();
        let mut events = vec![];
        for (i, card) in ["7S", "KD", "3H", "3C", "10D", "AS"].iter().enumerate() {
            let x = 200.0 + [0.0, 4.0, -3.0][i % 3];
            events.extend(t.show(0.5, &[Sighting { proven: *card != "KD", ..at(card, x, 200.0) }]));
        }
        events.retain(|e| !e.starts_with("removed")); // covered for too long
        assert_eq!(events, ["added 7S #1", "added KD #2", "added 3H #3", "added 3C #4", "added 10D #5", "added AS #6"]);
    }

    #[test]
    fn detector_jitter_is_not_movement() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        for i in 0..50 {
            assert!(t.show(0.1, &[at("7S", 200.0 + (i % 5) as f32, 200.0)]).is_empty());
        }
    }

    #[test]
    fn two_identical_cards_are_two_cards() {
        let mut t = Table::new();
        assert_eq!(t.show(1.0, &[at("7S", 200.0, 200.0)]), ["added 7S #1"]);
        assert_eq!(t.show(3.0, &[at("7S", 200.0, 200.0), at("7S", 240.0, 200.0)]), ["added 7S #2"]);
        assert_eq!(t.tracker.cards().len(), 2);
    }

    #[test]
    fn the_same_value_read_twice_at_one_place_is_one_card() {
        // A pip next to the index is taken for another index of the same card.
        let pip = || one_corner("8C", (216.0, 237.0), 197.0, 187.0);
        let mut t = Table::new();
        assert_eq!(t.show(1.0, &[at("8C", 200.0, 200.0)]), ["added 8C #1"]);
        assert!(t.show(3.0, &[at("8C", 200.0, 200.0), pip()]).is_empty());
        assert!(t.show(3.0, &[pip(), at("8C", 200.0, 200.0)]).is_empty(), "in any order");
        let mut t = Table::new();
        assert_eq!(t.show(3.0, &[pip(), at("8C", 200.0, 200.0)]), ["added 8C #1"], "from the start");
    }

    #[test]
    fn a_card_laid_over_another_is_new_even_at_the_same_centre() {
        // Sideways on top: both stay readable.
        let mut t = Table::new();
        t.show(1.0, &[at("6S", 200.0, 200.0)]);
        let sideways = Sighting { corners: vec![(240.0, 170.0), (160.0, 230.0)], ..at("9S", 200.0, 201.0) };
        assert_eq!(t.show(1.0, &[at("6S", 200.0, 200.0), sideways]), ["added 9S #2"]);
    }

    #[test]
    fn a_card_that_hides_the_one_below_is_still_added() {
        let mut t = Table::new();
        t.show(1.0, &[at("6S", 200.0, 200.0)]);
        assert_eq!(t.show(1.0, &[at("9S", 201.0, 200.0)]), ["added 9S #2"]);
    }

    #[test]
    fn a_reported_card_needs_no_closer_look_until_something_changes() {
        let mut t = Table::new();
        assert!(!t.tracker.knows(&at("6S", 200.0, 200.0)));
        t.show(1.0, &[at("6S", 200.0, 200.0)]);
        assert!(t.tracker.knows(&at("6S", 202.0, 200.0)));
        assert!(!t.tracker.knows(&at("6C", 200.0, 200.0)), "another value");
        assert!(!t.tracker.knows(&at("6S", 240.0, 200.0)), "another place");
    }

    #[test]
    fn a_card_that_is_only_unclear_still_needs_a_closer_look() {
        let mut t = Table::new();
        t.show(10.0, &[doubtful("7S", 200.0, 200.0)]);
        assert!(!t.tracker.knows(&doubtful("7S", 200.0, 200.0)));
    }

    fn doubtful(card: &str, x: f32, y: f32) -> Sighting {
        Sighting { confidence: 0.5, ..at(card, x, y) }
    }

    #[test]
    fn a_doubtful_reading_is_unclear_and_never_a_card() {
        let mut t = Table::new();
        assert_eq!(t.show(10.0, &[doubtful("7S", 200.0, 200.0)]), ["unclear 7S #1"]);
        assert!(t.tracker.cards().is_empty(), "an unclear card is not listed on the table");
    }

    #[test]
    fn an_unclear_card_is_added_under_its_number_once_it_can_be_read() {
        let mut t = Table::new();
        t.show(2.0, &[doubtful("7S", 200.0, 200.0)]);
        assert_eq!(t.show(8.0, &[at("7S", 200.0, 200.0)]), ["added 7S #1"]);
        assert_eq!(t.show(1.0, &[at("7S", 200.0, 200.0), at("KD", 600.0, 200.0)]), ["added KD #2"]);
    }

    #[test]
    fn two_readings_that_keep_taking_turns_are_unclear() {
        let mut t = Table::new();
        let mut events = vec![];
        for _ in 0..40 {
            events.extend(t.show(0.1, &[at("6S", 200.0, 200.0)]));
            events.extend(t.show(0.1, &[at("9S", 201.0, 200.0)]));
        }
        assert_eq!(events.len(), 1, "{events:?}");
        assert!(events[0].starts_with("unclear") && events[0].ends_with("#1"), "{events:?}");
        assert_eq!(t.show(8.0, &[at("6S", 200.0, 200.0)]), ["added 6S #1"], "settled at last");
    }

    #[test]
    fn a_covered_card_that_a_shaky_camera_reads_in_two_ways_is_unclear() {
        // Real readings of a jack of which only one corner can be seen: value, centre, size, confidence, corner.
        #[rustfmt::skip]
        let seen = [
            ("JD", 749, 544, 181, 0.52, (830, 584)), ("JD", 745, 542, 190, 0.83, (826, 591)), ("JD", 764, 536, 174, 0.95, (834, 588)),
            ("QD", 755, 542, 180, 0.52, (833, 585)), ("JD", 749, 549, 179, 0.94, (829, 591)), ("JD", 761, 543, 162, 0.80, (830, 586)),
            ("JD", 757, 542, 179, 0.95, (832, 590)), ("JD", 763, 534, 167, 0.79, (830, 585)), ("JD", 752, 548, 174, 0.79, (829, 589)),
            ("JD", 758, 554, 170, 0.65, (835, 589)), ("JD", 761, 533, 177, 0.81, (833, 585)), ("QD", 747, 553, 176, 0.83, (827, 591)),
            ("JD", 767, 547, 153, 0.60, (832, 588)), ("QD", 754, 547, 176, 0.95, (834, 584)), ("JD", 770, 544, 159, 0.65, (832, 594)),
            ("QD", 746, 547, 175, 0.99, (826, 584)), ("JD", 760, 543, 170, 0.87, (833, 587)), ("JD", 765, 541, 174, 0.57, (835, 593)),
            ("JD", 755, 537, 175, 0.98, (829, 583)), ("JD", 758, 544, 169, 0.56, (829, 590)), ("JD", 766, 550, 159, 0.59, (835, 590)),
            ("JD", 754, 535, 184, 0.68, (832, 583)), ("QD", 748, 557, 171, 0.84, (826, 590)), ("QD", 759, 553, 161, 0.64, (831, 588)),
        ];
        let mut t = Table::new();
        let mut events = vec![];
        for (card, x, y, size, confidence, corner) in seen {
            let one = one_corner(card, (corner.0 as f32, corner.1 as f32), x as f32, y as f32);
            events.extend(t.show(0.1, &[Sighting { size: size as f32, confidence, ..one }]));
        }
        assert_eq!(events, ["unclear JD #1"]);
    }

    #[test]
    fn a_misread_now_and_then_adds_nothing_to_a_hand_of_cards() {
        // Three cards that cover each other up to the corner. The one in the middle is sometimes taken for a heart.
        let hand = |middle: &str| {
            let first = one_corner("5H", (170.0, 160.0), 200.0, 200.0);
            [first, one_corner(middle, (185.0, 163.0), 215.0, 203.0), at("9C", 230.0, 206.0)]
        };
        let mut t = Table::new();
        let mut events = vec![];
        for _ in 0..12 {
            events.extend(t.show(0.4, &hand("7D")));
            events.extend(t.show(0.1, &hand("7H")));
        }
        assert_eq!(events, ["added 5H #1", "added 7D #2", "added 9C #3"]);
    }

    #[test]
    fn a_card_is_at_rest_if_its_corner_is_however_rough_the_guess_of_its_centre() {
        let mut t = Table::new();
        let mut events = vec![];
        for i in 0..15 {
            let guess = [-14.0, 9.0, 3.0, -8.0, 15.0][i % 5];
            events.extend(t.show(0.1, &[one_corner("7S", (170.0, 160.0), 200.0 + guess, 200.0 - guess)]));
        }
        assert_eq!(events, ["added 7S #1"]);
    }

    #[test]
    fn a_wrong_first_reading_is_corrected_not_counted_twice() {
        let mut t = Table::new();
        assert_eq!(t.show(0.5, &[at("9S", 200.0, 200.0)]), ["added 9S #1"]);
        assert_eq!(t.show(5.0, &[at("6S", 201.0, 200.0)]), ["corrected 6S #1"]);
        let cards = t.tracker.cards();
        assert_eq!(cards.len(), 1);
        assert_eq!((cards[0].card.to_string(), cards[0].was.unwrap().to_string()), ("6S".into(), "9S".into()));
    }

    #[test]
    fn a_wrong_first_reading_that_comes_back_now_and_then_is_corrected_too() {
        let mut t = Table::new();
        let mut events = t.show(0.5, &[at("9S", 200.0, 200.0)]);
        for _ in 0..8 {
            events.extend(t.show(0.9, &[at("6S", 200.0, 200.0)]));
            events.extend(t.show(0.1, &[at("9S", 200.0, 200.0)]));
        }
        assert_eq!(events, ["added 9S #1", "corrected 6S #1"]);
    }

    #[test]
    fn an_unclear_card_taken_away_is_removed() {
        let mut t = Table::new();
        t.show(2.0, &[doubtful("7S", 200.0, 200.0)]);
        assert_eq!(t.show(6.0, &[]), ["removed 7S #1"]);
    }

    #[test]
    fn a_card_is_not_reported_while_it_moves() {
        let mut t = Table::new();
        for i in 0..15 {
            assert!(t.show(0.1, &[at("7C", 200.0 + 20.0 * i as f32, 200.0)]).is_empty(), "blurred cards are misread");
        }
        assert_eq!(t.show(1.0, &[at("7S", 500.0, 200.0)]), ["added 7S #1"]);
    }

    #[test]
    fn a_half_covered_card_has_not_moved() {
        let mut t = Table::new();
        t.show(1.0, &[at("7S", 200.0, 200.0)]);
        assert!(t.show(5.0, &[one_corner("7S", (171.0, 160.0), 165.0, 175.0)]).is_empty());
        assert_eq!(t.tracker.cards()[0].x, 201.0, "the better known centre is kept, and follows the corner");
    }

    #[test]
    fn a_known_corner_read_differently_is_not_a_second_card() {
        // Part of the lower right corner is covered and now looks like another suit.
        let mut t = Table::new();
        t.show(1.0, &[at("5D", 200.0, 200.0)]);
        let events = t.show(
            6.0,
            &[one_corner("5D", (170.0, 160.0), 200.0, 200.0), one_corner("5H", (230.0, 240.0), 180.0, 215.0)],
        );
        assert!(events.iter().all(|e| e.starts_with("unclear")), "{events:?}");
        assert_eq!(t.tracker.cards().len(), 1);
    }

    #[test]
    fn the_reported_confidence_is_an_average() {
        let mut t = Tracker::new(TrackerConfig::default());
        for i in 0..20 {
            t.update(i as f64 / 10.0, &[at("7S", 200.0, 200.0)]);
        }
        t.update(2.0, &[doubtful("7S", 200.0, 200.0)]);
        assert!(t.cards()[0].confidence > 0.8, "{:?}", t.cards());
    }

    #[test]
    fn works_at_three_frames_per_second() {
        let mut t = Tracker::new(TrackerConfig::default());
        let mut added = 0;
        for i in 0..12 {
            added += t.update(i as f64 / 3.0, &[at("7S", 200.0, 200.0)]).len();
        }
        assert_eq!(added, 1);
    }
}
