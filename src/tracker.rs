//! Follows physical cards over time.
//!
//! The rule everything here serves: one physical card on the table produces
//! exactly one `card_added`, whatever hands, blur or misreads happen meanwhile.
//! Whoever consumes the events can then count without checking.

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
            sure: 0.9,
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
/// Corners closer than this (in card sizes) are the same printed corner.
const SAME_CORNER: f32 = 0.06;
/// A card replacing another at the same spot must last this many times longer to be believed.
const REPLACE_FACTOR: f64 = 2.5;
/// Of two readings that take turns at one spot, the believed one must be this much stronger.
const DOMINANCE: f32 = 4.0;
/// Weight of the newest frame in the running averages.
const NEWEST: f32 = 0.1;
/// Movement (in card sizes) that is worth reporting, and movement that counts as lying still.
const MOVED: f32 = 0.25;
const STILL: f32 = 0.05;
/// A card that moves more than this between two frames is too blurred to be believed.
const BLURRED: f32 = 0.08;

/// One reading followed over time. A misread makes a second track at the same spot.
struct Track {
    /// `id` is 0 until something about it has been reported. `confidence` is the average of the readings.
    state: Tracked,
    confirmed: bool,
    first_seen: f64,
    last_seen: f64,
    hits: u32,
    frames: u32,
    /// Like the average confidence, but frames without a reading count as zero.
    strength: f32,
    /// Frames in which another reading at the same spot was visible as well: two real cards.
    seen_beside: u32,
    /// Position last told to the consumer.
    reported: (f32, f32),
    /// All corners read since the card was last moved.
    corners: Vec<(f32, f32)>,
}

impl Track {
    fn new(time: f64, s: &Sighting) -> Self {
        Self {
            state: Tracked { id: 0, card: s.card, x: s.x, y: s.y, size: s.size, confidence: s.confidence, was: None },
            confirmed: false,
            first_seen: time,
            last_seen: time,
            hits: 1,
            frames: 0,
            strength: 0.0,
            seen_beside: 0,
            reported: (s.x, s.y),
            corners: s.corners.clone(),
        }
    }

    /// Takes in a new reading of this card, which has moved by `moved` card sizes.
    fn read_again(&mut self, time: f64, s: &Sighting, moved: f32) {
        if !self.partly_covered(s) {
            self.state = Tracked { x: s.x, y: s.y, size: s.size, ..self.state };
            self.corners = s.corners.clone();
        }
        self.last_seen = time;
        self.hits += 1;
        self.state.confidence += (s.confidence - self.state.confidence) * NEWEST.max(1.0 / self.hits as f32);
        if !self.confirmed && moved > BLURRED {
            // Start over: only what is read from a card at rest counts.
            (self.first_seen, self.hits, self.frames, self.seen_beside) = (time, 1, 0, 0);
        }
    }

    fn distance(&self, x: f32, y: f32) -> f32 {
        (self.state.x - x).hypot(self.state.y - y) / self.state.size.max(1.0)
    }

    /// How far this card must have moved to give the reading `s`.
    fn moved_to(&self, s: &Sighting) -> f32 {
        if self.partly_covered(s) { 0.0 } else { self.distance(s.x, s.y) }
    }

    fn has_corner(&self, (x, y): (f32, f32)) -> bool {
        self.corners.iter().any(|c| (c.0 - x).hypot(c.1 - y) < SAME_CORNER * self.state.size)
    }

    /// True if part of the known corners is all that is visible: the card lies where it was.
    fn partly_covered(&self, s: &Sighting) -> bool {
        s.corners.len() < self.corners.len() && s.corners.iter().all(|c| self.has_corner(*c))
    }

    fn shares_corner(&self, other: &Track) -> bool {
        other.corners.iter().any(|c| self.has_corner(*c))
    }

    fn same_spot(&self, other: &Track) -> bool {
        self.distance(other.state.x, other.state.y) < SAME_SPOT || self.shares_corner(other)
    }

    /// Whether `other` can be another reading of the same card. Two readings visible together
    /// are two cards, unless they come from the same printed corner.
    fn is_rival(&self, other: &Track) -> bool {
        self.shares_corner(other) || (self.seen_beside < 2 && self.same_spot(other))
    }
}

pub struct Tracker {
    config: TrackerConfig,
    tracks: Vec<Track>,
    /// Removed cards that may only be covered, with the time they were last seen.
    covered: Vec<(f64, Tracked)>,
    last_card_seen: f64,
    next_id: u64,
}

impl Tracker {
    pub fn new(config: TrackerConfig) -> Self {
        Self { config, tracks: vec![], covered: vec![], last_card_seen: f64::NEG_INFINITY, next_id: 1 }
    }

    /// Feeds the cards read in the frame at `time` and returns what changed.
    pub fn update(&mut self, time: f64, seen: &[Sighting]) -> Vec<(Change, Tracked)> {
        let mut events = vec![];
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

    /// Whether `s` is only one more reading of a card that has been reported, at the place where it lies.
    pub fn knows(&self, s: &Sighting) -> bool {
        self.tracks.iter().any(|t| t.confirmed && t.state.card == s.card && t.moved_to(s) < MOVED)
    }

    /// Pairs each sighting with the nearest track of the same card, or starts a new track.
    fn match_sightings(&mut self, time: f64, seen: &[Sighting], events: &mut Vec<(Change, Tracked)>) {
        let mut pairs = vec![];
        for (i, t) in self.tracks.iter().enumerate() {
            for (j, s) in seen.iter().enumerate() {
                let moved = t.moved_to(s);
                if t.state.card == s.card && moved <= self.config.max_move {
                    pairs.push((moved, i, j));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut taken = vec![false; seen.len()];
        let mut matched = vec![false; self.tracks.len()];
        for (moved, i, j) in pairs {
            if taken[j] || matched[i] {
                continue;
            }
            (taken[j], matched[i]) = (true, true);
            let t = &mut self.tracks[i];
            t.read_again(time, &seen[j], moved);
            if t.confirmed && moved < STILL && t.distance(t.reported.0, t.reported.1) > MOVED {
                t.reported = (t.state.x, t.state.y);
                events.push((Change::CardMoved, t.state));
            }
        }
        let new = seen.iter().zip(taken).filter(|(_, taken)| !taken);
        self.tracks.extend(new.map(|(s, _)| Track::new(time, s)));
    }

    /// Updates the averages, now that all readings of this frame are in.
    fn weigh(&mut self, time: f64) {
        for i in 0..self.tracks.len() {
            let beside = self.others(i).any(|o| o.last_seen == time && o.same_spot(&self.tracks[i]));
            let t = &mut self.tracks[i];
            let seen = t.last_seen == time;
            t.frames += 1;
            t.strength += (if seen { t.state.confidence } else { 0.0 } - t.strength) * NEWEST;
            t.seen_beside += u32::from(seen && beside);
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
            let needed = self.config.confirm_secs * if below.is_some() { REPLACE_FACTOR } else { 1.0 };
            if steady && dominant && t.state.confidence >= self.config.sure && age >= needed {
                // Seen less often than the new value, the old one was the misread.
                let corrected = below.filter(|b| b.hits <= t.hits).map(|b| b.state);
                self.believe(i, corrected, events);
                continue;
            }

            let readings = t.hits + rivals.iter().map(|o| o.hits).sum::<u32>();
            // A corner that contradicts a card still readable elsewhere deserves a warning of its own.
            let explains = |o: &&Track| o.state.id != 0 && !(o.confirmed && t.seen_beside >= 2);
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
        let change = if let Some(wrong) = corrected {
            id = wrong.id;
            Change::CardCorrected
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
        t.reported = (t.state.x, t.state.y);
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
            let takes_over = |o: &Track| !o.confirmed && o.state.id == 0 && o.last_seen == time && t.same_spot(o);
            if let Some(heir) = self.tracks.iter().position(takes_over) {
                self.tracks[heir].state.id = self.tracks[i].state.id;
                self.tracks[i].state.id = 0;
            }
        }
        let (config, covered) = (&self.config, &mut self.covered);
        self.tracks.retain(|t| {
            let unseen = time - t.last_seen;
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
        Sighting { card: card.parse().unwrap(), x, y, size: SIZE, confidence: 0.98, corners }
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
            Self { tracker: Tracker::new(TrackerConfig::default()), time: 0.0 }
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
        assert_eq!(t.tracker.cards()[0].x, 200.0, "the better known position is kept");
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
