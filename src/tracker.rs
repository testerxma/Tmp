//! Follows physical cards over time.
//!
//! The rule everything here serves: one physical card on the table produces
//! exactly one `card_added`, whatever hands, blur or misreads happen meanwhile.
//! Whoever consumes the events can then count without checking.

use serde::{Deserialize, Serialize};

use crate::card::Card;

/// A card as the tracker sees it. Positions and sizes share one unit (pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sighting {
    pub card: Card,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub confidence: f32,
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
    /// Farthest a card may be moved and still be recognised as the same one.
    pub max_move: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self { confirm_hits: 3, confirm_secs: 0.3, remove_secs: 2.0, return_secs: 60.0, clear_secs: 4.0, max_move: 2.0 }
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
}

/// Fraction of frames a card must be read in while it is being confirmed.
const MIN_HIT_RATE: f32 = 0.6;
/// A card nobody has confirmed yet is forgotten after this long out of sight.
const FORGET_SECS: f64 = 0.5;
/// Centres closer than this (in card sizes) count as the same spot.
const SAME_SPOT: f32 = 0.12;
/// A card replacing another at the same spot must last this many times longer to be believed.
const REPLACE_FACTOR: f64 = 2.5;
/// Movement that is worth reporting, and movement that counts as lying still.
const MOVED: f32 = 0.25;
const STILL: f32 = 0.05;

struct Track {
    state: Tracked,
    confirmed: bool,
    first_seen: f64,
    last_seen: f64,
    hits: u32,
    frames: u32,
    /// Frames in which a confirmed card at the same spot was readable too.
    seen_beside: u32,
    /// Position last told to the consumer.
    reported: (f32, f32),
}

impl Track {
    fn distance(&self, x: f32, y: f32) -> f32 {
        (self.state.x - x).hypot(self.state.y - y) / self.state.size.max(1.0)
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

    /// Pairs each sighting with the nearest track of the same card, or starts a new track.
    fn match_sightings(&mut self, time: f64, seen: &[Sighting], events: &mut Vec<(Change, Tracked)>) {
        let mut pairs = vec![];
        for (i, t) in self.tracks.iter().enumerate() {
            for (j, s) in seen.iter().enumerate() {
                let d = t.distance(s.x, s.y);
                if t.state.card == s.card && d <= self.config.max_move {
                    pairs.push((d, i, j));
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
            let (t, s) = (&mut self.tracks[i], &seen[j]);
            t.state = Tracked { id: t.state.id, card: s.card, x: s.x, y: s.y, size: s.size, confidence: s.confidence };
            t.last_seen = time;
            t.hits += 1;
            if t.confirmed && moved < STILL && t.distance(t.reported.0, t.reported.1) > MOVED {
                t.reported = (s.x, s.y);
                events.push((Change::CardMoved, t.state));
            }
        }
        for t in &mut self.tracks {
            t.frames += 1;
        }
        for (s, _) in seen.iter().zip(&taken).filter(|(_, taken)| !**taken) {
            self.tracks.push(Track {
                state: Tracked { id: 0, card: s.card, x: s.x, y: s.y, size: s.size, confidence: s.confidence },
                confirmed: false,
                first_seen: time,
                last_seen: time,
                hits: 1,
                frames: 1,
                seen_beside: 0,
                reported: (s.x, s.y),
            });
        }
    }

    /// Reports new cards once they have been read steadily.
    fn confirm(&mut self, time: f64, events: &mut Vec<(Change, Tracked)>) {
        for i in 0..self.tracks.len() {
            let t = &self.tracks[i];
            if t.confirmed || t.last_seen < time {
                continue;
            }
            let below = self.tracks.iter().filter(|o| o.confirmed && o.distance(t.state.x, t.state.y) < SAME_SPOT);
            let below_seen = below.map(|o| o.last_seen).fold(f64::NEG_INFINITY, f64::max);
            let beside = t.seen_beside + u32::from(below_seen == time);

            let steady = t.hits >= self.config.confirm_hits && t.hits as f32 >= MIN_HIT_RATE * t.frames as f32;
            let needed = if below_seen == f64::NEG_INFINITY || beside >= 2 {
                self.config.confirm_secs
            } else if below_seen < t.first_seen {
                self.config.confirm_secs * REPLACE_FACTOR
            } else {
                // Takes turns with the card at this spot: the same card, read two ways.
                f64::INFINITY
            };
            let believed = steady && time - t.first_seen >= needed - 1e-6;

            let t = &mut self.tracks[i];
            t.seen_beside = beside;
            if !believed {
                continue;
            }
            t.confirmed = true;
            t.reported = (t.state.x, t.state.y);
            let known = self.covered.iter().position(|(_, c)| c.card == t.state.card && t.distance(c.x, c.y) < MOVED);
            let change = if let Some(k) = known {
                t.state.id = self.covered.swap_remove(k).1.id;
                Change::CardReturned
            } else {
                t.state.id = self.next_id;
                self.next_id += 1;
                Change::CardAdded
            };
            events.push((change, t.state));
        }
    }

    /// Drops what has been out of sight for too long.
    fn expire(&mut self, time: f64, events: &mut Vec<(Change, Tracked)>) {
        let (config, covered) = (&self.config, &mut self.covered);
        self.tracks.retain(|t| {
            let unseen = time - t.last_seen;
            if !t.confirmed {
                return unseen <= FORGET_SECS;
            }
            if unseen > config.remove_secs {
                events.push((Change::CardRemoved, t.state));
                covered.push((t.last_seen, t.state));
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
        Sighting { card: card.parse().unwrap(), x, y, size: SIZE, confidence: 0.9 }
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
        let other = at("KD", 600.0, 200.0);
        t.show(1.0, &[at("7S", 200.0, 200.0), other]);
        assert_eq!(t.show(5.0, &[other]), ["removed 7S #1"]);
        assert_eq!(t.show(1.0, &[at("7S", 203.0, 200.0), other]), ["returned 7S #1"]);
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
        assert_eq!(t.show(1.0, &[at("6S", 200.0, 200.0), at("9S", 200.0, 201.0)]), ["added 9S #2"]);
    }

    #[test]
    fn a_card_that_hides_the_one_below_is_still_added() {
        let mut t = Table::new();
        t.show(1.0, &[at("6S", 200.0, 200.0)]);
        assert_eq!(t.show(1.0, &[at("9S", 201.0, 200.0)]), ["added 9S #2"]);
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
