//! Checks the reading with a deck: every card is shown to the camera once. A card that is read as another one
//! then shows up twice, and its own value never. So 52 different cards, each read once, means no mistake,
//! and nobody has to compare anything.

use crate::card::Card;
use crate::event::Event;
use crate::tracker::Change;

#[derive(Default)]
pub struct DeckCheck {
    /// Number, value and time of every card reported.
    read: Vec<(u64, Card, f64)>,
    /// The same for those that could not be read for certain.
    unclear: Vec<(u64, Card, f64)>,
    /// How tall the cards were, as fractions of the picture's height.
    sizes: Vec<f32>,
}

/// Cards smaller than this many pixels are easily misread.
const SMALL: f32 = 100.0;

impl DeckCheck {
    pub fn take(&mut self, event: &Event) {
        let seen = (event.id, event.card, event.time);
        match event.event {
            Change::CardAdded => {
                self.unclear.retain(|(id, ..)| *id != event.id);
                self.read.push(seen);
                self.sizes.push(event.size);
            }
            Change::CardCorrected => {
                self.read.iter_mut().filter(|(id, ..)| *id == event.id).for_each(|(_, card, _)| *card = event.card);
            }
            Change::CardUnclear => self.unclear.push(seen),
            Change::CardMoved | Change::CardRemoved | Change::CardReturned => {}
        }
    }

    /// How many different cards have been read.
    pub fn count(&self) -> usize {
        all_cards().filter(|c| self.times(*c).next().is_some()).count()
    }

    fn times(&self, card: Card) -> impl Iterator<Item = f64> {
        self.read.iter().filter(move |(_, c, _)| *c == card).map(|(.., time)| *time)
    }

    /// The result in words. `height` is that of the picture in pixels.
    pub fn report(&self, height: usize) -> String {
        if self.read.is_empty() && self.unclear.is_empty() {
            return "No card was read. Is the whole card in the picture, and is there enough light?".into();
        }
        let missing: Vec<Card> = all_cards().filter(|c| self.times(*c).next().is_none()).collect();
        let repeated: Vec<Card> = all_cards().filter(|c| self.times(*c).count() > 1).collect();
        let mut lines = vec![];
        if missing.is_empty() && repeated.is_empty() && self.unclear.is_empty() {
            lines.push("All 52 cards were read, each of them once: no mistake.".to_string());
        } else {
            lines.push(format!("{} of 52 cards were read.", self.count()));
        }
        if !missing.is_empty() {
            lines.push(format!("Never read: {}", join(missing.iter(), ", ")));
        }
        for card in repeated {
            let times = join(self.times(card).map(|t| format!("{t:.0} s")), " and ");
            let alike = |f: fn(Card, Card) -> bool| missing.iter().find(|m| f(**m, card));
            let mistaken = alike(|a, b| a.rank() == b.rank()).or_else(|| alike(|a, b| a.suit() == b.suit()));
            let guess = mistaken.map(|m| format!(": one of them was probably {m}")).unwrap_or_default();
            lines.push(format!("{card} was read {} times, at {times}{guess}", self.times(card).count()));
        }
        if !self.unclear.is_empty() {
            let places = self.unclear.iter().map(|(_, card, time)| format!("at {time:.0} s (perhaps {card})"));
            lines.push(format!("Unclear: {}", join(places, ", ")));
        }
        let mut sizes = self.sizes.clone();
        sizes.sort_by(f32::total_cmp);
        if let Some(size) = sizes.get(sizes.len() / 2).map(|s| s * height as f32) {
            let advice =
                if size < SMALL { " That is small: bring the camera closer, or raise its resolution." } else { "" };
            lines.push(format!("The cards were about {size:.0} pixels tall in the picture.{advice}"));
        }
        lines.join("\n")
    }
}

fn all_cards() -> impl Iterator<Item = Card> {
    (0..52).map(|i| Card::new(i / 4, i % 4))
}

fn join(parts: impl Iterator<Item = impl ToString>, by: &str) -> String {
    parts.map(|p| p.to_string()).collect::<Vec<_>>().join(by)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(change: Change, id: u64, card: &str, time: f64) -> Event {
        let card: Card = card.parse().unwrap();
        Event {
            event: change,
            time,
            id,
            card,
            was: None,
            rank: card.rank(),
            suit: card.suit(),
            zone: None,
            x: 0.5,
            y: 0.5,
            size: 0.25,
            confidence: 0.99,
            table: vec![],
        }
    }

    /// A check in which the whole deck was shown, one card every two seconds, and `misread` changes some values.
    fn whole_deck(misread: impl Fn(&str) -> &str) -> DeckCheck {
        let mut check = DeckCheck::default();
        for i in 0..52u64 {
            let card = Card::new(i as usize / 4, i as usize % 4).to_string();
            check.take(&event(Change::CardAdded, i + 1, misread(&card), i as f64 * 2.0));
        }
        check
    }

    #[test]
    fn a_deck_read_without_a_mistake() {
        let check = whole_deck(|card| card);
        assert_eq!(check.count(), 52);
        let report = check.report(1080);
        assert!(report.starts_with("All 52 cards were read, each of them once"), "{report}");
        assert!(report.contains("270 pixels"), "{report}");
    }

    #[test]
    fn a_misread_card_shows_up_twice_and_its_own_value_never() {
        let check = whole_deck(|card| if card == "9S" { "9C" } else { card });
        assert_eq!(check.count(), 51);
        let report = check.report(1080);
        assert!(report.starts_with("51 of 52 cards were read"), "{report}");
        assert!(report.contains("Never read: 9S"), "{report}");
        // 9S is the 33rd card shown, 9C the 36th.
        assert!(report.contains("9C was read 2 times, at 64 s and 70 s"), "{report}");
        assert!(report.contains("probably 9S"), "{report}");
    }

    #[test]
    fn an_unclear_card_is_listed_unless_it_became_clear() {
        let mut check = DeckCheck::default();
        check.take(&event(Change::CardUnclear, 1, "7S", 3.0));
        check.take(&event(Change::CardUnclear, 2, "KH", 5.0));
        check.take(&event(Change::CardAdded, 2, "KD", 6.0));
        let report = check.report(1080);
        assert_eq!(report.lines().find(|l| l.starts_with("Unclear")), Some("Unclear: at 3 s (perhaps 7S)"), "{report}");
    }

    #[test]
    fn a_corrected_card_counts_with_its_last_value() {
        let mut check = DeckCheck::default();
        check.take(&event(Change::CardAdded, 1, "7S", 3.0));
        check.take(&event(Change::CardCorrected, 1, "7C", 4.0));
        check.take(&event(Change::CardRemoved, 1, "7C", 5.0));
        check.take(&event(Change::CardReturned, 1, "7C", 9.0));
        assert_eq!(check.count(), 1);
        let report = check.report(1080);
        assert!(report.contains("7S") && !report.contains("7C"), "only the 7S is missing: {report}");
    }

    #[test]
    fn cards_that_are_too_small_are_pointed_out() {
        assert!(whole_deck(|card| card).report(240).contains("closer"));
        assert!(!whole_deck(|card| card).report(1080).contains("closer"));
        assert!(DeckCheck::default().report(1080).starts_with("No card was read"));
    }
}
