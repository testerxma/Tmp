//! Playing-card values.

use std::fmt;
use std::str::FromStr;

use serde::Serialize;

const RANKS: [&str; 13] = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
const SUITS: [char; 4] = ['S', 'H', 'D', 'C'];

/// One of the 52 cards. Written as rank then suit letter: `10H`, `AS`, `KD`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Card {
    rank: u8,
    suit: u8,
}

impl Card {
    /// `rank` is 0..13 for A, 2..10, J, Q, K. `suit` is 0..4 for spades, hearts, diamonds, clubs.
    pub fn new(rank: usize, suit: usize) -> Self {
        assert!(rank < 13 && suit < 4, "no such card: rank {rank}, suit {suit}");
        Self { rank: rank as u8, suit: suit as u8 }
    }

    pub fn rank(self) -> &'static str {
        RANKS[self.rank as usize]
    }

    pub fn suit(self) -> char {
        SUITS[self.suit as usize]
    }
}

impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.rank(), self.suit())
    }
}

impl fmt::Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl FromStr for Card {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("{s:?} is not a card, expected something like 10H or AS");
        let (at, letter) = s.char_indices().next_back().ok_or_else(bad)?;
        let suit = SUITS.iter().position(|c| *c == letter).ok_or_else(bad)?;
        let rank = RANKS.iter().position(|r| *r == &s[..at]).ok_or_else(bad)?;
        Ok(Self::new(rank, suit))
    }
}

impl Serialize for Card {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_card_survives_a_round_trip_through_text() {
        for rank in 0..13 {
            for suit in 0..4 {
                let card = Card::new(rank, suit);
                assert_eq!(card.to_string().parse(), Ok(card));
            }
        }
    }

    #[test]
    fn text_that_is_not_a_card_is_rejected() {
        for bad in ["", "H", "1H", "11S", "KX", "H10", "♥K"] {
            assert!(bad.parse::<Card>().is_err(), "{bad:?} was accepted");
        }
    }
}
