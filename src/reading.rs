//! What a reader makes of a card: not one answer, but how likely each rank and each suit is.
//! That way two readers that look at different prints can settle each other's doubts.

use crate::card::Card;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reading {
    /// How likely each rank is, in the order of [`Card::new`]. Adds up to 1.
    pub ranks: [f32; 13],
    /// The same for the suits.
    pub suits: [f32; 4],
}

/// An answer of two readers has to be this likely to each of them, compared with that reader's
/// own favourite. Otherwise they contradict each other.
const COMPATIBLE: f32 = 0.3;
/// How confident a reader has to be to count as sure. The tracker asks for as much.
const SURE: f32 = 0.95;

impl Reading {
    /// Of a reader that has no idea.
    pub const UNKNOWN: Self = Self { ranks: [1.0 / 13.0; 13], suits: [0.25; 4] };

    /// The likeliest card.
    pub fn card(&self) -> Card {
        Card::new(best(&self.ranks), best(&self.suits))
    }

    /// How sure that card is, from 0 to 1.
    pub fn confidence(&self) -> f32 {
        self.ranks[best(&self.ranks)] * self.suits[best(&self.suits)]
    }

    /// The same reading, but only to this degree, from 0 (not at all) to 1 (as it is).
    pub fn trusted(&self, degree: f32) -> Self {
        Self::mean(&[(*self, degree), (Self::UNKNOWN, 1.0 - degree)])
    }

    /// Average of several readings of the same print, each with its weight.
    pub fn mean(readings: &[(Reading, f32)]) -> Self {
        let total = readings.iter().map(|(_, w)| w).sum::<f32>().max(f32::MIN_POSITIVE);
        Self {
            ranks: std::array::from_fn(|i| readings.iter().map(|(r, w)| r.ranks[i] * w).sum::<f32>() / total),
            suits: std::array::from_fn(|i| readings.iter().map(|(r, w)| r.suits[i] * w).sum::<f32>() / total),
        }
    }

    /// Whether both can be readings of the same card.
    pub fn fits(&self, other: &Self) -> bool {
        common(&self.ranks, &other.ranks) >= COMPATIBLE && common(&self.suits, &other.suits) >= COMPATIBLE
    }

    /// What several copies of the same print say together, like the indices in the corners of a card. If they agree,
    /// the surest one counts: the others may be blurred or in the glare. If not, the others weigh in.
    pub fn of_same_print(copies: &[Reading]) -> Self {
        let votes = |card: Card| copies.iter().filter(|r| r.card() == card).map(Self::confidence).sum::<f32>();
        let Some(best) = copies.iter().map(Self::card).max_by(|a, b| votes(*a).total_cmp(&votes(*b))) else {
            return Self::UNKNOWN;
        };
        let (agree, differ): (Vec<Reading>, Vec<Reading>) = copies.iter().partition(|r| r.card() == best);
        let surest = agree.into_iter().max_by(|a, b| a.confidence().total_cmp(&b.confidence()));
        let mut weighed: Vec<_> = differ.into_iter().map(|r| (r, r.confidence())).collect();
        weighed.extend(surest.map(|r| (r, votes(best))));
        Self::mean(&weighed)
    }

    /// Whether this reading of the index is sure, and still is after what the pips say.
    pub fn is_confirmed_by(&self, pips: &Self) -> bool {
        self.confidence() >= SURE && self.and(pips).confidence() >= SURE
    }

    /// Whether the pips, for themselves, show the same value for certain. Hardly ever are both wrong in the same way.
    pub fn is_proven_by(&self, pips: &Self) -> bool {
        self.card() == pips.card() && self.confidence().min(pips.confidence()) >= SURE
    }

    /// This reading, unless another one of the same print contradicts it. That one cannot make it any surer:
    /// what is misleading about a print misleads both.
    pub fn checked_by(&self, other: &Self) -> Self {
        Self { ranks: checked(&self.ranks, &other.ranks), suits: checked(&self.suits, &other.suits) }
    }

    /// Both readings together, if they come from different prints: what one leaves open the other can settle.
    /// Where they contradict each other the doubt remains, however sure each of them is.
    pub fn and(&self, other: &Self) -> Self {
        Self { ranks: together(&self.ranks, &other.ranks), suits: together(&self.suits, &other.suits) }
    }
}

fn best(p: &[f32]) -> usize {
    (0..p.len()).max_by(|a, b| p[*a].total_cmp(&p[*b])).expect("not empty")
}

/// How likely the answer they can best agree on is to the reader that likes it less, compared with that reader's favourite.
fn common(a: &[f32], b: &[f32]) -> f32 {
    let (top_a, top_b) = (a[best(a)], b[best(b)]);
    a.iter().zip(b).map(|(a, b)| (a / top_a).min(b / top_b)).fold(0.0, f32::max)
}

fn checked<const N: usize>(a: &[f32; N], b: &[f32; N]) -> [f32; N] {
    let support = (b[best(a)] / b[best(b)] / COMPATIBLE).clamp(0.0, 1.0);
    std::array::from_fn(|i| support * a[i] + (1.0 - support) * (a[i] + b[i]) / 2.0)
}

fn together<const N: usize>(a: &[f32; N], b: &[f32; N]) -> [f32; N] {
    let both: [f32; N] = std::array::from_fn(|i| a[i].max(1e-6) * b[i].max(1e-6));
    let (total, top) = (both.iter().sum::<f32>(), best(&both));
    let support = (a[top] / a[best(a)]).min(b[top] / b[best(b)]) / COMPATIBLE;
    let support = support.clamp(0.0, 1.0);
    std::array::from_fn(|i| support * both[i] / total + (1.0 - support) * (a[i] + b[i]) / 2.0)
}

#[cfg(test)]
impl Reading {
    /// One card with this confidence, all others equally unlikely.
    pub fn of(card: Card, confidence: f32) -> Self {
        let p = confidence.sqrt();
        let spread = |likely: bool, n: usize| if likely { p } else { (1.0 - p) / (n - 1) as f32 };
        Self {
            ranks: std::array::from_fn(|r| spread(Card::new(r, 0).rank() == card.rank(), 13)),
            suits: std::array::from_fn(|s| spread(Card::new(0, s).suit() == card.suit(), 4)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(card: &str, confidence: f32) -> Reading {
        Reading::of(card.parse().unwrap(), confidence)
    }

    /// Sure of the rank, but not of the suit.
    fn spade_or_club(rank: &str, spade: f32) -> Reading {
        Reading { suits: [spade, 0.0, 0.0, 1.0 - spade], ..reading(&format!("{rank}S"), 1.0) }
    }

    #[test]
    fn a_reading_names_the_likeliest_card_and_how_sure_it_is() {
        let mut r = spade_or_club("7", 0.6);
        r.ranks[6] = 0.8;
        r.ranks[0] = 0.2;
        assert_eq!(r.card().to_string(), "7S");
        assert!((r.confidence() - 0.48).abs() < 1e-6);
    }

    #[test]
    fn a_doubt_is_settled_by_a_second_reader() {
        // The small sign in the corner may be a club, but the pips are spades.
        let both = spade_or_club("7", 0.4).and(&reading("7S", 0.9));
        assert_eq!(both.card().to_string(), "7S");
        assert!(both.confidence() > 0.95, "{}", both.confidence());
        assert!((both.ranks.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((both.suits.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }

    #[test]
    fn two_readers_that_contradict_each_other_leave_a_doubt() {
        for (one, other) in [("7S", "8S"), ("7S", "7C"), ("KH", "4C")] {
            // Even if both are as sure as can be, and one a little more than the other.
            let both = reading(one, 1.0).and(&reading(other, 0.999));
            assert!(both.confidence() < 0.6, "{one} and {other}: {}", both.confidence());
        }
        let both = spade_or_club("7", 0.07).and(&reading("7S", 1.0));
        assert!(both.confidence() < 0.8, "a fairly sure reader is not overruled: {}", both.confidence());
    }

    #[test]
    fn a_reader_that_has_no_idea_changes_nothing() {
        let one = reading("QH", 0.7);
        let both = one.and(&Reading::UNKNOWN);
        assert_eq!(both.card(), one.card());
        assert!((both.confidence() - 0.7).abs() < 1e-3, "{}", both.confidence());
    }

    #[test]
    fn readings_fit_if_one_card_is_likely_enough_to_both() {
        let doubt = spade_or_club("7", 0.6);
        assert!(doubt.fits(&spade_or_club("7", 0.4)), "both may be either suit");
        assert!(doubt.fits(&reading("7C", 1.0)) && doubt.fits(&reading("7S", 1.0)));
        assert!(!doubt.fits(&reading("7H", 1.0)) && !doubt.fits(&spade_or_club("8", 0.6)));
        assert!(!reading("7S", 0.95).fits(&reading("7C", 0.95)), "two sure readings of different cards");
        assert!(Reading::UNKNOWN.fits(&reading("KD", 1.0)), "what cannot be read may be anything");
    }

    #[test]
    fn a_sure_index_stands_unless_the_pips_object() {
        let index = reading("7S", 0.97);
        assert!(index.is_confirmed_by(&reading("7S", 0.97)));
        assert!(!index.is_confirmed_by(&reading("8S", 0.97)) && !index.is_confirmed_by(&reading("7C", 0.97)));
        assert!(index.is_confirmed_by(&Reading::UNKNOWN), "nothing can be seen of the pips");
        assert!(!reading("7S", 0.7).is_confirmed_by(&Reading::UNKNOWN));
        let some_court = |suit: &str| Reading {
            ranks: std::array::from_fn(|r| if r > 9 { 1.0 / 3.0 } else { 0.0 }),
            ..reading(suit, 1.0)
        };
        assert!(reading("JH", 0.97).is_confirmed_by(&some_court("JH")), "the pips cannot tell which court it is");
        assert!(!reading("JH", 0.97).is_confirmed_by(&some_court("JS")));
        assert!(!reading("10H", 0.97).is_confirmed_by(&some_court("JH")));
    }

    #[test]
    fn of_several_copies_that_agree_the_surest_counts() {
        let together = Reading::of_same_print(&[reading("6S", 0.99), reading("6S", 0.4)]);
        assert_eq!((together.card().to_string(), together.confidence() > 0.98), ("6S".into(), true));
        let together = Reading::of_same_print(&[reading("6S", 0.9), reading("6S", 0.9), reading("9S", 0.8)]);
        assert_eq!(together.card().to_string(), "6S");
        assert!(
            (0.5..0.8).contains(&together.confidence()),
            "one that differs leaves a doubt: {}",
            together.confidence()
        );
        assert_eq!(Reading::of_same_print(&[]), Reading::UNKNOWN);
    }

    #[test]
    fn a_second_look_at_the_same_print_can_only_raise_doubts() {
        // A queen that looks a bit like an eight does so to both.
        let mut unsure = reading("8H", 1.0);
        (unsure.ranks[7], unsure.ranks[11]) = (0.6, 0.4);
        let checked = unsure.checked_by(&reading("8H", 0.99));
        assert_eq!(checked.card().to_string(), "8H");
        assert!((checked.confidence() - 0.6).abs() < 0.01, "not surer than before: {}", checked.confidence());
        assert!(reading("8H", 0.99).checked_by(&reading("QH", 0.99)).confidence() < 0.6, "the other one objects");
        assert_eq!(reading("8H", 0.99).checked_by(&Reading::UNKNOWN), reading("8H", 0.99));
    }

    #[test]
    fn two_prints_that_show_the_same_prove_it() {
        assert!(reading("7S", 0.97).is_proven_by(&reading("7S", 0.97)));
        assert!(!reading("7S", 0.97).is_proven_by(&reading("7S", 0.7)));
        assert!(!reading("7S", 0.97).is_proven_by(&reading("8S", 0.97)));
        assert!(!reading("7S", 0.97).is_proven_by(&Reading::UNKNOWN), "nothing can be seen of the pips");
    }

    #[test]
    fn a_reading_can_be_trusted_in_part() {
        let r = reading("QH", 1.0);
        assert_eq!(r.trusted(1.0), r);
        assert_eq!(r.trusted(0.0), Reading::UNKNOWN);
        let half = r.trusted(0.5);
        assert!((half.suits[1] - 0.625).abs() < 1e-6 && (half.suits[0] - 0.125).abs() < 1e-6, "{half:?}");
    }
}
