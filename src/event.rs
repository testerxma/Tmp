//! What the rest of the project receives: one JSON object per change on the table.

use serde::Serialize;

use crate::card::Card;
use crate::config::Config;
use crate::tracker::{Change, Tracked};

/// Positions are fractions of the picture, `size` a fraction of its height.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Event {
    pub event: Change,
    /// Seconds since the start of the recording or the live session.
    pub time: f64,
    /// Identifies the physical card for as long as it is on the table.
    pub id: u64,
    pub card: Card,
    /// Only with `card_corrected`: the wrong value reported before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub was: Option<Card>,
    pub rank: &'static str,
    pub suit: char,
    pub zone: Option<String>,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub confidence: f32,
    /// Everything on the table after this change.
    pub table: Vec<OnTable>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OnTable {
    pub id: u64,
    pub card: Card,
    pub zone: Option<String>,
}

/// Builds the events of one frame. `table` holds the cards after all `changes`.
pub fn events(
    config: &Config,
    (width, height): (usize, usize),
    time: f64,
    changes: &[(Change, Tracked)],
    table: &[Tracked],
) -> Vec<Event> {
    let place = |t: &Tracked| (t.x / width as f32, t.y / height as f32);
    let zone = |t: &Tracked| config.zone_at(place(t).0, place(t).1).map(String::from);
    changes
        .iter()
        .map(|(change, t)| Event {
            event: *change,
            time: (time * 1000.0).round() / 1000.0,
            id: t.id,
            card: t.card,
            was: t.was.filter(|_| *change == Change::CardCorrected),
            rank: t.card.rank(),
            suit: t.card.suit(),
            zone: zone(t),
            x: round(place(t).0),
            y: round(place(t).1),
            size: round(t.size / height as f32),
            confidence: round(t.confidence),
            table: table.iter().map(|t| OnTable { id: t.id, card: t.card, zone: zone(t) }).collect(),
        })
        .collect()
}

fn round(v: f32) -> f32 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_event_is_one_json_line_with_everything_in_it() {
        let config =
            Config::parse("[[zone]]\nname = \"left\"\npoints = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]")
                .unwrap();
        let card = |id, card: &str, x| Tracked {
            id,
            card: card.parse().unwrap(),
            x,
            y: 100.0,
            size: 50.0,
            confidence: 0.75,
            was: None,
        };
        let new = card(2, "10H", 100.0);
        let out = events(&config, (400, 200), 1.23456, &[(Change::CardAdded, new)], &[card(1, "AS", 300.0), new]);
        assert_eq!(out.len(), 1);
        assert_eq!(
            serde_json::to_value(&out[0]).unwrap(),
            serde_json::json!({
                "event": "card_added", "time": 1.235, "id": 2, "card": "10H", "rank": "10", "suit": "H",
                "zone": "left", "x": 0.25, "y": 0.5, "size": 0.25, "confidence": 0.75,
                "table": [
                    { "id": 1, "card": "AS", "zone": null },
                    { "id": 2, "card": "10H", "zone": "left" },
                ],
            })
        );
    }
}
