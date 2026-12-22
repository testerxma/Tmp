//! The whole chain on a rendered video of two dealt rounds: `ffmpeg`, network, tracking, events.
//! `tests/data` is made by `training/make_demo.py`, with a deck the network was not trained on.

use cardeye::CardEye;
use cardeye::capture::{Capture, CaptureOptions, Source};
use cardeye::config::Config;
use cardeye::event::Event;
use cardeye::tracker::Change;

fn read_table() -> Vec<Event> {
    let config = Config::parse(
        r#"
        [[zone]]
        name = "dealer"
        points = [[0.3, 0.0], [0.8, 0.0], [0.8, 0.45], [0.3, 0.45]]
        [[zone]]
        name = "left"
        points = [[0.2, 0.46], [0.55, 0.46], [0.55, 1.0], [0.2, 1.0]]
        [[zone]]
        name = "right"
        points = [[0.55, 0.46], [0.9, 0.46], [0.9, 1.0], [0.55, 1.0]]
        "#,
    )
    .unwrap();
    let options = CaptureOptions { width: config.width, fps: config.fps, camera_size: None };
    let mut frames = Capture::open(Source::File("tests/data/table.mp4".into()), options).unwrap();
    let mut eye = CardEye::new(config).unwrap();
    let mut events = vec![];
    while let Some(frame) = frames.next_frame().unwrap() {
        events.extend(eye.process(&frame).unwrap());
    }
    events
}

#[test]
fn every_dealt_card_is_reported_exactly_once_in_order_and_in_place() {
    let events = read_table();
    let log: Vec<_> = events.iter().map(|e| format!("{:6.2} {:?} {} #{}", e.time, e.event, e.card, e.id)).collect();
    let added: Vec<_> = events
        .iter()
        .filter(|e| e.event == Change::CardAdded)
        .map(|e| (e.card.to_string(), e.zone.clone().unwrap_or_default()))
        .collect();
    let expected = [
        ("KH", "left"),
        ("7S", "dealer"),
        ("5D", "left"),
        ("7S", "right"),
        ("10C", "right"),
        ("6H", "left"),
        ("QD", "dealer"),
        ("7S", "dealer"),
        ("AC", "left"),
        ("9D", "left"),
    ];
    assert_eq!(added, expected.map(|(c, z)| (c.to_string(), z.to_string())), "\n{}", log.join("\n"));
    // The first round is taken away at 13 s, the second is dealt from 18.5 s.
    let between = events.iter().rfind(|e| e.time < 18.0).unwrap();
    assert!(between.table.is_empty(), "the table is empty between the rounds\n{}", log.join("\n"));
    let wrong = [Change::CardCorrected, Change::CardMoved];
    assert!(!events.iter().any(|e| wrong.contains(&e.event)), "no card was misread or moved\n{}", log.join("\n"));
}
