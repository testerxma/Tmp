//! Draws what was read onto a frame, to check the camera or show on a stream.

use font8x8::UnicodeFonts;

use crate::capture::Frame;
use crate::config::Zone;
use crate::decode::Detection;
use crate::tracker::Tracked;

type Color = [u8; 3];
const SEEN: Color = [255, 200, 0];
const TRACKED: Color = [0, 230, 90];
const ZONE: Color = [90, 160, 255];

/// Zones in blue, every index read in this frame in yellow, cards on the table in green.
pub fn annotate(frame: &mut Frame, zones: &[Zone], seen: &[Detection], cards: &[Tracked]) {
    let (w, h) = (frame.width as f32, frame.height as f32);
    for zone in zones {
        let points: Vec<_> = zone.points.iter().map(|p| (p[0] * w, p[1] * h)).collect();
        for (i, a) in points.iter().enumerate() {
            line(frame, *a, points[(i + 1) % points.len()], ZONE);
        }
        label(frame, points[0].0 + 4.0, points[0].1 + 4.0, &zone.name, ZONE);
    }
    for d in seen {
        for (x, y) in &d.corners {
            let r = (d.size * 0.09).max(4.0);
            let square = [(x - r, y - r), (x + r, y - r), (x + r, y + r), (x - r, y + r)];
            for i in 0..4 {
                line(frame, square[i], square[(i + 1) % 4], SEEN);
            }
        }
    }
    for t in cards {
        let text = format!("{} #{}", t.card, t.id);
        label(frame, t.x - text.len() as f32 * 8.0, t.y - 8.0, &text, TRACKED);
    }
}

fn dot(frame: &mut Frame, x: i64, y: i64, color: Color) {
    if (0..frame.width as i64).contains(&x) && (0..frame.height as i64).contains(&y) {
        let i = (y as usize * frame.width + x as usize) * 3;
        frame.rgb[i..i + 3].copy_from_slice(&color);
    }
}

fn line(frame: &mut Frame, a: (f32, f32), b: (f32, f32), color: Color) {
    let steps = (b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil().max(1.0);
    for i in 0..=steps as i64 {
        let k = i as f32 / steps;
        let (x, y) = ((a.0 + (b.0 - a.0) * k) as i64, (a.1 + (b.1 - a.1) * k) as i64);
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            dot(frame, x + dx, y + dy, color);
        }
    }
}

/// Text in 16-pixel letters on a dark box.
fn label(frame: &mut Frame, x: f32, y: f32, text: &str, color: Color) {
    let (x, y) = (x as i64, y as i64);
    for dy in -3..19 {
        for dx in -3..text.chars().count() as i64 * 16 + 3 {
            dot(frame, x + dx, y + dy, [20, 20, 20]);
        }
    }
    for (i, c) in text.chars().enumerate() {
        for (row, bits) in font8x8::BASIC_FONTS.get(c).unwrap_or_default().into_iter().enumerate() {
            for col in (0..8).filter(|col| bits >> col & 1 == 1) {
                let (px, py) = (x + (i * 16 + col * 2) as i64, y + row as i64 * 2);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    dot(frame, px + dx, py + dy, color);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(x: f32, y: f32) -> Tracked {
        Tracked { id: 7, card: "10H".parse().unwrap(), x, y, size: 100.0, confidence: 1.0, was: None }
    }

    #[test]
    fn a_card_is_marked_where_it_lies() {
        let mut frame = Frame { width: 300, height: 200, rgb: vec![0; 300 * 200 * 3], time: 0.0 };
        annotate(&mut frame, &[], &[], &[card(150.0, 100.0)]);
        let marked: Vec<_> = (0..300 * 200).filter(|i| frame.rgb[i * 3..][..3] == TRACKED).collect();
        assert!(!marked.is_empty());
        assert!(marked.iter().all(|i| (90..210).contains(&(i % 300)) && (85..115).contains(&(i / 300))));
    }

    #[test]
    fn drawing_over_the_edge_is_cut_off() {
        let mut frame = Frame { width: 40, height: 30, rgb: vec![0; 40 * 30 * 3], time: 0.0 };
        let zone = Zone { name: "é seat".into(), points: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]] };
        let seen = Detection {
            card: "AS".parse().unwrap(),
            x: 0.0,
            y: 0.0,
            size: 500.0,
            confidence: 1.0,
            corners: vec![(-9.0, 45.0)],
        };
        annotate(&mut frame, &[zone], &[seen], &[card(-5.0, 2.0), card(39.0, 29.0), card(900.0, 900.0)]);
    }
}
