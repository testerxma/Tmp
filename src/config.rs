//! Settings, read from a TOML file. Every field has a default.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

use crate::tracker::TrackerConfig;

/// Positions are fractions of the picture: `[0.0, 0.0]` is the top left, `[1.0, 1.0]` the bottom right.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Wider pictures are made this many pixels wide. Cards should come out at least 100 pixels tall.
    pub width: u32,
    /// About how wide the pictures are in which cards are looked for. They are read in the full ones.
    /// Cards have to be at least 45 pixels tall in there.
    pub search_width: u32,
    /// Frames analysed per second.
    pub fps: f32,
    /// How clearly a card corner must be there, from 0 to 1. How sure its value must be is `tracker.sure`.
    pub min_confidence: f32,
    /// Part of the picture to look at, as x, y, width, height.
    pub region: [f32; 4],
    pub tracker: TrackerConfig,
    #[serde(rename = "zone")]
    pub zones: Vec<Zone>,
}

/// A named area of the table, such as one player's place.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Zone {
    pub name: String,
    /// Corners of the area, in order.
    pub points: Vec<[f32; 2]>,
}

impl Zone {
    /// Counts how many edges a ray going right from the point crosses.
    fn contains(&self, x: f32, y: f32) -> bool {
        let previous = self.points.iter().cycle().skip(self.points.len() - 1);
        self.points.iter().zip(previous).fold(false, |inside, (a, b)| {
            let crosses = (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0];
            inside != crosses
        })
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            width: 1920,
            search_width: 960,
            fps: 10.0,
            min_confidence: 0.4,
            region: [0.0, 0.0, 1.0, 1.0],
            tracker: TrackerConfig::default(),
            zones: vec![],
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("in {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let c: Self = toml::from_str(text)?;
        for (name, width) in [("width", c.width), ("search_width", c.search_width)] {
            ensure!((64..=7680).contains(&width), "{name} must be between 64 and 7680");
        }
        ensure!(c.fps > 0.0 && c.fps <= 120.0, "fps must be above 0 and at most 120");
        ensure!((0.0..=1.0).contains(&c.min_confidence), "min_confidence must be between 0 and 1");
        let [x, y, w, h] = c.region;
        ensure!(
            x >= 0.0 && y >= 0.0 && w > 0.0 && h > 0.0 && x + w <= 1.0 + 1e-4 && y + h <= 1.0 + 1e-4,
            "region must be x, y, width, height as fractions inside the picture"
        );
        for zone in &c.zones {
            ensure!(zone.points.len() >= 3, "zone {:?} needs at least 3 points", zone.name);
            ensure!(
                zone.points.iter().flatten().all(|v| (0.0..=1.0).contains(v)),
                "zone {:?}: points are fractions of the picture, from 0 to 1",
                zone.name
            );
        }
        Ok(c)
    }

    /// Name of the first zone that contains the point.
    pub fn zone_at(&self, x: f32, y: f32) -> Option<&str> {
        self.zones.iter().find(|z| z.contains(x, y)).map(|z| z.name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO_ZONES: &str = r#"
        [[zone]]
        name = "dealer"
        points = [[0.2, 0.0], [0.8, 0.0], [0.8, 0.4], [0.2, 0.4]]

        [[zone]]
        name = "corner"
        points = [[0.0, 1.0], [0.0, 0.5], [0.5, 1.0]]
    "#;

    #[test]
    fn an_empty_file_gives_the_defaults() {
        assert_eq!(Config::parse("").unwrap(), Config::default());
    }

    #[test]
    fn the_example_file_shows_the_real_defaults() {
        let example = Config::parse(include_str!("../cardeye.example.toml")).unwrap();
        assert_eq!(example.zones.len(), 3);
        assert_eq!(Config { zones: vec![], ..example }, Config::default());
    }

    #[test]
    fn a_point_belongs_to_the_zone_around_it() {
        let c = Config::parse(TWO_ZONES).unwrap();
        assert_eq!(c.zone_at(0.5, 0.2), Some("dealer"));
        assert_eq!(c.zone_at(0.1, 0.8), Some("corner"));
        assert_eq!(c.zone_at(0.4, 0.6), None, "outside the slanted edge");
        assert_eq!(c.zone_at(0.9, 0.9), None);
    }

    #[test]
    fn a_misspelled_setting_is_an_error() {
        let error = format!("{:#}", Config::parse("min_confidense = 0.5").unwrap_err());
        assert!(error.contains("min_confidense"), "{error}");
    }

    #[test]
    fn settings_that_cannot_work_are_errors() {
        for bad in [
            "width = 0",
            "search_width = 0",
            "fps = 0.0",
            "min_confidence = 1.5",
            "region = [0.5, 0.0, 0.6, 1.0]",
            "region = [0.0, 0.0, 0.0, 1.0]",
            "[[zone]]\nname = \"a\"\npoints = [[0.0, 0.0], [1.0, 1.0]]",
            "[[zone]]\nname = \"a\"\npoints = [[0.0, 0.0], [640.0, 0.0], [640.0, 480.0]]",
        ] {
            assert!(Config::parse(bad).is_err(), "{bad:?} was accepted");
        }
    }
}
