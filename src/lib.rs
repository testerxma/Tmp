//! Reads playing cards from a camera, a live stream or a recording.
//!
//! ```no_run
//! use cardeye::{CardEye, capture::{Capture, CaptureOptions, Source}, config::Config};
//!
//! # fn main() -> anyhow::Result<()> {
//! let config = Config::default();
//! let options = CaptureOptions { width: config.width, fps: config.fps, camera_size: None };
//! let mut frames = Capture::open(Source::Camera("/dev/video0".into()), options)?;
//! let mut eye = CardEye::new(config)?;
//! while let Some(frame) = frames.next_frame()? {
//!     for event in eye.process(&frame)? {
//!         println!("{:?} {}", event.event, event.card);
//!     }
//! }
//! # Ok(())
//! # }
//! ```

pub mod capture;
pub mod card;
pub mod closer;
pub mod config;
pub mod deck;
pub mod decode;
pub mod detector;
pub mod draw;
pub mod event;
pub mod readers;
pub mod reading;
pub mod tracker;
pub mod view;

use anyhow::Result;

use capture::Frame;
use closer::Memory;
use config::Config;
use decode::Detection;
use detector::{Care, Detector};
use event::Event;
use tracker::{Sighting, Tracked, Tracker};

/// Closer looks at cards in one frame of a video. More would take too long.
const LOOKS: usize = 4;

/// The whole reader: pictures in, card events out.
pub struct CardEye {
    config: Config,
    detector: Detector,
    tracker: Tracker,
    seen: Vec<Detection>,
    frames: u64,
    memory: Memory,
}

impl CardEye {
    pub fn new(config: Config) -> Result<Self> {
        Ok(Self {
            detector: Detector::new(config.min_confidence, config.search_width)?,
            tracker: Tracker::new(config.tracker.clone()),
            seen: vec![],
            frames: 0,
            memory: Memory::default(),
            config,
        })
    }

    /// Reads the next frame of a video. Frames must come in order of time.
    pub fn process(&mut self, frame: &Frame) -> Result<Vec<Event>> {
        // Four views a quarter turn apart, other ones for each frame.
        let turn = (self.frames % 4) as f32 * 22.5;
        let angles = [turn, turn + 90.0, turn + 180.0, turn + 270.0];
        self.frames += 1;
        let tracker = &self.tracker;
        self.seen = self.detector.detect(
            frame,
            self.config.region,
            Care { angles: &angles, cards: LOOKS },
            |card| tracker.knows(&Sighting::from(card)),
            &mut self.memory,
        )?;
        let sightings: Vec<_> = self.seen.iter().map(Sighting::from).collect();
        let changes = self.tracker.update(frame.time, &sightings);
        Ok(event::events(&self.config, (frame.width, frame.height), frame.time, &changes, &self.tracker.cards()))
    }

    /// What was read in the last frame, before any tracking.
    pub fn seen(&self) -> &[Detection] {
        &self.seen
    }

    /// Cards on the table, in pixels of the last frame.
    pub fn cards(&self) -> Vec<Tracked> {
        self.tracker.cards()
    }

    pub fn config(&self) -> &Config {
        &self.config
    }
}

impl From<&Detection> for Sighting {
    fn from(d: &Detection) -> Self {
        Self {
            card: d.card,
            x: d.x,
            y: d.y,
            size: d.size,
            confidence: d.confidence,
            proven: d.proven,
            corners: d.corners.clone(),
        }
    }
}
