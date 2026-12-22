//! Finds the cards in one picture with the bundled neural network.

use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::TensorRef;

use crate::capture::Frame;
use crate::decode::{self, CHANNELS, Detection};

/// Trained by the scripts in `training/`, and built into the program.
const MODEL: &[u8] = include_bytes!("../models/cards.onnx");
/// The network halves its input four times.
const MULTIPLE: usize = 16;
/// Colour outside the picture: the value the network treats as zero.
const PADDING: f32 = 128.0;

pub struct Detector {
    session: Session,
    input: Vec<f32>,
    min_confidence: f32,
}

impl Detector {
    pub fn new(min_confidence: f32) -> Result<Self> {
        let environment = ort::init().with_telemetry(false).build().context("cannot start ONNX Runtime")?;
        let session =
            Session::builder(&environment)?.commit_from_memory(MODEL).context("cannot load the card model")?;
        Ok(Self { session, input: vec![], min_confidence })
    }

    /// Cards inside `region` (x, y, width, height as fractions), in frame pixels.
    pub fn detect(&mut self, frame: &Frame, region: [f32; 4]) -> Result<Vec<Detection>> {
        let area = pixels(frame, region);
        let (width, height) = (area.width.next_multiple_of(MULTIPLE), area.height.next_multiple_of(MULTIPLE));
        fill_input(&mut self.input, frame, &area, width, height);
        let tensor = TensorRef::from_array_view(([1, 3, height, width], &self.input[..]))?;
        let outputs = self.session.run(ort::inputs![tensor])?;
        let (shape, cells) = outputs[0].try_extract_tensor::<f32>()?;
        anyhow::ensure!(shape.len() == 4 && shape[1] == CHANNELS as i64, "unexpected network output {shape:?}");
        let corners = decode::corners(cells, shape[2] as usize, shape[3] as usize, self.min_confidence);
        let mut cards = decode::merge(corners);
        for card in &mut cards {
            card.x += area.x as f32;
            card.y += area.y as f32;
            for corner in &mut card.corners {
                *corner = (corner.0 + area.x as f32, corner.1 + area.y as f32);
            }
        }
        Ok(cards)
    }
}

#[derive(Debug, PartialEq)]
struct Area {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

fn pixels(frame: &Frame, [x, y, w, h]: [f32; 4]) -> Area {
    let span = |start: f32, length: f32, size: usize| {
        let first = ((start * size as f32) as usize).min(size - 1);
        let count = (length * size as f32).round() as usize;
        (first, count.clamp(1, size - first))
    };
    let ((x, width), (y, height)) = (span(x, w, frame.width), span(y, h, frame.height));
    Area { x, y, width, height }
}

/// Interleaved bytes to one plane per colour, padded to `width` x `height`.
fn fill_input(input: &mut Vec<f32>, frame: &Frame, area: &Area, width: usize, height: usize) {
    input.clear();
    input.resize(3 * width * height, PADDING);
    let (red, rest) = input.split_at_mut(width * height);
    let (green, blue) = rest.split_at_mut(width * height);
    for row in 0..area.height {
        let from = ((area.y + row) * frame.width + area.x) * 3;
        let line = &frame.rgb[from..from + area.width * 3];
        for (col, p) in line.chunks_exact(3).enumerate() {
            let to = row * width + col;
            (red[to], green[to], blue[to]) = (p[0] as f32, p[1] as f32, p[2] as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_region_is_cut_out_and_padded() {
        // 4x2 picture whose red channel counts the pixels.
        let rgb = (0..8u8).flat_map(|i| [i, 100, 200]).collect();
        let frame = Frame { width: 4, height: 2, rgb, time: 0.0 };
        let area = pixels(&frame, [0.5, 0.5, 0.5, 0.5]);
        assert_eq!(area, Area { x: 2, y: 1, width: 2, height: 1 });
        let mut input = vec![];
        fill_input(&mut input, &frame, &area, 3, 2);
        assert_eq!(input[..6], [6.0, 7.0, PADDING, PADDING, PADDING, PADDING]);
        assert_eq!(input[6..8], [100.0, 100.0]);
        assert_eq!(input[12..14], [200.0, 200.0]);
    }

    #[test]
    fn a_region_up_to_the_edge_stays_inside_the_picture() {
        let frame = Frame { width: 1279, height: 719, rgb: vec![], time: 0.0 };
        for region in [[0.0, 0.0, 1.0, 1.0], [0.333, 0.777, 0.667, 0.223], [0.999, 0.999, 0.001, 0.001]] {
            let a = pixels(&frame, region);
            assert!(a.width > 0 && a.height > 0 && a.x + a.width <= 1279 && a.y + a.height <= 719, "{a:?}");
        }
    }
}
