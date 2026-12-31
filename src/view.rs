//! Pieces of the picture, turned and scaled the way a network wants to see them.

use crate::capture::Frame;
use crate::decode::PADDING;

/// A rectangle anywhere in the picture, at any angle.
#[derive(Clone, Debug, PartialEq)]
pub struct View {
    /// What is in the middle of the view.
    pub center: (f32, f32),
    /// Where one pixel to the right in the view leads in the picture.
    pub right: (f32, f32),
    pub width: usize,
    pub height: usize,
}

impl View {
    pub fn vector_to_frame(&self, (x, y): (f32, f32)) -> (f32, f32) {
        (x * self.right.0 - y * self.right.1, x * self.right.1 + y * self.right.0)
    }

    pub fn to_frame(&self, (x, y): (f32, f32)) -> (f32, f32) {
        let (x, y) = self.vector_to_frame((x - self.width as f32 / 2.0, y - self.height as f32 / 2.0));
        (self.center.0 + x, self.center.1 + y)
    }

    /// Values a network needs for this view, three for each pixel.
    pub fn values(&self) -> usize {
        3 * self.width * self.height
    }

    /// Fills `input` with this view, one plane per colour. Outside `region`
    /// (x, y, width, height in pixels) there is nothing to see.
    pub fn cut(&self, input: &mut [f32], frame: &Frame, region: [usize; 4]) {
        // Where the picture is made smaller, several of its pixels go into one.
        let samples = self.right.0.hypot(self.right.1).ceil().max(1.0) as usize;
        let share = 1.0 / (samples * samples) as f32;
        let part = |k: usize| (k as f32 + 0.5) / samples as f32;
        let within: Vec<_> =
            (0..samples * samples).map(|i| self.vector_to_frame((part(i % samples), part(i / samples)))).collect();
        let plane = self.width * self.height;
        input.fill(0.0);
        let (red, rest) = input.split_at_mut(plane);
        let (green, blue) = rest.split_at_mut(plane);
        for row in 0..self.height {
            let start = self.to_frame((0.0, row as f32));
            let line = row * self.width..(row + 1) * self.width;
            let pixels = red[line.clone()].iter_mut().zip(&mut green[line.clone()]).zip(&mut blue[line]);
            for (col, ((r, g), b)) in pixels.enumerate() {
                let (x, y) = (start.0 + col as f32 * self.right.0, start.1 + col as f32 * self.right.1);
                for (dx, dy) in &within {
                    let color = sample(frame, region, (x + dx, y + dy));
                    *r += color[0] * share;
                    *g += color[1] * share;
                    *b += color[2] * share;
                }
            }
        }
    }
}

/// Cuts out all `views`, which are of the same size, one after the other, on all cores.
pub fn cut_all(views: &[View], input: &mut Vec<f32>, frame: &Frame, region: [usize; 4]) {
    let size = views.first().map_or(0, View::values);
    input.resize(views.len() * size, 0.0);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let share = views.len().div_ceil(cores).max(1);
    std::thread::scope(|threads| {
        for (views, input) in views.chunks(share).zip(input.chunks_mut((share * size).max(1))) {
            threads.spawn(move || {
                views.iter().zip(input.chunks_exact_mut(size)).for_each(|(v, input)| v.cut(input, frame, region));
            });
        }
    });
}

/// Colour at a point, blended from the four pixels around it.
#[inline]
fn sample(frame: &Frame, [left, top, width, height]: [usize; 4], (x, y): (f32, f32)) -> [f32; 3] {
    let (x, y) = (x - left as f32, y - top as f32);
    if !(x >= 0.0 && y >= 0.0 && x < width as f32 && y < height as f32) {
        return [PADDING; 3];
    }
    let (x, y) = ((x - 0.5).clamp(0.0, (width - 1) as f32), (y - 0.5).clamp(0.0, (height - 1) as f32));
    // `as i32` is much faster than `as usize`.
    let (col, row) = (x as i32 as usize, y as i32 as usize);
    let (fx, fy) = (x - col as f32, y - row as f32);
    let (right, down) = (if col + 1 < width { 3 } else { 0 }, if row + 1 < height { frame.width * 3 } else { 0 });
    let first = ((top + row) * frame.width + left + col) * 3;
    let upper = &frame.rgb[first..first + right + 3];
    let lower = &frame.rgb[first + down..first + down + right + 3];
    std::array::from_fn(|c| {
        let blend = |line: &[u8]| line[c] as f32 * (1.0 - fx) + line[right + c] as f32 * fx;
        blend(upper) * (1.0 - fy) + blend(lower) * fy
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Black, but for a white square of 10 pixels around (50, 30).
    fn picture() -> Frame {
        let white = |x: i32, y: i32| (45..55).contains(&x) && (25..35).contains(&y);
        let rgb = (0..60 * 100).flat_map(|i| [if white(i % 100, i / 100) { 255 } else { 0 }; 3]).collect();
        Frame { width: 100, height: 60, rgb, time: 0.0 }
    }

    #[test]
    fn a_view_is_cut_out_of_the_picture() {
        for (right, name) in [((0.25, 0.0), "enlarged"), ((0.0, 0.25), "turned"), ((2.0, 0.0), "made smaller")] {
            let v = View { center: (50.0, 30.0), right, width: 40, height: 60 };
            let mut input = vec![7.0; v.values()];
            v.cut(&mut input, &picture(), [0, 0, 100, 60]);
            let scale: f32 = right.0 + right.1;
            let at = |dy: f32| input[(30.0 + dy / scale) as usize * 40 + 20];
            assert_eq!(at(3.0), 255.0, "inside the square, {name}");
            assert_eq!(at(7.0), 0.0, "beside the square, {name}");
        }
    }

    #[test]
    fn nothing_outside_the_region_is_seen() {
        let v = View { center: (50.0, 30.0), right: (1.0, 0.0), width: 20, height: 20 };
        let mut input = vec![0.0; v.values()];
        v.cut(&mut input, &picture(), [50, 0, 50, 60]);
        let middle = 10 * 20 + 10;
        assert_eq!((input[middle - 2], input[middle + 2]), (PADDING, 255.0));
    }

    #[test]
    fn many_views_are_cut_out_like_single_ones() {
        let view = |i: usize| View { center: (40.0 + i as f32, 30.0), right: (0.5, 0.1), width: 20, height: 30 };
        for count in [1, 2, 7, 40] {
            let views: Vec<_> = (0..count).map(view).collect();
            let mut together = vec![7.0; 3];
            cut_all(&views, &mut together, &picture(), [0, 0, 100, 60]);
            let mut single = vec![0.0; views[0].values()];
            assert_eq!(together.len(), count * single.len());
            for (view, part) in views.iter().zip(together.chunks_exact(single.len())) {
                view.cut(&mut single, &picture(), [0, 0, 100, 60]);
                assert_eq!(part, single);
            }
        }
    }
}
