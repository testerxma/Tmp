//! Frames from a camera, a live stream or a recording, decoded by `ffmpeg`.
//!
//! Live sources never build up delay: when reading cards is slower than the
//! camera, older frames are skipped. Recordings are read frame by frame.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail, ensure};

/// A live source that is silent for this long is reopened.
const SILENCE: Duration = Duration::from_secs(10);
/// Pause before reopening a live source.
const RETRY: Duration = Duration::from_millis(500);
/// Decoded frames waiting to be analysed when reading a recording.
const BACKLOG: usize = 4;

/// An RGB picture, 8 bits per channel, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// Seconds since the start of the recording, or since a live source was opened.
    pub time: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// A camera plugged into this computer, by its system name.
    Camera(String),
    /// A live stream address (rtsp, rtmp, srt, udp, http...).
    Stream(String),
    /// A recorded video.
    File(PathBuf),
}

#[derive(Clone, Debug)]
pub struct CaptureOptions {
    /// Wider frames are made this wide.
    pub width: u32,
    /// Frames per second to read.
    pub fps: f32,
    /// Resolution to ask of a camera, e.g. `1920x1080`.
    pub camera_size: Option<String>,
}

#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
enum Os {
    Linux,
    Mac,
    Windows,
}

const OS: Os = if cfg!(target_os = "windows") {
    Os::Windows
} else if cfg!(target_os = "macos") {
    Os::Mac
} else {
    Os::Linux
};

fn ffmpeg_args(source: &Source, options: &CaptureOptions, os: Os) -> Vec<String> {
    let mut args: Vec<String> = ["-nostdin", "-hide_banner", "-loglevel", "error"].map(String::from).to_vec();
    let mut add = |more: &[&str]| args.extend(more.iter().map(|s| s.to_string()));
    match source {
        Source::Camera(name) => {
            if let Some(size) = &options.camera_size {
                add(&["-video_size", size]);
                // Webcams reach HD at full speed only in MJPEG.
                match os {
                    Os::Linux => add(&["-input_format", "mjpeg"]),
                    Os::Windows => add(&["-vcodec", "mjpeg"]),
                    Os::Mac => {}
                }
            }
            match os {
                Os::Linux => add(&["-f", "v4l2", "-i", name]),
                Os::Mac => add(&["-f", "avfoundation", "-framerate", "30", "-i", name]),
                Os::Windows => add(&["-f", "dshow", "-i", &format!("video={name}")]),
            }
        }
        Source::Stream(url) => {
            // Not `-fflags nobuffer`: it throws away the start of the stream, up to the next key frame.
            // Left alone, ffmpeg studies a stream for five seconds before it shows anything.
            add(&["-flags", "low_delay", "-analyzeduration", "1000000"]);
            if url.starts_with("rtsp") {
                add(&["-rtsp_transport", "tcp"]);
            }
            add(&["-i", url]);
        }
        Source::File(path) => add(&["-i", &path.to_string_lossy()]),
    }
    let filter = format!("fps={},scale='min(iw,{})':-2", options.fps, options.width);
    add(&["-vf", &filter, "-an", "-f", "image2pipe", "-c:v", "ppm", "-"]);
    args
}

/// Reads one binary PPM picture, or `None` at the end of the stream.
fn read_ppm(input: &mut impl BufRead) -> Result<Option<Frame>> {
    if input.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut fields = [String::new(), String::new(), String::new(), String::new()];
    for field in &mut fields {
        for byte in input.by_ref().bytes() {
            let byte = byte?;
            if byte.is_ascii_whitespace() {
                break;
            }
            field.push(byte as char);
            ensure!(field.len() < 12, "ffmpeg sent something that is not a picture");
        }
    }
    ensure!(fields[0] == "P6" && fields[3] == "255", "unexpected picture header {fields:?}");
    let (width, height): (usize, usize) = (fields[1].parse()?, fields[2].parse()?);
    let mut rgb = vec![0; width * height * 3];
    input.read_exact(&mut rgb).context("picture cut short")?;
    Ok(Some(Frame { width, height, rgb, time: 0.0 }))
}

/// Shared between the thread that reads `ffmpeg` and whoever wants frames.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    frames: VecDeque<Frame>,
    ffmpeg: Option<Child>,
    /// Set once no more frames will come, with the reason if it is a failure.
    over: Option<Option<String>>,
    stopped: bool,
}

impl State {
    fn stop_ffmpeg(&mut self) {
        if let Some(child) = &mut self.ffmpeg {
            let _ = child.kill();
        }
    }
}

impl Shared {
    fn stop(&self) {
        let mut state = self.state.lock().unwrap();
        state.stopped = true;
        state.stop_ffmpeg();
        drop(state);
        self.changed.notify_all();
    }
}

pub struct Capture {
    shared: Arc<Shared>,
    reader: Option<JoinHandle<()>>,
    live: bool,
}

impl Capture {
    pub fn open(source: Source, options: CaptureOptions) -> Result<Self> {
        let live = !matches!(source, Source::File(_));
        let shared = Arc::new(Shared::default());
        let theirs = shared.clone();
        let reader = std::thread::Builder::new().name("capture".into()).spawn(move || {
            let result = read_source(&theirs, &source, &options, live);
            theirs.state.lock().unwrap().over = Some(result.err().map(|e| format!("{e:#}")));
            theirs.changed.notify_all();
        })?;
        Ok(Self { shared, reader: Some(reader), live })
    }

    /// Ends the capture from another thread: `next_frame` then returns `None`.
    pub fn stopper(&self) -> impl Fn() + Send + 'static {
        let shared = self.shared.clone();
        move || shared.stop()
    }

    /// Waits for the next frame. `None` when a recording is over or the capture was stopped.
    pub fn next_frame(&mut self) -> Result<Option<Frame>> {
        let mut state = self.shared.state.lock().unwrap();
        loop {
            if state.stopped {
                return Ok(None);
            }
            if let Some(frame) = state.frames.pop_front() {
                self.shared.changed.notify_all();
                return Ok(Some(frame));
            }
            match &state.over {
                Some(None) => return Ok(None),
                Some(Some(reason)) => return Err(anyhow!("{reason}")),
                None => {}
            }
            let (next, waited) = self.shared.changed.wait_timeout(state, SILENCE).unwrap();
            state = next;
            if waited.timed_out() && self.live {
                state.stop_ffmpeg(); // the reader notices and reopens the source
            }
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.shared.stop();
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// Runs `ffmpeg` until the recording ends; for live sources, again and again.
fn read_source(shared: &Shared, source: &Source, options: &CaptureOptions, live: bool) -> Result<()> {
    let start = Instant::now();
    let mut frames = 0u64;
    loop {
        let before = frames;
        let result = run_ffmpeg(shared, source, options, |frame| {
            frame.time = if live { start.elapsed().as_secs_f64() } else { frames as f64 / options.fps as f64 };
            frames += 1;
            live
        });
        if shared.state.lock().unwrap().stopped {
            return Ok(());
        }
        // A live source that never worked is a wrong name or address, not a bad connection.
        if !live || (frames == 0 && before == 0) {
            result?;
            ensure!(frames > 0, "no pictures in {source:?}");
            return Ok(());
        }
        let reason = result.err().map(|e| format!(": {e:#}")).unwrap_or_default();
        eprintln!("cardeye: live source stopped, opening it again{reason}");
        std::thread::sleep(RETRY);
    }
}

/// One run of `ffmpeg`. `stamp` sets the time of each frame and tells whether it is live.
fn run_ffmpeg(
    shared: &Shared,
    source: &Source,
    options: &CaptureOptions,
    mut stamp: impl FnMut(&mut Frame) -> bool,
) -> Result<()> {
    let mut child = Command::new("ffmpeg")
        .args(ffmpeg_args(source, options, OS))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("cannot start ffmpeg, is it installed and in PATH?")?;
    let mut pictures = BufReader::with_capacity(1 << 20, child.stdout.take().expect("stdout is piped"));
    let mut stderr = child.stderr.take().expect("stderr is piped");
    let messages = std::thread::spawn(move || {
        // Keeps the end only: a poor stream can complain for hours.
        let (mut tail, mut chunk) = (vec![], [0; 1024]);
        while let Ok(n @ 1..) = stderr.read(&mut chunk) {
            tail.extend_from_slice(&chunk[..n]);
            tail.drain(..tail.len().saturating_sub(2000));
        }
        String::from_utf8_lossy(&tail).trim().to_string()
    });
    {
        let mut state = shared.state.lock().unwrap();
        state.ffmpeg = Some(child);
        if state.stopped {
            state.stop_ffmpeg();
        }
    }

    let read = loop {
        let mut frame = match read_ppm(&mut pictures) {
            Ok(Some(frame)) => frame,
            Ok(None) => break Ok(()),
            Err(e) => break Err(e),
        };
        let live = stamp(&mut frame);
        let mut state = shared.state.lock().unwrap();
        if live {
            state.frames.clear();
        }
        while state.frames.len() >= BACKLOG && !state.stopped {
            state = shared.changed.wait(state).unwrap();
        }
        if state.stopped {
            break Ok(());
        }
        state.frames.push_back(frame);
        shared.changed.notify_all();
    };

    let mut child = shared.state.lock().unwrap().ffmpeg.take().expect("only this function takes it");
    if read.is_err() || shared.state.lock().unwrap().stopped {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let messages = messages.join().unwrap_or_default();
    if !status.success() {
        bail!("ffmpeg: {}", if messages.is_empty() { status.to_string() } else { messages });
    }
    read
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;
    use std::time::{Duration, Instant};

    fn options() -> CaptureOptions {
        CaptureOptions { width: 320, fps: 10.0, camera_size: None }
    }

    /// A video file made for one test, removed afterwards.
    struct Video(PathBuf);

    impl Video {
        fn new(name: &str, secs: u32) -> Self {
            let path = std::env::temp_dir().join(format!("cardeye-{}-{name}.mp4", std::process::id()));
            let status = Command::new("ffmpeg")
                .args(["-loglevel", "error", "-y", "-f", "lavfi", "-i"])
                .arg(format!("testsrc=size=640x360:rate=30:duration={secs}"))
                .arg(&path)
                .status()
                .expect("these tests need ffmpeg");
            assert!(status.success());
            Self(path)
        }
    }

    impl Drop for Video {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn each_system_opens_its_camera_its_own_way() {
        let camera = Source::Camera("USB Cam".into());
        let input = |os| {
            let args = ffmpeg_args(&camera, &options(), os).join(" ");
            args.split(" -vf ").next().unwrap().to_string()
        };
        assert!(input(Os::Linux).ends_with("-f v4l2 -i USB Cam"));
        assert!(input(Os::Mac).ends_with("-f avfoundation -framerate 30 -i USB Cam"));
        assert!(input(Os::Windows).ends_with("-f dshow -i video=USB Cam"));
    }

    #[test]
    fn a_requested_camera_size_comes_before_the_input() {
        let wanted = CaptureOptions { camera_size: Some("1920x1080".into()), ..options() };
        let args = ffmpeg_args(&Source::Camera("0".into()), &wanted, Os::Windows);
        let position = |s: &str| args.iter().position(|a| a == s).unwrap();
        assert!(position("-video_size") < position("-i"));
        assert_eq!(args[position("-video_size") + 1], "1920x1080");
    }

    #[test]
    fn pictures_are_read_back_to_back() {
        let bytes = b"P6\n2 1\n255\nabcdefP6\n1 1\n255\nxyz";
        let mut input = &bytes[..];
        let first = read_ppm(&mut input).unwrap().unwrap();
        assert_eq!((first.width, first.height, &first.rgb[..]), (2, 1, &b"abcdef"[..]));
        assert_eq!(read_ppm(&mut input).unwrap().unwrap().rgb, b"xyz");
        assert!(read_ppm(&mut input).unwrap().is_none());
    }

    #[test]
    fn a_picture_cut_short_is_an_error() {
        assert!(read_ppm(&mut &b"P6\n2 1\n255\nabc"[..]).is_err());
    }

    #[test]
    fn a_recording_is_read_completely_with_its_own_clock() {
        let video = Video::new("complete", 2);
        let mut capture = Capture::open(Source::File(video.0.clone()), options()).unwrap();
        let mut times = vec![];
        while let Some(frame) = capture.next_frame().unwrap() {
            assert_eq!((frame.width, frame.height, frame.rgb.len()), (320, 180, 320 * 180 * 3));
            times.push(frame.time);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(times.len(), 20, "{times:?}");
        assert!((times[19] - 1.9).abs() < 1e-3, "{times:?}");
    }

    #[test]
    fn a_small_picture_is_not_enlarged() {
        let video = Video::new("small", 1);
        let wide = CaptureOptions { width: 1920, ..options() };
        let frame = Capture::open(Source::File(video.0.clone()), wide).unwrap().next_frame().unwrap().unwrap();
        assert_eq!((frame.width, frame.height), (640, 360));
    }

    #[test]
    fn a_missing_recording_says_so() {
        let mut capture = Capture::open(Source::File("/no/such/video.mp4".into()), options()).unwrap();
        let error = capture.next_frame().unwrap_err().to_string();
        assert!(error.contains("No such file"), "{error}");
    }

    #[test]
    fn a_live_source_skips_what_was_missed() {
        let video = Video::new("skip", 3);
        // `-re` plays the file at its natural speed, like a stream.
        let port = 20000 + std::process::id() % 20000;
        let url = format!("udp://127.0.0.1:{port}");
        let mut sender = Command::new("ffmpeg")
            .args(["-loglevel", "quiet", "-re", "-stream_loop", "-1", "-i"])
            .arg(&video.0)
            .args(["-g", "15", "-f", "mpegts", &url])
            .spawn()
            .unwrap();
        let opened = Instant::now();
        let mut capture = Capture::open(Source::Stream(url), options()).unwrap();
        let first = capture.next_frame().unwrap().unwrap();
        let blind = opened.elapsed();
        std::thread::sleep(Duration::from_secs(1));
        let waited = Instant::now();
        let second = capture.next_frame().unwrap().unwrap();
        let _ = sender.kill();
        let _ = sender.wait();
        assert!(blind < Duration::from_secs(4), "cards dealt while a stream opens are missed: {blind:?}");
        assert!(waited.elapsed() < Duration::from_millis(300));
        assert!(second.time - first.time > 0.7, "{} then {}", first.time, second.time);
    }

    #[test]
    fn a_live_source_that_drops_is_opened_again() {
        // A short file opened as a stream ends after a moment, like a lost connection.
        let video = Video::new("reopen", 1);
        let mut capture = Capture::open(Source::Stream(video.0.to_str().unwrap().into()), options()).unwrap();
        let start = capture.next_frame().unwrap().unwrap().time;
        let mut last = start;
        while last - start < 1.5 {
            last = capture.next_frame().unwrap().expect("a live source has no end").time;
        }
    }
}
