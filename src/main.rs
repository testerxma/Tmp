use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};

use cardeye::CardEye;
use cardeye::capture::{Capture, CaptureOptions, Frame, Source};
use cardeye::config::Config;
use cardeye::deck::DeckCheck;
use cardeye::detector::{Care, Detector};
use cardeye::draw::annotate;
use cardeye::event::Event;
use cardeye::tracker::Change;

/// Reads playing cards from a camera, a live stream or a recording.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Follow a table and write one JSON line for every change
    Run(Run),
    /// Check camera, light and deck: show each of the 52 cards once, and see which ones are not read right
    Deck(Watch),
    /// Read single photos, to check the deck, the light and the camera distance
    Image {
        #[arg(required = true)]
        files: Vec<PathBuf>,
        #[arg(long)]
        config: Option<PathBuf>,
        /// Width at which the photos are analysed, instead of the configured one
        #[arg(long)]
        width: Option<u32>,
    },
    /// List the cameras of this computer
    Devices,
}

#[derive(Args)]
struct Run {
    #[command(flatten)]
    watch: Watch,
    /// Write the events here instead of the standard output
    #[arg(long)]
    output: Option<PathBuf>,
    /// Save a video with the readings drawn on it
    #[arg(long)]
    annotate: Option<PathBuf>,
}

/// What to watch, and how.
#[derive(Args)]
struct Watch {
    #[command(flatten)]
    source: SourceArgs,
    /// Settings: zones, region, speed, thresholds
    #[arg(long)]
    config: Option<PathBuf>,
    /// Resolution to ask of the camera, e.g. 1920x1080
    #[arg(long, requires = "camera")]
    camera_size: Option<String>,
    /// Save the video that was read, with nothing drawn on it
    #[arg(long)]
    record: Option<PathBuf>,
    /// Show the video with the readings drawn on it in a window (needs ffplay)
    #[arg(long)]
    preview: bool,
}

#[derive(Args)]
#[group(required = true, multiple = false)]
struct SourceArgs {
    /// Camera name as shown by `cardeye devices`
    #[arg(long)]
    camera: Option<String>,
    /// Address of a live stream (rtmp, rtsp, srt, udp, http)
    #[arg(long)]
    stream: Option<String>,
    /// Recorded video
    #[arg(long)]
    file: Option<PathBuf>,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Task::Run(args) => run(args),
        Task::Deck(args) => deck(args),
        Task::Image { files, config, width } => image(files, config, width),
        Task::Devices => devices(),
    }
}

fn load(config: Option<PathBuf>) -> Result<Config> {
    config.map_or_else(|| Ok(Config::default()), |path| Config::load(&path))
}

fn run(args: Run) -> Result<()> {
    let mut out: Box<dyn Write> = match &args.output {
        Some(path) => {
            Box::new(BufWriter::new(File::create(path).with_context(|| format!("cannot write {}", path.display()))?))
        }
        None => Box::new(std::io::stdout().lock()),
    };
    watch(args.watch, args.annotate, |event, _| {
        serde_json::to_writer(&mut out, &event)?;
        writeln!(out)?;
        out.flush()?;
        Ok(true)
    })
}

fn deck(args: Watch) -> Result<()> {
    println!("Show each of the 52 cards once, one after the other or several together. Ctrl+C ends the check.");
    let (mut check, mut height) = (DeckCheck::default(), 0);
    watch(args, None, |event, frame| {
        check.take(event);
        height = frame.height;
        if matches!(event.event, Change::CardAdded | Change::CardUnclear | Change::CardCorrected) {
            let doubt = if event.event == Change::CardUnclear { "?" } else { "" };
            println!("{:>4}{doubt:1}  {} of 52", event.card.to_string(), check.count());
        }
        Ok(check.count() < 52)
    })?;
    println!("\n{}", check.report(height));
    Ok(())
}

/// Follows a video until it ends, the user stops it, or `each` returns false for an event.
fn watch(args: Watch, annotated: Option<PathBuf>, mut each: impl FnMut(&Event, &Frame) -> Result<bool>) -> Result<()> {
    let config = load(args.config)?;
    let source = match (args.source.camera, args.source.stream, args.source.file) {
        (Some(name), _, _) => Source::Camera(name),
        (_, Some(url), _) => Source::Stream(url),
        (_, _, Some(path)) => Source::File(path),
        _ => unreachable!("clap requires one of them"),
    };
    let live = !matches!(source, Source::File(_));
    let options = CaptureOptions { width: config.width, fps: config.fps, camera_size: args.camera_size };
    let mut frames = Capture::open(source, options)?;
    // Without this a stopped program leaves ffmpeg running, which keeps the camera or the port.
    let (stop, asked) = (frames.stopper(), AtomicBool::new(false));
    ctrlc::set_handler(move || {
        if asked.swap(true, Ordering::Relaxed) {
            std::process::exit(130); // asked twice: it must be stuck
        }
        stop();
    })?;
    let mut eye = CardEye::new(config)?;
    let (mut plain, mut drawn): (Vec<VideoSink>, Vec<VideoSink>) = (vec![], vec![]);
    let (mut count, mut busy, mut more) = (0u32, Duration::ZERO, true);

    while more && let Some(mut frame) = frames.next_frame()? {
        let started = Instant::now();
        let events = eye.process(&frame)?;
        busy += started.elapsed();
        for event in &events {
            more &= each(event, &frame)?;
        }
        count += 1;
        if count == 50 && live {
            report_speed(busy / count, eye.config().fps);
        }
        if count == 1 {
            if let Some(path) = &args.record {
                plain.push(VideoSink::file(path, &frame, eye.config().fps, live)?);
            }
            if let Some(path) = &annotated {
                drawn.push(VideoSink::file(path, &frame, eye.config().fps, live)?);
            }
            if args.preview {
                drawn.push(VideoSink::window(&frame, eye.config().fps)?);
            }
        }
        // Closing the preview window must not stop the reading.
        plain.retain_mut(|sink| sink.write(&frame));
        if !drawn.is_empty() {
            annotate(&mut frame, &eye.config().zones, eye.seen(), &eye.cards());
            drawn.retain_mut(|sink| sink.write(&frame));
        }
    }
    eprintln!("cardeye: {count} frames read, {:.0} ms each", busy.as_secs_f64() * 1000.0 / count.max(1) as f64);
    plain.into_iter().chain(drawn).try_for_each(VideoSink::finish)
}

fn report_speed(each: Duration, fps: f32) {
    let possible = 1.0 / each.as_secs_f32();
    eprintln!("cardeye: {:.0} ms per frame", each.as_secs_f32() * 1000.0);
    if possible < fps {
        eprintln!(
            "cardeye: this computer manages {possible:.1} of the {fps} frames per second asked for, the rest is skipped"
        );
    }
}

fn image(files: Vec<PathBuf>, config: Option<PathBuf>, width: Option<u32>) -> Result<()> {
    let mut config = load(config)?;
    config.width = width.unwrap_or(config.width);
    let mut detector = Detector::new(config.min_confidence, config.search_width)?;
    let angles: Vec<f32> = (0..12).map(|i| i as f32 * 30.0).collect();
    for path in files {
        let options = CaptureOptions { width: config.width, fps: 25.0, camera_size: None };
        let frame = Capture::open(Source::File(path.clone()), options)?.next_frame()?.context("empty picture")?;
        let care = Care { angles: &angles, cards: 1000 };
        let mut cards = detector.detect(&frame, config.region, care, |_| false, &mut Default::default())?;
        cards.sort_by(|a, b| a.x.total_cmp(&b.x));
        let cards: Vec<_> = cards
            .iter()
            .map(|c| serde_json::json!({ "card": c.card, "x": c.x.round(), "y": c.y.round(), "size": c.size.round(), "confidence": c.confidence }))
            .collect();
        println!("{}", serde_json::json!({ "file": path, "cards": cards }));
    }
    Ok(())
}

fn devices() -> Result<()> {
    if cfg!(target_os = "linux") {
        let mut found: Vec<_> = std::fs::read_dir("/sys/class/video4linux").into_iter().flatten().flatten().collect();
        found.sort_by_key(|d| d.file_name());
        for device in &found {
            let name = std::fs::read_to_string(device.path().join("name")).unwrap_or_default();
            println!("/dev/{}  {}", device.file_name().to_string_lossy(), name.trim());
        }
        ensure!(!found.is_empty(), "no camera found");
        return Ok(());
    }
    // ffmpeg prints the list as messages and then fails, because nothing was opened.
    let format = if cfg!(windows) { ["dshow", "dummy"] } else { ["avfoundation", ""] };
    let list = Command::new("ffmpeg")
        .args(["-hide_banner", "-list_devices", "true", "-f", format[0], "-i", format[1]])
        .output()
        .context("cannot start ffmpeg, is it installed and in PATH?")?;
    print!("{}", String::from_utf8_lossy(&list.stderr));
    Ok(())
}

/// Raw frames piped into `ffmpeg` (a file) or `ffplay` (a window).
struct VideoSink {
    child: Child,
}

impl VideoSink {
    fn file(path: &PathBuf, frame: &Frame, fps: f32, live: bool) -> Result<Self> {
        let mut command = Command::new("ffmpeg");
        command.args(["-loglevel", "error", "-y"]);
        if live {
            // Frames may be skipped, so the clock decides how long each one stays.
            command.args(["-use_wallclock_as_timestamps", "1"]);
        }
        let size = format!("{}x{}", frame.width, frame.height);
        command.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &size, "-r", &fps.to_string(), "-i", "-"]);
        command.args(["-pix_fmt", "yuv420p"]).arg(path);
        Self::start(command)
    }

    fn window(frame: &Frame, fps: f32) -> Result<Self> {
        let mut command = Command::new("ffplay");
        let size = format!("{}x{}", frame.width, frame.height);
        command.args(["-loglevel", "error", "-window_title", "cardeye", "-fflags", "nobuffer", "-f", "rawvideo"]);
        command.args(["-pixel_format", "rgb24", "-video_size", &size, "-framerate", &fps.to_string(), "-i", "-"]);
        Self::start(command)
    }

    fn start(mut command: Command) -> Result<Self> {
        let program = command.get_program().to_string_lossy().into_owned();
        let child = command.stdin(Stdio::piped()).stdout(Stdio::null()).spawn();
        Ok(Self { child: child.with_context(|| format!("cannot start {program}"))? })
    }

    /// False once the other side is gone.
    fn write(&mut self, frame: &Frame) -> bool {
        self.child.stdin.as_mut().is_some_and(|pipe| pipe.write_all(&frame.rgb).is_ok())
    }

    fn finish(mut self) -> Result<()> {
        drop(self.child.stdin.take());
        let status = self.child.wait()?;
        ensure!(status.success(), "writing the annotated video failed ({status})");
        Ok(())
    }
}
