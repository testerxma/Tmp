//! `cardeye deck` on the first seconds of the rendered video, in which four cards are dealt.

use std::path::PathBuf;
use std::process::Command;

/// Removes the files of this test at the end.
struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn it_tells_which_cards_were_read_and_records_the_video() {
    let folder = Folder(std::env::temp_dir().join(format!("cardeye-deck-{}", std::process::id())));
    std::fs::create_dir_all(&folder.0).unwrap();
    let (short, recorded) = (folder.0.join("short.mp4"), folder.0.join("recorded.mp4"));
    let cut = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-t", "6.5", "-i", "tests/data/table.mp4", "-c", "copy"])
        .arg(&short)
        .status()
        .unwrap();
    assert!(cut.success());

    let check = |video: &PathBuf, more: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_cardeye"))
            .args(["deck", "--file"])
            .arg(video)
            .args(more)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let report = check(&short, &["--record", recorded.to_str().unwrap()]);
    // KH, 7S, 5D, and a 7S of another deck.
    assert!(report.contains("3 of 52 cards were read"), "{report}");
    assert!(report.contains("7S was read 2 times"), "{report}");
    assert!(check(&recorded, &[]).contains("3 of 52 cards were read"), "the recording shows the same");
}
