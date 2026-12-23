//! Stopping the program must not leave `ffmpeg` behind: it would keep the camera or the port,
//! and the next start would fail.
#![cfg(unix)]

use std::net::UdpSocket;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(10);

fn within(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < limit {
        if done() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn signal(name: &str, program: &Child) {
    let status = Command::new("kill").args([&format!("-{name}"), &program.id().to_string()]).status().unwrap();
    assert!(status.success());
}

#[test]
fn a_stopped_program_frees_its_source() {
    for name in ["TERM", "INT"] {
        let address = UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let is_free = || UdpSocket::bind(address).is_ok();
        let mut program = Command::new(env!("CARGO_BIN_EXE_cardeye"))
            .args(["run", "--stream", &format!("udp://{address}")])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        let listening = within(WAIT, || !is_free());
        signal(name, &program);
        let ended = within(WAIT, || program.try_wait().unwrap().is_some());
        let freed = within(WAIT, is_free);
        let _ = program.kill();
        let status = program.wait().unwrap();
        if !freed {
            // Only an ffmpeg started by this test has this address in its command line.
            let _ = Command::new("pkill").args(["-f", &format!("udp://{address}")]).status();
        }
        assert!(listening, "the stream was never opened");
        assert!(ended, "SIG{name} does not end the program");
        assert!(freed, "ffmpeg still holds the address after SIG{name}");
        assert!(status.success(), "stopping on request is not a failure: {status}");
    }
}
