//! One request per flight tick. The hook owns the clock, SITL and actuator mapping.

mod input;
mod radio;
mod scenarios;

use input::{InputReader, Mode, Sticks};
use scenarios::Script;
use std::io::{self, Read, Write};

fn serve(
    mut input: impl Read,
    mut output: impl Write,
    mut sample: impl FnMut(u64) -> (Sticks, Mode),
) -> io::Result<()> {
    let mut tick = [0; 8];
    while input.read(&mut tick[..1])? != 0 {
        input.read_exact(&mut tick[1..])?;
        let (sticks, mode) = sample(u64::from_le_bytes(tick));
        for value in sticks {
            output.write_all(&value.to_le_bytes())?;
        }
        output.write_all(&[mode as u8])?;
        output.flush()?;
    }
    Ok(())
}

fn run() -> io::Result<()> {
    let input = io::stdin().lock();
    let output = io::BufWriter::new(io::stdout().lock());
    let name = std::env::var("ELODIN_RC_JET_SCRIPT").unwrap_or_default();
    if let Some(script) = Script::parse(&name)? {
        return serve(input, output, |tick| script.at(tick));
    }
    let mode1 = std::env::args().any(|arg| arg == "--mode1")
        || std::env::var("ELODIN_RC_JET_MODE").as_deref() == Ok("1");
    let mut devices = InputReader::new(mode1)?;
    serve(input, output, |tick| devices.read(tick))
}

// macOS has no PR_SET_PDEATHSIG; if the host dies abruptly, stdin hits EOF and
// launchd (ppid 1) adopts our sibling arduplane. Reap it only when orphaned.
#[cfg(target_os = "macos")]
fn reap_orphaned_arduplane() {
    use std::path::Path;
    use std::process::Command;
    use std::time::{Duration, Instant};

    let Ok(raw) = std::env::var("ELODIN_RC_JET_PEER_PID") else {
        return;
    };
    let Ok(pid) = raw.parse::<u32>() else {
        return;
    };
    let pid_str = pid.to_string();
    let deadline = Instant::now() + Duration::from_millis(250);
    loop {
        let Ok(out) = Command::new("/bin/ps")
            .args(["-p", &pid_str, "-o", "ppid=,comm="])
            .output()
        else {
            return;
        };
        let line = String::from_utf8_lossy(&out.stdout);
        let mut parts = line.trim().splitn(2, char::is_whitespace);
        let (Some(ppid), Some(comm)) = (parts.next(), parts.next()) else {
            return;
        };
        if Path::new(comm.trim()).file_name().and_then(|n| n.to_str()) != Some("arduplane") {
            return;
        }
        if ppid == "1" {
            let _ = Command::new("/bin/kill").args(["-9", &pid_str]).status();
            return;
        }
        if Instant::now() >= deadline {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn main() -> io::Result<()> {
    if std::env::args().any(|arg| arg == "--monitor") {
        return radio::Radio::monitor();
    }
    let result = run();
    #[cfg(target_os = "macos")]
    reap_orphaned_arduplane();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_is_little_endian_and_rejects_partial_requests() {
        let requests = [0_u64, 600, 900].map(u64::to_le_bytes).concat();
        let mut replies = Vec::new();
        serve(&requests[..], &mut replies, |tick| Script::Modes.at(tick)).unwrap();
        let (frames, extra) = replies.as_chunks::<33>();
        assert!(extra.is_empty());
        assert_eq!(frames.len(), 3);
        for (frame, tick) in frames.iter().zip([0, 600, 900]) {
            assert_eq!(
                &frame[..32],
                Script::Modes.at(tick).0.map(f64::to_le_bytes).concat()
            );
            assert_eq!(frame[32], if tick >= 600 { 4 } else { 5 });
        }
        let error =
            serve(&[0_u8; 7][..], io::sink(), |_| (input::NEUTRAL, Mode::Fbwa)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    }
}
