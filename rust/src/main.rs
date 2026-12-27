//! lvt-core — capture + VAD + orchestration + streaming playback.
//!
//! Usage:
//!   lvt-core [--mode cloud|quality|fast|turbo] [--lang en|fr]
//!            [--output virtual|local|none] [--input mic|stdin]
//!            [--python PATH] [--root DIR]
//!
//! Spawns the Python model server (ML inference only) and a persistent
//! paplay stream into the virtual microphone. If this binary cannot be
//! built, ./run.sh (pure Python) remains a full fallback.

use lvt_core::{read_frame, real_mic_source, write_frame, SentenceChunker, VadConfig, VadEvent};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct Args {
    mode: String,
    lang: String,
    output: String,
    input: String,
    python: String,
    root: PathBuf,
}

fn parse_args() -> Args {
    let mut a = Args {
        mode: "fast".into(),
        lang: "en".into(),
        output: "virtual".into(),
        input: "mic".into(),
        python: String::new(),
        root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--mode" => a.mode = it.next().unwrap_or(a.mode),
            "--lang" => a.lang = it.next().unwrap_or(a.lang),
            "--output" => a.output = it.next().unwrap_or(a.output),
            "--input" => a.input = it.next().unwrap_or(a.input),
            "--python" => a.python = it.next().unwrap_or_default(),
            "--root" => a.root = PathBuf::from(it.next().unwrap_or_default()),
            "-h" | "--help" => {
                println!("lvt-core [--mode cloud|quality|fast|turbo] [--lang en|fr] [--output virtual|local|none] [--input mic|stdin]");
                std::process::exit(0);
            }
            other => eprintln!("unknown argument: {other}"),
        }
    }
    if a.python.is_empty() {
        let venv = a.root.join(".venv/bin/python");
        a.python = if venv.exists() { venv.to_string_lossy().into() } else { "python3".into() };
    }
    a
}

enum ServerMsg {
    Hello(String),
    Text(String),
    Audio(Vec<u8>),
    Done(String),
    Error(String),
}

fn spawn_server(args: &Args) -> io::Result<(Child, ChildStdin, mpsc::Receiver<ServerMsg>)> {
    let mut child = Command::new(&args.python)
        .args(["-m", "lvt.server", "--mode", &args.mode, "--lang", &args.lang])
        .env("PYTHONPATH", args.root.join("src"))
        .env("HF_HUB_DISABLE_XET", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()?;
    let stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || loop {
        match read_frame(&mut stdout) {
            Ok(Some((kind, payload))) => {
                let msg = match kind {
                    b'H' => ServerMsg::Hello(String::from_utf8_lossy(&payload).into()),
                    b'T' => ServerMsg::Text(String::from_utf8_lossy(&payload).into()),
                    b'A' => ServerMsg::Audio(payload),
                    b'D' => ServerMsg::Done(String::from_utf8_lossy(&payload).into()),
                    _ => ServerMsg::Error(String::from_utf8_lossy(&payload).into()),
                };
                if tx.send(msg).is_err() {
                    break;
                }
            }
            _ => break,
        }
    });
    Ok((child, stdin, rx))
}

/// Persistent raw-PCM player (paplay) into the virtual mic / speakers.
struct Player {
    child: Option<Child>,
    rate: u32,
    sink: Option<String>,
}

impl Player {
    fn new(rate: u32, output: &str) -> Player {
        Player {
            child: None,
            rate,
            sink: if output == "virtual" { Some("lvt_translator_sink".into()) } else { None },
        }
    }
    fn write(&mut self, pcm: &[u8]) {
        if self.child.as_mut().map(|c| c.try_wait().ok().flatten().is_some()).unwrap_or(true) {
            let mut cmd = Command::new("paplay");
            cmd.args(["--raw", "--format=s16le", &format!("--rate={}", self.rate), "--channels=1"]);
            if let Some(sink) = &self.sink {
                cmd.arg(format!("--device={sink}"));
            }
            match cmd.stdin(Stdio::piped()).spawn() {
                Ok(c) => self.child = Some(c),
                Err(e) => {
                    eprintln!("⚠ paplay failed ({e}) — install pulseaudio-utils");
                    return;
                }
            }
        }
        if let Some(child) = &mut self.child {
            if let Some(stdin) = &mut child.stdin {
                let _ = stdin.write_all(pcm);
                let _ = stdin.flush();
            }
        }
    }
}

fn main() -> io::Result<()> {
    let args = parse_args();
    let (mut server, mut server_in, server_rx) = spawn_server(&args)?;

    // Wait for hello (models warm) before listening.
    let mut sample_rate = 16000u32;
    loop {
        match server_rx.recv() {
            Ok(ServerMsg::Hello(json)) => {
                eprintln!("model server ready: {json}");
                if let Some(pos) = json.find("\"sample_rate\":") {
                    let rest = &json[pos + 14..];
                    let num: String = rest.chars().skip_while(|c| c.is_whitespace())
                        .take_while(|c| c.is_ascii_digit()).collect();
                    sample_rate = num.parse().unwrap_or(16000);
                }
                break;
            }
            Ok(ServerMsg::Error(e)) => eprintln!("⚠ {e}"),
            _ => {
                eprintln!("model server exited during startup");
                std::process::exit(1);
            }
        }
    }
    let mut player = Player::new(sample_rate, &args.output);

    // Audio input: parecord (mic) or stdin (tests / piping).
    let mut input: Box<dyn Read> = if args.input == "stdin" {
        Box::new(io::stdin())
    } else {
        // Name the real microphone explicitly: the default source
        // may have become lvt_virtual_mic (created/selected for
        // Meet), and capturing it hears silence, not the speaker.
        let device = real_mic_source();
        eprintln!(
            "Listening on real microphone: {} / أستمع من الميكروفون الحقيقي: {}",
            device.as_deref().unwrap_or("default"),
            device.as_deref().unwrap_or("default")
        );
        let mut cmd = Command::new("parecord");
        cmd.args(["--raw", "--format=s16le", "--rate=16000", "--channels=1"]);
        if let Some(device) = &device {
            cmd.arg(format!("--device={device}"));
        }
        let mut child = cmd
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("parecord failed ({e}) — install pulseaudio-utils")))?;
        Box::new(child.stdout.take().unwrap())
    };

    eprintln!("Listening… speak Arabic / أستمع… تكلم بالعربية");
    eprintln!("In Google Meet choose microphone: LVT Virtual Microphone (translated voice)");
    eprintln!("Tell the other party the translation is automated. Ctrl+C to stop.");

    // Quality/cloud: clause streaming for continuous explanation —
    // dub each ~3-9 s clause while he keeps talking.
    let cfg = if matches!(args.mode.as_str(), "quality" | "cloud" | "max") {
        VadConfig { silence_end_ms: 650, speculate_after_ms: 400,
                    min_sentence_ms: 700, max_sentence_ms: 9000,
                    clause_pause_ms: 300, min_clause_ms: 3000,
                    ..VadConfig::default() }
    } else { VadConfig::default() };
    let streaming_partials = matches!(args.mode.as_str(), "fast" | "turbo");
    let silence_bytes = (cfg.sample_rate as usize * cfg.silence_end_ms as usize / 1000) * 2;
    let mut chunker = SentenceChunker::new(cfg);
    let frame_bytes = 16000 / 1000 * 30 * 2; // 30 ms
    let mut frame = vec![0u8; frame_bytes];
    let mut last_partial = Instant::now();
    let mut spec_snapshot_len = 0usize;
    let mut spec_pending = false;

    let handle_server = |player: &mut Player, rx: &mpsc::Receiver<ServerMsg>, wait_done: bool, spec_pending: &mut bool| {
        loop {
            let msg = if wait_done {
                match rx.recv_timeout(Duration::from_secs(30)) {
                    Ok(m) => Some(m),
                    Err(_) => None,
                }
            } else {
                rx.try_recv().ok()
            };
            match msg {
                Some(ServerMsg::Audio(pcm)) => {
                    if args.output != "none" {
                        player.write(&pcm);
                    }
                }
                Some(ServerMsg::Text(json)) => {
                    if json.contains("\"partial\"") {
                        *spec_pending = false; // server free for next partial
                    }
                    println!("{json}");
                }
                Some(ServerMsg::Done(json)) => {
                    println!("{json}");
                    if wait_done {
                        return;
                    }
                }
                Some(ServerMsg::Error(e)) => eprintln!("⚠ {e}"),
                Some(ServerMsg::Hello(_)) => {}
                None => return,
            }
            if !wait_done {
                continue;
            }
        }
    };

    loop {
        let n = match input.read(&mut frame) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        handle_server(&mut player, &server_rx, false, &mut spec_pending);
        for event in chunker.feed(&frame[..n]) {
            match event {
                VadEvent::Speculate(snapshot) => {
                    if streaming_partials && !spec_pending {
                        spec_snapshot_len = snapshot.len();
                        spec_pending = true;
                        let _ = write_frame(&mut server_in, b'P', &snapshot);
                    }
                }
                VadEvent::Sentence(sentence) => {
                    // Reuse speculative result if it covered all speech
                    // (the rest is trailing silence); else final STT.
                    if spec_pending && spec_snapshot_len + silence_bytes + 6400 >= sentence.len() {
                        let _ = write_frame(&mut server_in, b'R', &[]);
                    } else {
                        let _ = write_frame(&mut server_in, b'F', &sentence);
                    }
                    spec_pending = false;
                    handle_server(&mut player, &server_rx, true, &mut spec_pending);
                }
            }
        }
        // Partial STT while speaking (live transcript + warm cache).
        if streaming_partials && chunker.speaking() && !spec_pending && last_partial.elapsed() > Duration::from_millis(600) {
            let snapshot = chunker.snapshot();
            if snapshot.len() > 16000 {
                last_partial = Instant::now();
                spec_snapshot_len = snapshot.len();
                spec_pending = true;
                let _ = write_frame(&mut server_in, b'P', &snapshot);
            }
        }
    }
    for event in chunker.flush() {
        if let VadEvent::Sentence(sentence) = event {
            let _ = write_frame(&mut server_in, b'F', &sentence);
            handle_server(&mut player, &server_rx, true, &mut spec_pending);
        }
    }
    let _ = write_frame(&mut server_in, b'Q', &[]);
    let _ = server.wait();
    Ok(())
}
