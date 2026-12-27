//! Live Voice Translator — Rust hot path.
//!
//! What Rust speeds up: microphone capture, energy VAD chunking,
//! speculative/partial scheduling, buffering and streaming playback
//! to the virtual microphone — all with tiny, predictable overhead
//! (microseconds per 30 ms frame, no GC pauses).
//!
//! What Rust does NOT speed up: the ML models themselves. Whisper STT,
//! Argos MT and Piper TTS inference dominate latency (hundreds of ms
//! to seconds) in any language; they run in the Python model server
//! (src/lvt/server.py) behind a framed binary protocol.

use std::io::{self, Read, Write};

/// RMS level in dBFS of s16le PCM.
pub fn rms_db(pcm: &[u8]) -> f64 {
    let n = pcm.len() / 2;
    if n == 0 {
        return -120.0;
    }
    let mut sum: f64 = 0.0;
    for i in 0..n {
        let s = i16::from_le_bytes([pcm[2 * i], pcm[2 * i + 1]]) as f64;
        sum += s * s;
    }
    let mean_sq = sum / n as f64;
    if mean_sq == 0.0 {
        return -120.0;
    }
    20.0 * (mean_sq.sqrt() / 32768.0).log10()
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    pub sample_rate: u32,
    pub threshold_db: f64,
    pub silence_end_ms: u32,     // quiet that ends a sentence (350)
    pub speculate_after_ms: u32, // quiet that triggers speculative STT (150)
    pub min_sentence_ms: u32,
    pub max_sentence_ms: u32,    // force-emit long speech as clauses
    pub clause_pause_ms: u32,    // breath ending a clause (0 = off)
    pub min_clause_ms: u32,      // min speech before clause cut
}

impl Default for VadConfig {
    fn default() -> Self {
        VadConfig {
            sample_rate: 16000,
            threshold_db: -38.0,
            silence_end_ms: 350,
            speculate_after_ms: 150,
            min_sentence_ms: 300,
            max_sentence_ms: 7000,
            clause_pause_ms: 0,
            min_clause_ms: 0,
        }
    }
}

/// Events emitted by the chunker as frames arrive.
#[derive(Debug, PartialEq)]
pub enum VadEvent {
    /// Quiet reached speculate_after_ms: start STT on this snapshot now,
    /// overlapping the remaining silence wait. Discard if speech resumes.
    Speculate(Vec<u8>),
    /// Sentence complete.
    Sentence(Vec<u8>),
}

pub struct SentenceChunker {
    cfg: VadConfig,
    buf: Vec<u8>,
    speaking: bool,
    silence_ms: f64,
    speculated: bool,
}

impl SentenceChunker {
    pub fn new(cfg: VadConfig) -> Self {
        SentenceChunker { cfg, buf: Vec::new(), speaking: false, silence_ms: 0.0, speculated: false }
    }

    pub fn speaking(&self) -> bool {
        self.speaking
    }

    /// In-progress sentence PCM, for partial STT while he speaks.
    pub fn snapshot(&self) -> Vec<u8> {
        if self.speaking { self.buf.clone() } else { Vec::new() }
    }

    fn duration_ms(&self, bytes: usize) -> f64 {
        (bytes / 2) as f64 / self.cfg.sample_rate as f64 * 1000.0
    }

    fn finish(&mut self, events: &mut Vec<VadEvent>) {
        let chunk = std::mem::take(&mut self.buf);
        self.speaking = false;
        self.silence_ms = 0.0;
        self.speculated = false;
        if self.duration_ms(chunk.len()) >= self.cfg.min_sentence_ms as f64 {
            events.push(VadEvent::Sentence(chunk));
        }
    }

    /// Feed one PCM frame; returns any events it produced.
    pub fn feed(&mut self, pcm: &[u8]) -> Vec<VadEvent> {
        let mut events = Vec::new();
        let frame_ms = self.duration_ms(pcm.len());
        let loud = rms_db(pcm) > self.cfg.threshold_db;
        if loud {
            self.speaking = true;
            self.silence_ms = 0.0;
            self.speculated = false;
            self.buf.extend_from_slice(pcm);
        } else if self.speaking {
            self.buf.extend_from_slice(pcm);
            self.silence_ms += frame_ms;
            if !self.speculated && self.silence_ms >= self.cfg.speculate_after_ms as f64 {
                self.speculated = true;
                events.push(VadEvent::Speculate(self.buf.clone()));
            }
            let clause_done = self.cfg.clause_pause_ms > 0
                && self.silence_ms >= self.cfg.clause_pause_ms as f64
                && self.duration_ms(self.buf.len())
                    >= self.cfg.min_clause_ms as f64;
            if clause_done || self.silence_ms >= self.cfg.silence_end_ms as f64 {
                self.finish(&mut events);
                return events;
            }
        }
        if self.speaking && self.duration_ms(self.buf.len()) >= self.cfg.max_sentence_ms as f64 {
            self.finish(&mut events);
        }
        events
    }

    pub fn flush(&mut self) -> Vec<VadEvent> {
        let mut events = Vec::new();
        if self.speaking {
            self.finish(&mut events);
        }
        events
    }
}

// ------------------------------------------------------------ framing
/// Frame = 1-byte type + 4-byte big-endian length + payload.
/// Shared with src/lvt/server.py.
pub fn write_frame(w: &mut impl Write, kind: u8, payload: &[u8]) -> io::Result<()> {
    w.write_all(&[kind])?;
    w.write_all(&(payload.len() as u32).to_be_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

pub fn read_frame(r: &mut impl Read) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut head = [0u8; 5];
    match r.read_exact(&mut head) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let len = u32::from_be_bytes([head[1], head[2], head[3], head[4]]) as usize;
    let mut payload = vec![0u8; len];
    r.read_exact(&mut payload)?;
    Ok(Some((head[0], payload)))
}

// ------------------------------------------------- real microphone
/// Our virtual microphone (scripts/setup-virtual-mic.sh). Capturing
/// it hears the translated output, never the speaker.
pub const VIRTUAL_MIC_SOURCE: &str = "lvt_virtual_mic";

/// True for a physical microphone source: not the LVT virtual mic
/// and not a sink monitor. Capturing the *default* source is unsafe
/// because creating/selecting the virtual mic in Meet can make it
/// the default (real-PC bug, 2026-12-26: silence, no transcript).
pub fn is_real_mic_source(name: &str) -> bool {
    let name = name.trim();
    !name.is_empty() && name != VIRTUAL_MIC_SOURCE && !name.ends_with(".monitor")
}

/// Source names from `pactl list short sources` output.
pub fn parse_pactl_sources(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| line.split_whitespace().nth(1))
        .map(|name| name.to_string())
        .collect()
}

/// Pick the source to capture the speaker's real voice from. An
/// explicit override (LVT_MIC_SOURCE) always wins; the system
/// default is honoured only while it is a real microphone.
pub fn select_real_mic_source(
    sources: &[String],
    default_source: Option<&str>,
    override_source: Option<&str>,
) -> Option<String> {
    if let Some(o) = override_source.map(str::trim).filter(|o| !o.is_empty()) {
        return Some(o.to_string());
    }
    if let Some(d) = default_source.map(str::trim).filter(|d| !d.is_empty()) {
        if is_real_mic_source(d) && sources.iter().any(|s| s == d) {
            return Some(d.to_string());
        }
    }
    sources.iter().find(|s| is_real_mic_source(s)).cloned()
}

fn pactl(args: &[&str]) -> String {
    std::process::Command::new("pactl")
        .args(args)
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).into_owned())
        .unwrap_or_default()
}

/// PulseAudio/PipeWire source name of the real microphone.
/// LVT_MIC_SOURCE overrides everything; None means "system default"
/// (pactl unavailable or no real microphone found).
pub fn real_mic_source() -> Option<String> {
    let override_source = std::env::var("LVT_MIC_SOURCE").unwrap_or_default();
    if !override_source.trim().is_empty() {
        return Some(override_source.trim().to_string());
    }
    let sources = parse_pactl_sources(&pactl(&["list", "short", "sources"]));
    let default_source = pactl(&["get-default-source"]);
    select_real_mic_source(&sources, Some(&default_source), None)
}
