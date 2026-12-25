use lvt_core::{read_frame, rms_db, write_frame, SentenceChunker, VadConfig, VadEvent};

fn speech(seconds: f64) -> Vec<u8> {
    let n = (16000.0 * seconds) as usize;
    let mut out = Vec::with_capacity(n * 2);
    for i in 0..n {
        let s = (9000.0 * (2.0 * std::f64::consts::PI * 220.0 * i as f64 / 16000.0).sin()) as i16;
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}
fn silence(seconds: f64) -> Vec<u8> {
    vec![0u8; (16000.0 * seconds) as usize * 2]
}

#[test]
fn rms_levels() {
    assert!(rms_db(&silence(0.1)) < -100.0);
    assert!(rms_db(&speech(0.1)) > -38.0);
}

#[test]
fn speculates_then_ends_sentence() {
    let mut c = SentenceChunker::new(VadConfig::default());
    let mut events = Vec::new();
    for _ in 0..33 {
        events.extend(c.feed(&speech(0.03)));
    }
    assert!(events.is_empty());
    for _ in 0..20 {
        events.extend(c.feed(&silence(0.03)));
    }
    assert!(matches!(events[0], VadEvent::Speculate(_)), "speculate first: {events:?}");
    assert!(matches!(events[1], VadEvent::Sentence(_)), "then sentence: {events:?}");
}

#[test]
fn silence_alone_emits_nothing() {
    let mut c = SentenceChunker::new(VadConfig::default());
    for _ in 0..50 {
        assert!(c.feed(&silence(0.03)).is_empty());
    }
    assert!(c.flush().is_empty());
}

#[test]
fn long_speech_force_emits_clause() {
    let mut cfg = VadConfig::default();
    cfg.max_sentence_ms = 1000;
    let mut c = SentenceChunker::new(cfg);
    let mut events = Vec::new();
    for _ in 0..40 {
        events.extend(c.feed(&speech(0.03)));
    }
    assert!(events.iter().any(|e| matches!(e, VadEvent::Sentence(_))));
}

#[test]
fn frame_roundtrip() {
    let mut buf: Vec<u8> = Vec::new();
    write_frame(&mut buf, b'F', b"hello").unwrap();
    let (kind, payload) = read_frame(&mut &buf[..]).unwrap().unwrap();
    assert_eq!(kind, b'F');
    assert_eq!(payload, b"hello");
}

#[test]
#[ignore]
fn bench_vad_overhead() {
    let mut c = SentenceChunker::new(VadConfig::default());
    let frame = speech(0.03);
    let t = std::time::Instant::now();
    for _ in 0..100_000 {
        std::hint::black_box(c.feed(&frame));
    }
    println!("rust vad: {:?} per 30ms frame", t.elapsed() / 100_000);
}
