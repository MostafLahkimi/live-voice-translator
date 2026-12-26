//! Real-microphone selection: never capture the LVT virtual mic.
//! Regression (real PC, 2026-12-26): the virtual mic became the
//! default source after Meet selection, so capture heard silence.
use lvt_core::{is_real_mic_source, parse_pactl_sources, select_real_mic_source};

const REAL: &str = "alsa_input.pci-0000_00_1f.3.analog-stereo";
const PACTL: &str = "\
51\talsa_input.pci-0000_00_1f.3.analog-stereo\tmodule-alsa-card.c\ts16le 2ch 48000Hz\tRUNNING
167\tlvt_virtual_mic\tmodule-remap-source.c\tfloat32le 2ch 48000Hz\tSUSPENDED
168\tlvt_translator_sink.monitor\tmodule-null-sink.c\tfloat32le 2ch 48000Hz\tSUSPENDED
";

fn sources() -> Vec<String> {
    parse_pactl_sources(PACTL)
}

#[test]
fn parses_pactl_sources() {
    assert_eq!(
        sources(),
        vec![REAL, "lvt_virtual_mic", "lvt_translator_sink.monitor"]
    );
    assert!(parse_pactl_sources("").is_empty());
}

#[test]
fn real_mic_classification() {
    assert!(is_real_mic_source(REAL));
    assert!(!is_real_mic_source("lvt_virtual_mic"));
    assert!(!is_real_mic_source("lvt_translator_sink.monitor"));
    assert!(!is_real_mic_source("anything.monitor"));
    assert!(!is_real_mic_source(""));
}

#[test]
fn default_virtual_mic_falls_back_to_real() {
    assert_eq!(
        select_real_mic_source(&sources(), Some("lvt_virtual_mic"), None).as_deref(),
        Some(REAL)
    );
    assert_eq!(
        select_real_mic_source(&sources(), Some("lvt_translator_sink.monitor"), None)
            .as_deref(),
        Some(REAL)
    );
}

#[test]
fn real_default_is_honoured_and_override_wins() {
    let srcs = vec![REAL.to_string(), "alsa_input.usb-headset".to_string()];
    assert_eq!(
        select_real_mic_source(&srcs, Some("alsa_input.usb-headset"), None).as_deref(),
        Some("alsa_input.usb-headset")
    );
    assert_eq!(
        select_real_mic_source(&srcs, Some(REAL), Some("my.mic")).as_deref(),
        Some("my.mic")
    );
}

#[test]
fn no_real_mic_returns_none() {
    let srcs = vec!["lvt_virtual_mic".to_string(), "x.monitor".to_string()];
    assert_eq!(select_real_mic_source(&srcs, Some("lvt_virtual_mic"), None), None);
    assert_eq!(select_real_mic_source(&[], None, None), None);
}
