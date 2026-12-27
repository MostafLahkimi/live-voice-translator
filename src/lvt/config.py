"""Configuration for Live Voice Translator v2 (low-latency)."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Target languages: code -> (display name, piper voice model name)
LANGUAGES = {
    "en": ("English", "en_US-lessac-medium"),
    "fr": ("Français", "fr_FR-siwis-medium"),
    "ar": ("العربية", "ar_JO-kareem-medium"),
    "es": ("Español", "es_ES-davefx-medium"),
    "de": ("Deutsch", "de_DE-thorsten-medium"),
}
# Fully wired targets (MT + voice verified): English direct ar->en;
# French via ar->en->fr pivot (no direct Argos ar-fr model exists).
WIRED_LANGUAGES = ("en", "fr")
# Fast English voice: "low" Piper voices synthesise ~35% faster (measured
# 2026-12-25) at slightly lower fidelity. Used in fast/turbo modes.
FAST_VOICES = {"en": "en_US-amy-low"}

VIRTUAL_SINK = "lvt_translator_sink"
VIRTUAL_SOURCE = "lvt_virtual_mic"
VIRTUAL_MIC_LABEL = "LVT Virtual Microphone (translated voice)"

# Modes (measured on Arabic lesson, shared VM CPU, 2026-12-25):
#   max:     whisper large-v3-turbo + NLLB-600M — best quality,
#            ~2.3 GB download, for lessons/conferences on a real PC
#   quality: whisper small + NLLB-600M — strong grammar, ~1.1 GB
#   fast:    whisper base + Argos — good balance, DEFAULT, ~0.35 GB
#   turbo:   whisper tiny + Argos — weakest computers, most errors
MODES = {
    "cloud": {"whisper_model": "small", "fast_voice": False,
              "mt": "nvidia", "beam": 5},
    "max": {"whisper_model": "large-v3-turbo", "fast_voice": False,
            "mt": "nllb", "beam": 2},
    "quality": {"whisper_model": "small", "fast_voice": False,
                "mt": "nllb", "beam": 2},
    "fast": {"whisper_model": "base", "fast_voice": True,
             "mt": "argos", "beam": 1},
    "turbo": {"whisper_model": "tiny", "fast_voice": True,
              "mt": "argos", "beam": 1},
}
# faster-whisper model name -> HF repo (large-v3-turbo is not under
# Systran; deepdml CT2 conversion, model.bin 1.62 GB)
WHISPER_REPOS = {"large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2"}


@dataclass
class Config:
    source_lang: str = "ar"
    target_lang: str = "en"               # en | fr (fully wired)
    mode: str = "fast"                    # quality | fast | turbo
    voice: str = "piper"                  # piper (fast) | clone (my voice, heavy)
    incoming_mode: str = "original"       # original | text | voice
    incoming_lang: str = "en"             # en | fr (other speaker)
    whisper_model: str = ""               # override; empty = from mode
    sample_rate: int = 16000
    # VAD sentence chunking — 350 ms silence ends a sentence (was 700).
    # Speculative STT starts after 150 ms of quiet, overlapping the rest.
    vad_threshold_db: float = -38.0
    silence_end_ms: int = 350
    speculate_after_ms: int = 150
    min_sentence_ms: int = 300
    max_sentence_ms: int = 12000          # lesson sentences run 6-9 s; a 9.5 s cap
    # valley-split them mid-sentence (2026-12-26 lesson: 20 chunks/18
    # sentences + empty fragment). Whisper handles 12 s easily; valley
    # cut only beyond this, for truly continuous speech.
    partial_interval_ms: int = 1500       # TK-JBM partial commit while speaking
    # (tiny-STT service ~1.1 s measured; 600 ms polling queued stale
    # snapshots and stole CPU from final STT on weak PCs)
    threads: int = field(default_factory=lambda: os.cpu_count() or 4)
    models_dir: Path = field(default_factory=lambda: ROOT / "models")
    sink_name: str = VIRTUAL_SINK

    def chunker_kwargs(self):
        """VAD settings per mode. Quality/cloud = continuous
        explanation (شرح مسترسل): emit a clause chunk at a natural
        breath once ~3.5 s of speech accumulated, so translation and
        dubbing start while he keeps talking (no long silence, then
        a burst). Fast/turbo keep the original sentence behaviour."""
        if self.mode in ("quality", "cloud", "max"):
            return dict(sample_rate=self.sample_rate,
                        threshold_db=self.vad_threshold_db,
                        silence_end_ms=650, min_sentence_ms=700,
                        max_sentence_ms=9000, speculate_after_ms=400,
                        clause_pause_ms=300, min_clause_ms=3000,
                        adaptive_threshold=True)
        return dict(sample_rate=self.sample_rate,
                    threshold_db=self.vad_threshold_db,
                    silence_end_ms=self.silence_end_ms,
                    min_sentence_ms=self.min_sentence_ms,
                    max_sentence_ms=self.max_sentence_ms,
                    speculate_after_ms=self.speculate_after_ms)

    def resolved_whisper_model(self) -> str:
        return self.whisper_model or MODES[self.mode]["whisper_model"]

    def voice_name(self) -> str:
        if MODES[self.mode]["fast_voice"] and self.target_lang in FAST_VOICES:
            return FAST_VOICES[self.target_lang]
        return LANGUAGES[self.target_lang][1]
