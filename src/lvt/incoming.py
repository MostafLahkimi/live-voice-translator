"""Incoming direction: other speaker (English/French) -> Arabic for Mustafa.

Captures meeting audio from the monitor source of the output sink
(PipeWire/PulseAudio loopback), transcribes English/French, translates
to Arabic, shows Arabic text live and optionally speaks Arabic into
his earphones. Modes: original (do nothing), text, voice.

Feedback safety: headphones are REQUIRED in voice mode. The echo
guard suppresses segments matching our own recently spoken output,
and Arabic TTS plays only to the local sink, never the virtual mic.
"""
import subprocess
import threading

from . import audio
from .config import Config
from .engines import CTranslate2MT, EngineUnavailable, PiperTTS, WhisperSTT


def monitor_source(sink=None):
    """Monitor source name for a sink (default: system default sink)."""
    if sink:
        return f"{sink}.monitor"
    try:
        out = subprocess.run(["pactl", "get-default-sink"],
                             capture_output=True, text=True, timeout=5)
        name = out.stdout.strip()
        if name:
            return f"{name}.monitor"
    except Exception:
        pass
    return None


def capture_command(sample_rate=16000, sink=None):
    source = monitor_source(sink)
    if source:
        return ["parecord", "--raw", "--format=s16le",
                f"--rate={sample_rate}", "--channels=1",
                f"--device={source}"]
    return audio.mic_capture_command(sample_rate)


class IncomingTranslator:
    """en/fr speech -> Arabic text (+ optional Arabic voice)."""

    def __init__(self, config: Config, on_event=None, echo_guard=None):
        self.config = config
        self.on_event = on_event or (lambda kind, payload: None)
        self.echo_guard = echo_guard
        src = config.incoming_lang
        self.stt = WhisperSTT(config.resolved_whisper_model(), src,
                              config.threads)
        if src == "en":
            self.mt = CTranslate2MT(config.models_dir, "en", "ar",
                                    config.threads)
        else:  # fr -> en -> ar pivot (no direct Argos fr-ar model)
            from .engines import PivotMT
            self.mt = PivotMT([
                CTranslate2MT(config.models_dir, "fr", "en", config.threads),
                CTranslate2MT(config.models_dir, "en", "ar", config.threads)])
        self.tts = None
        if config.incoming_mode == "voice":
            self.tts = PiperTTS(
                config.models_dir / "ar_JO-kareem-medium.onnx")
        self._stop = threading.Event()
        self._proc = None
        self._thread = None

    def translate_text(self, text):
        return self.mt.translate(text)

    def process_pcm(self, pcm16):
        text = self.stt.transcribe(pcm16, self.config.sample_rate)
        if not text:
            return None
        if self.echo_guard and self.echo_guard.should_suppress(text):
            self.on_event("warning", "echo guard: suppressed own output")
            return None
        self.on_event("incoming_source", text)
        arabic = self.translate_text(text)
        self.on_event("incoming_arabic", arabic)
        if self.tts is not None:
            player = audio.StreamingPlayer(
                sample_rate=self.tts.sample_rate, sink_name=None)
            for pcm, rate in self.tts.stream_pcm(arabic):
                player.write(pcm, rate)
            player.close()
        return arabic

    def start(self):
        if self.config.incoming_mode == "original":
            return
        cmd = capture_command(self.config.sample_rate)
        if cmd is None:
            raise EngineUnavailable("parecord not found")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        chunker = audio.SentenceChunker(
            self.config.sample_rate, self.config.vad_threshold_db,
            self.config.silence_end_ms, self.config.min_sentence_ms,
            self.config.max_sentence_ms, self.config.speculate_after_ms)
        frame_bytes = int(self.config.sample_rate * 0.03) * 2
        while not self._stop.is_set():
            frame = self._proc.stdout.read(frame_bytes)
            if not frame:
                break
            for sentence in chunker.feed(frame):
                try:
                    self.process_pcm(sentence)
                except Exception as e:
                    self.on_event("warning", str(e))

    def stop(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()
