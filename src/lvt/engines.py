"""STT / MT / TTS engines, tuned for latency (v2).

Measured 2026-12-25 on Arabic samples (shared VM CPU; a normal PC is
faster): whisper small 4.2-4.9 s, base 1.6-2.3 s, tiny 0.8-1.1 s per
sentence (int8, beam_size=1). MT beam 4->1: ~0.4->0.15 s, same output
on samples. Piper "low" voice ~35% faster than "medium".
Fallbacks exist ONLY so tests/demo run anywhere; the app warns loudly.
Voice cloning is a documented upgrade path, NOT claimed.
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import audio


class EngineUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- STT
class WhisperSTT:
    """faster-whisper, Arabic, int8, greedy decode (beam_size=1)."""

    def __init__(self, model="base", language="ar", threads=0):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise EngineUnavailable(
                "faster-whisper not installed — run scripts/install.sh") from e
        self.language = language
        self._model = WhisperModel(model, device="cpu", compute_type="int8",
                                   cpu_threads=threads or (os.cpu_count() or 4))

    def transcribe(self, pcm16: bytes, sample_rate=16000) -> str:
        import array
        samples = array.array("h")
        samples.frombytes(pcm16[: len(pcm16) // 2 * 2])
        try:
            import numpy as np
            data = np.array(samples, dtype=np.float32) / 32768.0
        except ImportError:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                audio.write_wav(f.name, pcm16, sample_rate)
                data = f.name
        # No vad_filter: our own VAD already chunked the sentence, and
        # Silero VAD inside whisper only adds latency. Greedy decode,
        # fixed language, no timestamps, no previous-text conditioning.
        segments, _ = self._model.transcribe(
            data, language=self.language, beam_size=1, best_of=1,
            temperature=0.0, condition_on_previous_text=False,
            without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()


class MockSTT:
    """Test double: returns a fixed Arabic sentence."""
    def __init__(self, text="مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات"):
        self.text = text
    def transcribe(self, pcm16, sample_rate=16000):
        return self.text


# ---------------------------------------------------------------- MT
class CTranslate2MT:
    """Offline MT: Argos ar->en model files run directly on CTranslate2
    (not the full argostranslate package — too heavy). Beam size 1."""

    def __init__(self, models_dir, source="ar", target="en", threads=0):
        base = Path(models_dir) / f"{source}-{target}"
        if not (base / "model" / "model.bin").exists():
            raise EngineUnavailable(
                f"MT model {base} missing — run scripts/install.sh")
        try:
            import ctranslate2
            import sentencepiece as spm
        except ImportError as e:
            raise EngineUnavailable(
                "ctranslate2/sentencepiece not installed — run scripts/install.sh") from e
        self._sp = spm.SentencePieceProcessor(
            model_file=str(base / "sentencepiece.model"))
        self._translator = ctranslate2.Translator(
            str(base / "model"), device="cpu",
            intra_threads=threads or (os.cpu_count() or 4), inter_threads=1)

    def translate(self, text: str) -> str:
        tokens = self._sp.encode(text.strip(), out_type=str)
        if not tokens:
            return ""
        out = self._translator.translate_batch([tokens], beam_size=1)
        return self._sp.decode(out[0].hypotheses[0]).replace("▁", " ").strip()


class PivotMT:
    """Chain MT engines, e.g. ar->en->fr (no direct Argos ar-fr)."""
    def __init__(self, engines):
        self.engines = engines
    def translate(self, text):
        for engine in self.engines:
            text = engine.translate(text)
            if not text:
                return ""
        return text


_DEMO_PHRASES = {
    "مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات":
        "Hello, my name is Mustafa and I study electronics.",
    "مرحبا": "Hello",
    "شكرا لك": "Thank you",
    "كيف حالك اليوم؟": "How are you today?",
}


class DemoMT:
    """NOT a real translator — fixed phrases for pipeline testing only."""
    def translate(self, text: str) -> str:
        return _DEMO_PHRASES.get(text.strip(),
                                 "[demo MT: install Argos for real translation]")


# ---------------------------------------------------------------- TTS
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;:])\s+|(?<=,)\s+(?=(?:and|but|so|because)\b)")


def split_clauses(text: str):
    """Split English into speakable clauses so the first audio can start
    after synthesising only the first clause, not the whole sentence."""
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(text.strip()) if p.strip()]
    return parts or [text.strip()]


class PiperTTS:
    """Piper neural TTS with clause-by-clause streaming output."""

    def __init__(self, voice_path):
        self.voice_path = Path(voice_path)
        if not self.voice_path.exists():
            raise EngineUnavailable(
                f"Piper voice {self.voice_path} missing — run scripts/install.sh")
        try:
            from piper import PiperVoice
        except ImportError as e:
            raise EngineUnavailable(
                "piper-tts not installed — run scripts/install.sh") from e
        self._voice = PiperVoice.load(str(self.voice_path))
        self.sample_rate = self._voice.config.sample_rate

    def stream_pcm(self, text: str):
        """Yield (pcm16_bytes, sample_rate) per clause as soon as ready."""
        for clause in split_clauses(text):
            for chunk in self._voice.synthesize(clause):
                yield chunk.audio_int16_bytes, chunk.sample_rate

    def synthesize(self, text: str, out_wav) -> Path:
        import wave
        pcm = b"".join(c for c, _ in self.stream_pcm(text))
        with wave.open(str(out_wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm)
        return Path(out_wav)


class EspeakTTS:
    """Robotic fallback voice if Piper is unavailable."""
    sample_rate = 22050
    def __init__(self, lang="en"):
        if not shutil.which("espeak-ng"):
            raise EngineUnavailable("espeak-ng not found")
        self.lang = lang
    def synthesize(self, text, out_wav):
        subprocess.run(["espeak-ng", "-v", self.lang, "-w", str(out_wav), text],
                       check=True)
        return Path(out_wav)
    def stream_pcm(self, text):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            path = f.name
        self.synthesize(text, path)
        pcm, rate = audio.read_wav(path)
        yield pcm, rate


class ToneTTS:
    """Beep fallback so tests can verify audio is produced."""
    sample_rate = 16000
    def synthesize(self, text, out_wav):
        return audio.tone_wav(out_wav, seconds=max(0.4, min(3.0, len(text) / 25)))
    def stream_pcm(self, text):
        import math
        import struct
        n = int(16000 * max(0.4, min(3.0, len(text) / 25)))
        yield b"".join(struct.pack("<h", int(12000 * math.sin(
            2 * math.pi * 440 * i / 16000))) for i in range(n)), 16000


# ---------------------------------------------------------------- factory
def build_engines(config, allow_fallbacks=True):
    """Return (stt, mt, tts, warnings). Warnings list every fallback used."""
    warnings = []
    try:
        stt = WhisperSTT(config.resolved_whisper_model(), config.source_lang,
                         config.threads)
    except EngineUnavailable as e:
        if not allow_fallbacks:
            raise
        stt = MockSTT(); warnings.append(f"STT fallback (mock): {e}")
    try:
        if config.target_lang == "fr":
            mt = PivotMT([
                CTranslate2MT(config.models_dir, "ar", "en", config.threads),
                CTranslate2MT(config.models_dir, "en", "fr", config.threads)])
        else:
            mt = CTranslate2MT(config.models_dir, config.source_lang,
                               config.target_lang, config.threads)
        from .glossary import GlossaryTranslator
        mt = GlossaryTranslator(mt, config.target_lang)
    except EngineUnavailable as e:
        if not allow_fallbacks:
            raise
        mt = DemoMT(); warnings.append(f"MT fallback (demo phrases only): {e}")
    if getattr(config, "voice", "piper") == "clone":
        from .voice_clone import VoiceCloneTTS
        tts = VoiceCloneTTS(config.models_dir, config.target_lang)
        return stt, mt, tts, warnings
    try:
        tts = PiperTTS(config.models_dir / f"{config.voice_name()}.onnx")
    except EngineUnavailable as e:
        if not allow_fallbacks:
            raise
        try:
            tts = EspeakTTS(config.target_lang)
            warnings.append(f"TTS fallback (espeak-ng robotic voice): {e}")
        except EngineUnavailable:
            tts = ToneTTS()
            warnings.append(f"TTS fallback (beep only): {e}")
    return stt, mt, tts, warnings


def warm_up(stt, mt, tts):
    """Run each model once on dummy input so the first real sentence does
    not pay cold-start (page-in / kernel autotune) latency."""
    try:
        stt.transcribe(b"\x00\x00" * 16000, 16000)
    except Exception:
        pass
    try:
        mt.translate("مرحبا")
    except Exception:
        pass
    try:
        next(tts.stream_pcm("Hello."), None)
    except Exception:
        pass
