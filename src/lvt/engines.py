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
    """faster-whisper (MIT) + Whisper weights (MIT), int8 CPU.

    Quality settings measured 2026-12-27 on continuous Arabic
    explanation: small+beam5 word accuracy 0.94/0.93 vs base+beam1
    0.81/0.63. Silero VAD (MIT, bundled with faster-whisper) trims
    non-speech inside the chunk. Previous-clause context is fed as
    initial_prompt so continuous explanation keeps terminology and
    pronouns coherent across clause chunks."""

    def __init__(self, model="base", language="ar", threads=0,
                 beam_size=1, vad_filter=False):
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise EngineUnavailable(
                "faster-whisper not installed — run scripts/install.sh") from e
        self.language = language
        from .config import WHISPER_REPOS
        self._model = WhisperModel(
            WHISPER_REPOS.get(model, model), device="cpu",
            compute_type="int8",
            cpu_threads=threads or (os.cpu_count() or 4))
        self.last_confidence = 1.0
        self.last_diagnostics = {}
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self._context = ""   # previous clause transcript (context)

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
        # Lesson test 2026-12-25: base whisper mangled السيليكون ->
        # السيلي كون and looped on short fragments. A short domain
        # prompt + hotwords bias it to lesson vocabulary, and
        # no_repeat_ngram_size breaks decoder loops at the source.
        # General prompt (the old physics-only prompt biased everyday
        # explanation); previous clause appended as context.
        prompt = None
        if self.language == "ar":
            prompt = ("شرح مسترسل بالعربية الفصحى في العلوم والحياة "
                      "اليومية. " + self._context[-220:]).strip()
        segments, _ = self._model.transcribe(
            data, language=self.language, beam_size=self.beam_size,
            best_of=self.beam_size,
            temperature=0.0, condition_on_previous_text=True,
            without_timestamps=True, vad_filter=self.vad_filter,
            vad_parameters={"min_silence_duration_ms": 450,
                            "speech_pad_ms": 200} if self.vad_filter else None,
            initial_prompt=prompt,
            no_repeat_ngram_size=3, repetition_penalty=1.05)
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        if text:
            self._context = (self._context + " " + text)[-400:]
        # Bayesian confidence from segment diagnostics (math_algos):
        # feeds the expected-cost cascade decision.
        if segs:
            from .math_algos import stt_confidence
            dur = max(len(pcm16) / 2 / sample_rate, 0.1)
            self.last_diagnostics = {
                "avg_logprob": sum(s.avg_logprob for s in segs) / len(segs),
                "no_speech_prob": max(s.no_speech_prob for s in segs),
                "compression_ratio": max(s.compression_ratio for s in segs),
            }
            self.last_confidence = stt_confidence(
                words_per_second=len(text.split()) / dur,
                **self.last_diagnostics)
        return text


class CascadingSTT:
    """Bayesian expected-cost cascade: fast primary model; only when
    P(good) is low enough that (1-P)*L > C does the larger secondary
    model re-transcribe. Most sentences pay only the fast cost."""

    def __init__(self, primary, secondary, escalate_cost_s=3.0,
                 bad_cost_s=12.0):
        self.primary, self.secondary = primary, secondary
        self.escalate_cost_s = escalate_cost_s
        self.bad_cost_s = bad_cost_s
        self.escalations = 0
        self.calls = 0
        self.last_confidence = 1.0

    def transcribe(self, pcm16: bytes, sample_rate=16000) -> str:
        from .math_algos import should_escalate
        self.calls += 1
        text = self.primary.transcribe(pcm16, sample_rate)
        conf = getattr(self.primary, "last_confidence", 1.0)
        self.last_confidence = conf
        if self.secondary is not None and should_escalate(
                conf, self.escalate_cost_s, self.bad_cost_s):
            self.escalations += 1
            better = self.secondary.transcribe(pcm16, sample_rate)
            if better:
                self.last_confidence = getattr(
                    self.secondary, "last_confidence", conf)
                return better
        return text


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


_NLLB_CODES = {"ar": "arb_Arab", "en": "eng_Latn", "fr": "fra_Latn",
               "es": "spa_Latn", "de": "deu_Latn"}


class NLLBMT:
    """NLLB-200 distilled (600M int8, ~623 MB) on CTranslate2.

    Direct ar->en AND ar->fr (no pivot), far stronger grammar than
    Argos on lesson sentences. Quality/max modes; Argos remains the
    light turbo/fast engine for weak computers. Licence CC-BY-NC:
    documented in README, fine for personal/open use, not commercial
    redistribution of the model itself.
    """

    def __init__(self, models_dir, source="ar", target="en", threads=0,
                 beam_size=4, variant="nllb-600m-int8"):
        base = Path(models_dir) / variant
        if not (base / "model.bin").exists():
            raise EngineUnavailable(
                f"NLLB model {base} missing — run scripts/install.sh quality")
        try:
            import ctranslate2
            import sentencepiece as spm
        except ImportError as e:
            raise EngineUnavailable(
                "ctranslate2/sentencepiece not installed") from e
        self._sp = spm.SentencePieceProcessor(
            model_file=str(base / "sentencepiece.bpe.model"))
        self._translator = ctranslate2.Translator(
            str(base), device="cpu",
            intra_threads=threads or (os.cpu_count() or 4), inter_threads=1)
        self.src_code = _NLLB_CODES[source]
        self.tgt_code = _NLLB_CODES[target]
        self.beam_size = beam_size
        # OCJS-pruned variant: kept-vocab set for decomposition
        # fallback (rare input tokens split into kept subword atoms
        # instead of becoming <unk>). Full model needs no fallback.
        self._kept = None
        vocab_file = base / "shared_vocabulary.txt"
        if "ocjs" in variant and vocab_file.exists():
            self._kept = set(vocab_file.read_text(
                encoding="utf-8").split("\n"))

    def translate(self, text: str) -> str:
        text = text.strip()
        if not text:
            return ""
        pieces = self._sp.encode(text, out_type=str)
        if self._kept is not None:
            from .storage import decompose
            pieces = [p for tok in pieces
                      for p in (decompose(tok, self._kept) or [tok])]
        tokens = [self.src_code] + pieces + ["</s>"]
        out = self._translator.translate_batch(
            [tokens], target_prefix=[[self.tgt_code]],
            beam_size=self.beam_size, max_decoding_length=256)
        hyp = out[0].hypotheses[0][1:]          # drop target lang token
        return self._sp.decode(hyp).replace("▁", " ").strip()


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


def split_clauses(text: str, max_words=9):
    """Backward-compatible wrapper: tapered clause scheduling
    (seamless.py) — short first clause for fast first-audio, growing
    budgets for natural prosody and fewer audible joins."""
    from .seamless import tapered_clauses
    return tapered_clauses(text) or [text.strip()]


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
        self.length_scale = 1.0     # >1 slower/clearer (seamless pace)

    def set_length_scale(self, scale):
        self.length_scale = max(0.85, min(1.5, float(scale)))

    def stream_clause_pcm(self, text: str):
        """Yield (pcm, rate, boundary) per clause: boundary is
        'clause' or 'sentence' (last clause) for prosody joining."""
        clauses = split_clauses(text)
        for i, clause in enumerate(clauses):
            try:
                from piper_tts.config import SynthesisConfig
                cfg = SynthesisConfig(length_scale=self.length_scale,
                                      sentence_silence=0.05)
                chunks = self._voice.synthesize(clause, syn_config=cfg)
            except Exception:
                chunks = self._voice.synthesize(clause)
            pcm = b"".join(c.audio_int16_bytes for c in chunks)
            yield pcm, self.sample_rate, \
                ("sentence" if i == len(clauses) - 1 else "clause")

    def stream_pcm(self, text: str):
        """Yield (pcm16_bytes, sample_rate) per clause as soon as ready."""
        for pcm, rate, _ in self.stream_clause_pcm(text):
            yield pcm, rate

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
    if config.mode == "cloud":
        from .cloud import build_cloud_engines
        return build_cloud_engines(config, warnings)
    try:
        quality = config.mode in ("quality", "max")
        stt = WhisperSTT(config.resolved_whisper_model(), config.source_lang,
                         config.threads,
                         beam_size=2 if quality else 1,  # beam2 = beam5 accuracy, faster
                         vad_filter=quality)
        # Quality mode uses small DIRECTLY (2026-12-27): the old
        # base->small cascade kept bad base transcripts whenever its
        # confidence heuristic was fooled — measured word accuracy
        # 0.63-0.81 (base) vs 0.93-0.94 (small beam5) on continuous
        # explanation. Clause chunks (~4-9 s) keep small fast enough
        # that dubbing starts while he keeps talking.
        # TK-JBM partials use the primary model itself: measured
        # 2026-12-26, tiny-STT heads mistranslated badly ("We're
        # schilling...") and a spoken head cannot be unsaid; base
        # partial service still fits inside speaking time. Turbo
        # keeps tiny for both (weakest PCs, consistent quality).
    except EngineUnavailable as e:
        if not allow_fallbacks:
            raise
        stt = MockSTT(); warnings.append(f"STT fallback (mock): {e}")
    try:
        from .config import MODES
        mode_cfg = MODES.get(config.mode, {})
        if mode_cfg.get("mt") == "nllb":
            # Direct ar->en / ar->fr, no pivot. Missing model ->
            # Argos fallback with warning, never a dead app.
            try:
                # OCJS-pruned NLLB (446 MB, ar/en/fr orbit) preferred
                # for weak devices; full 623 MB model if present only.
                from pathlib import Path as _P
                variant = ("nllb-600m-ocjs" if (_P(config.models_dir)
                           / "nllb-600m-ocjs" / "model.bin").exists()
                           else "nllb-600m-int8")
                mt = NLLBMT(config.models_dir, config.source_lang,
                            config.target_lang, config.threads,
                            beam_size=mode_cfg.get("beam", 4),
                            variant=variant)
            except EngineUnavailable as e:
                warnings.append(f"NLLB unavailable, Argos fallback: {e}")
                if config.target_lang == "fr":
                    mt = PivotMT([
                        CTranslate2MT(config.models_dir, "ar", "en",
                                      config.threads),
                        CTranslate2MT(config.models_dir, "en", "fr",
                                      config.threads)])
                else:
                    mt = CTranslate2MT(config.models_dir, config.source_lang,
                                       config.target_lang, config.threads)
        elif config.target_lang == "fr":
            mt = PivotMT([
                CTranslate2MT(config.models_dir, "ar", "en", config.threads),
                CTranslate2MT(config.models_dir, "en", "fr", config.threads)])
        else:
            mt = CTranslate2MT(config.models_dir, config.source_lang,
                               config.target_lang, config.threads)
        from .glossary import GlossaryTranslator
        mt = GlossaryTranslator(
            mt, config.target_lang,
            mask_style="inline" if isinstance(mt, NLLBMT) else "placeholder")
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
    partial = getattr(getattr(stt, "primary", stt), "partial", None)
    if partial is not None:
        try:
            partial.transcribe(b"\x00\x00" * 16000, 16000)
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
