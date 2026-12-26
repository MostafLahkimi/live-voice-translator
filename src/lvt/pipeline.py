"""Low-latency sentence pipeline (v2).

Latency design:
- Partial STT runs while he speaks (live Arabic transcript + cache).
- Speculative STT starts after 150 ms of quiet, overlapping the 350 ms
  silence wait that confirms the sentence ended.
- MT is beam-1; TTS synthesises clause by clause and streams raw PCM
  to a persistent player, so English audio starts after the first
  clause, not the whole sentence.
- If a partial/speculative result already covers the final sentence,
  its pre-synthesised audio is played immediately (cache hit).
"""
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import audio


@dataclass
class SentenceResult:
    arabic: str
    english: str
    wav_path: Path | None
    latency_s: float          # processing time (excl. speaking/silence)
    first_audio_s: float = 0.0  # time to first English audio chunk
    cache_hit: bool = False
    stages: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, config, stt, mt, tts, on_event=None, output="virtual"):
        """output: 'virtual' (Meet mic), 'local' (speakers), 'none' (files),
        or a callable(pcm16, sample_rate) receiving streamed audio."""
        self.config = config
        self.stt, self.mt, self.tts = stt, mt, tts
        self.on_event = on_event or (lambda kind, payload: None)
        self.output = output
        self._tmp = Path(tempfile.mkdtemp(prefix="lvt-"))
        self._counter = 0
        self._player = None
        self._lock = threading.Lock()
        # Speculative cache: arabic -> (english, [(pcm, rate), ...])
        self._cache = {}
        self._cache_order = []
        # M/G/1 queueing controller (math_algos): tracks utilisation
        # rho=lambda*E[S]; rho->1 is the lesson backlog explosion.
        from .math_algos import QueueController
        from .seamless import PlaybackQueue, ProsodyJoiner, SentenceLedger
        self.controller = QueueController()
        self.ledger = SentenceLedger()
        self._joiner = None          # created at TTS rate on first use
        self._playback = None        # async queue for virtual/local
        self._PlaybackQueue = PlaybackQueue
        self._ProsodyJoiner = ProsodyJoiner
        self._base_beam = getattr(mt, "beam_size", None)

    # ------------------------------------------------------------ audio out
    def _emit_audio(self, pcm, rate):
        """Emit prosody-joined PCM. Virtual/local playback runs on a
        dedicated thread (PlaybackQueue): paplay writes can block for
        the spoken duration and must never stall next-sentence STT —
        a measured source of audible gaps in continuous lessons."""
        if not pcm:
            return
        if callable(self.output):
            self.output(pcm, rate)
        elif self.output in ("virtual", "local"):
            if self._playback is None:
                sink = self.config.sink_name if self.output == "virtual" else None
                self._player = audio.StreamingPlayer(
                    sample_rate=getattr(self.tts, "sample_rate", 16000),
                    sink_name=sink)
                self._playback = self._PlaybackQueue(self._player.write)
            self._playback.put(pcm, rate)

    @property
    def playback_backlog_s(self):
        return self._playback.backlog_s if self._playback else 0.0

    def close(self):
        if self._playback:
            self._playback.close()
            self._playback = None
        if self._player:
            self._player.close()
            self._player = None

    # ------------------------------------------------------------ cache
    def _cache_put(self, arabic, english, chunks):
        if arabic in self._cache:
            return
        self._cache[arabic] = (english, chunks)
        self._cache_order.append(arabic)
        while len(self._cache_order) > 8:
            self._cache.pop(self._cache_order.pop(0), None)

    def prepare_speculative(self, pcm16: bytes):
        """Transcribe+translate+pre-synthesise a partial/speculative
        snapshot in the background. Returns arabic text or None.
        Safe to call from a worker thread; serialised with finals."""
        with self._lock:
            arabic = self._clean(self.stt.transcribe(
                pcm16, self.config.sample_rate), pcm16)
            if not arabic or arabic in self._cache:
                return arabic or None
            english = self.mt.translate(arabic)
            chunks = list(self.tts.stream_pcm(english))
            self._cache_put(arabic, english, chunks)
            self.on_event("partial", arabic)
            return arabic

    def _clean(self, arabic, pcm16):
        """EFTR echo-folding: collapse STT repetition loops, anchored
        to the audio duration, before MT/TTS can explode on them."""
        from .lesson_wave import echo_fold
        duration = len(pcm16) / 2 / self.config.sample_rate
        return echo_fold(arabic or "", duration)

    # ------------------------------------------------------------ main path
    def process_pcm(self, pcm16: bytes, speculative_arabic=None) -> SentenceResult | None:
        t0 = time.time()
        stages = {}
        if speculative_arabic and speculative_arabic in self._cache:
            arabic = speculative_arabic
            stages["stt"] = 0.0
            cache_hit = True
        else:
            arabic = self._clean(self.stt.transcribe(
                pcm16, self.config.sample_rate), pcm16)
            stages["stt"] = time.time() - t0
            cache_hit = arabic in self._cache
        if not arabic:
            return None
        if not self.ledger.accept(arabic):
            return None          # speculative/final duplicate: speak once
        self.on_event("arabic", arabic)
        stages["arabic_s"] = round(len(pcm16) / 2 / self.config.sample_rate, 2) \
            if pcm16 else 0
        result = self._speak(arabic, t0, stages, cache_hit)
        self.controller.observe(t0, result.latency_s)
        result.stages["rho"] = round(self.controller.rho, 3)
        result.stages["queue_action"] = self.controller.action()
        self._apply_queue_action(result.stages["queue_action"])
        return result

    def _apply_queue_action(self, action):
        """Actuate the M/G/1 controller (was recommendation-only):
        shed MT beam under backlog, restore when caught up; shrink
        the inter-sentence pause as backlog grows (seamless.py)."""
        from .seamless import adaptive_pause_ms
        mt = getattr(self.mt, "mt", self.mt)   # unwrap glossary layer
        if hasattr(mt, "beam_size") and self._base_beam:
            mt.beam_size = 1 if action.startswith("shed") else self._base_beam
        if self._joiner is not None:
            self._joiner.set_sentence_pause_ms(
                adaptive_pause_ms(self.playback_backlog_s
                                  + max(0.0, self.controller.rho - 1.0) * 10))

    def process_text(self, arabic: str, t0=None) -> SentenceResult:
        return self._speak(arabic, t0 or time.time(), {},
                           arabic in self._cache)

    def _speak(self, arabic, t0, stages, cache_hit) -> SentenceResult:
        first_audio = None
        rate = getattr(self.tts, "sample_rate", 16000)
        if self._joiner is None or self._joiner.rate != rate:
            self._joiner = self._ProsodyJoiner(rate=rate)
        joiner = self._joiner
        all_pcm = b""

        def emit_joined(pcm, r, boundary):
            nonlocal first_audio, all_pcm
            joined = joiner.feed(pcm, r, boundary)
            if joined:
                if first_audio is None:
                    first_audio = time.time() - t0
                self._emit_audio(joined, joiner.rate)
                all_pcm += joined

        if cache_hit:
            english, chunks = self._cache[arabic]
            stages["mt"] = 0.0
            self.on_event("english", english)
            for i, (pcm, r) in enumerate(chunks):
                emit_joined(pcm, r,
                            "sentence" if i == len(chunks) - 1 else "clause")
        else:
            t = time.time()
            english = self.mt.translate(arabic)
            stages["mt"] = time.time() - t
            self.on_event("english", english)
            # Adaptive pace (seamless): English spoken much faster than
            # the Arabic sentence leaves audible gaps; slow TTS toward
            # ~82% of the Arabic duration, clamped for naturalness.
            if hasattr(self.tts, "set_length_scale") and stages.get("arabic_s"):
                words = max(1, len(english.split()))
                target = min(max(0.82 * stages["arabic_s"], words * 0.34),
                             words * 0.58)
                self.tts.set_length_scale(target / (words / 2.6))
                stages["length_scale"] = round(self.tts.length_scale, 2)
            t = time.time()
            if hasattr(self.tts, "stream_clause_pcm"):
                clause_stream = self.tts.stream_clause_pcm(english)
            else:
                raw = list(self.tts.stream_pcm(english))
                clause_stream = [(pcm, r, "sentence" if i == len(raw) - 1
                                  else "clause")
                                 for i, (pcm, r) in enumerate(raw)]
            for pcm, r, boundary in clause_stream:
                if first_audio is None:
                    stages.setdefault("tts_first_chunk", time.time() - t)
                emit_joined(pcm, r, boundary)
            stages["tts_total"] = time.time() - t
            self._cache_put(arabic, english, [(all_pcm, joiner.rate)])
        stages["spoken_s"] = round(len(all_pcm) / 2 / joiner.rate, 2)
        stages["seq"] = self.ledger.seq
        self._counter += 1
        wav = self._tmp / f"sentence-{self._counter:04d}.wav"
        audio.write_wav(wav, all_pcm, joiner.rate)
        self.on_event("audio", str(wav))
        result = SentenceResult(arabic, english, wav, time.time() - t0,
                                first_audio or 0.0, cache_hit, stages)
        self.on_event("done", result)
        return result
