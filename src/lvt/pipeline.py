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
        self.controller = QueueController()

    # ------------------------------------------------------------ audio out
    def _emit_audio(self, pcm, rate):
        if callable(self.output):
            self.output(pcm, rate)
        elif self.output in ("virtual", "local"):
            if self._player is None:
                sink = self.config.sink_name if self.output == "virtual" else None
                self._player = audio.StreamingPlayer(
                    sample_rate=getattr(self.tts, "sample_rate", 16000),
                    sink_name=sink)
            self._player.write(pcm, rate)

    def close(self):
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
        self.on_event("arabic", arabic)
        result = self._speak(arabic, t0, stages, cache_hit)
        self.controller.observe(t0, result.latency_s)
        result.stages["rho"] = round(self.controller.rho, 3)
        result.stages["queue_action"] = self.controller.action()
        return result

    def process_text(self, arabic: str, t0=None) -> SentenceResult:
        return self._speak(arabic, t0 or time.time(), {},
                           arabic in self._cache)

    def _speak(self, arabic, t0, stages, cache_hit) -> SentenceResult:
        first_audio = None
        if cache_hit:
            english, chunks = self._cache[arabic]
            stages["mt"] = 0.0
            self.on_event("english", english)
            all_pcm, rate = b"", getattr(self.tts, "sample_rate", 16000)
            for pcm, r in chunks:
                if first_audio is None:
                    first_audio = time.time() - t0
                self._emit_audio(pcm, r)
                all_pcm += pcm
                rate = r
        else:
            t = time.time()
            english = self.mt.translate(arabic)
            stages["mt"] = time.time() - t
            self.on_event("english", english)
            all_pcm, rate = b"", getattr(self.tts, "sample_rate", 16000)
            t = time.time()
            for pcm, r in self.tts.stream_pcm(english):
                if first_audio is None:
                    first_audio = time.time() - t0
                    stages["tts_first_chunk"] = time.time() - t
                self._emit_audio(pcm, r)
                all_pcm += pcm
                rate = r
            stages["tts_total"] = time.time() - t
            self._cache_put(arabic, english, [(all_pcm, rate)])
        self._counter += 1
        wav = self._tmp / f"sentence-{self._counter:04d}.wav"
        audio.write_wav(wav, all_pcm, rate)
        self.on_event("audio", str(wav))
        result = SentenceResult(arabic, english, wav, time.time() - t0,
                                first_audio or 0.0, cache_hit, stages)
        self.on_event("done", result)
        return result
