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
        # TK-JBM joint bilingual memory (bilingual_memory.py): both
        # languages stored together; glossary pairs pinned, session
        # heads/sentences with audio under a 32 MB byte budget so a
        # 4 GB PC stays light. Committed head = stable prefix of a
        # partial transcript, translated+synthesised during speech.
        from .bilingual_memory import JointBilingualMemory
        self.joint = JointBilingualMemory()
        try:
            self.joint.preload_glossary(
                getattr(config, "target_lang", "en"))
        except Exception:
            pass
        self._committed = None   # dict(arabic, english, pcm, rate)
        self._last_partial = ""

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

    def _partial_stt(self):
        stt = getattr(self.stt, "primary", self.stt)
        return getattr(stt, "partial", None) or getattr(
            self.stt, "partial", None) or stt

    def prepare_speculative(self, pcm16: bytes, kind="speculative"):
        """Background snapshot work. kind='partial' (mid-sentence):
        cheap partial STT (tiny in fast mode), then TK-JBM stable-
        prefix commit — translate+synthesise only the committed
        bilingual head, during speech. kind='speculative' (150 ms
        quiet, near-complete): full transcribe+translate+synthesise
        into cache + joint memory. Returns arabic text or None."""
        with self._lock:
            if kind == "partial":
                import time as _t
                _t0 = _t.time()
                arabic = self._clean(self._partial_stt().transcribe(
                    pcm16, self.config.sample_rate), pcm16)
                self._partial_stt_s = _t.time() - _t0
                if arabic:
                    self.commit_partial(arabic)
                    self.on_event("partial", arabic)
                return arabic or None
            arabic = self._clean(self.stt.transcribe(
                pcm16, self.config.sample_rate), pcm16)
            if not arabic or arabic in self._cache:
                return arabic or None
            english = self.mt.translate(arabic)
            chunks = list(self.tts.stream_pcm(english))
            self._cache_put(arabic, english, chunks)
            if chunks:
                self.joint.put(arabic, english,
                               b"".join(c for c, _ in chunks),
                               chunks[0][1])
            self.on_event("partial", arabic)
            return arabic

    def commit_partial(self, partial_arabic: str):
        """TK-JBM commit: lock the stable head of a partial
        transcript, translate+synthesise it now (during speech),
        store both languages + audio as one joint record. Only a
        strictly longer head replaces the previous commit, so each
        word is translated once. Returns committed head or None."""
        from .bilingual_memory import commit_horizon, common_prefix_words
        head = commit_horizon(partial_arabic)
        # Local-agreement witness: if a previous partial exists, the
        # head must also agree with it (guards tiny-STT flicker).
        if head and self._last_partial:
            agree = common_prefix_words(head, self._last_partial)
            if len(agree.split()) >= 3:
                head = agree
        self._last_partial = partial_arabic
        if not head:
            return None
        if self._committed and len(head.split()) <= len(
                self._committed["arabic"].split()):
            return self._committed
        # Repair STT-mangled head words (EFTR resonance) before MT:
        # a fragment mistranslation is spoken first and cannot be
        # unsaid, so head quality gates the whole sentence.
        resonator = getattr(self.mt, "_resonator", None)
        if resonator is not None:
            head = resonator.resonate(head)
        import time as _t
        t_commit = _t.time()
        hit = self.joint.get(head)
        if hit and hit["pcm"]:
            english, pcm, rate = hit["target"], hit["pcm"], hit["rate"]
            self._commit_first_audio_s = 0.0
        else:
            english = hit["target"] if hit else self.mt.translate(head)
            # Stream clause by clause: first head audio is ready
            # after the first clause, not the whole head synthesis.
            chunks, first_at = [], None
            stream = (self.tts.stream_clause_pcm(english)
                      if hasattr(self.tts, "stream_clause_pcm")
                      else [(c, r, "clause")
                            for c, r in self.tts.stream_pcm(english)])
            for c, r, _b in stream:
                if first_at is None:
                    first_at = _t.time() - t_commit
                chunks.append((c, r))
            self._commit_first_audio_s = first_at or 0.0
            pcm = b"".join(c for c, _ in chunks)
            rate = chunks[0][1] if chunks else getattr(
                self.tts, "sample_rate", 16000)
            self.joint.put(head, english, pcm, rate)
        self._committed = {"arabic": head, "english": english,
                           "pcm": pcm, "rate": rate}
        self.on_event("committed", head)
        return self._committed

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
        committed, self._committed = self._committed, None
        self._last_partial = ""
        head_emitted_at = None
        if committed and committed["pcm"] and not speculative_arabic:
            # TK-JBM: head audio was ready during speech; emit it
            # NOW, before final STT. First-audio-after-end ~0; tail
            # processing hides under the head's spoken duration.
            if self._joiner is None or self._joiner.rate != committed["rate"]:
                self._joiner = self._ProsodyJoiner(rate=committed["rate"])
            joined = self._joiner.feed(committed["pcm"],
                                       committed["rate"], "clause")
            if joined:
                self._emit_audio(joined, self._joiner.rate)
                head_emitted_at = time.time() - t0
                stages["head_arabic"] = committed["arabic"]
                stages["head_english"] = committed["english"]
                stages["head_spoken_s"] = round(
                    len(joined) / 2 / self._joiner.rate, 2)
                stages["_head_pcm"] = joined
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
        if head_emitted_at is not None:
            # Tail = final words beyond the committed head (common
            # prefix guard if final STT revised a head word: never
            # re-speak the agreed part).
            from .bilingual_memory import align_tail
            tail, agree_ratio = align_tail(committed["arabic"], arabic)
            stages["head_agree_ratio"] = agree_ratio
            stages["tail_words"] = len(tail.split())
            if tail:
                result = self._speak(tail, t0, stages, False)
                result.arabic = arabic
                result.english = (committed["english"].rstrip(". ")
                                  + " " + result.english).strip()
            else:
                result = self._speak(committed["arabic"], t0, stages,
                                     True, prebuilt=committed)
                result.arabic = arabic
            result.first_audio_s = head_emitted_at
            result.cache_hit = True
            self.controller.observe(t0, result.latency_s)
            result.stages["rho"] = round(self.controller.rho, 3)
            result.stages["queue_action"] = self.controller.action()
            self._apply_queue_action(result.stages["queue_action"])
            result.stages.pop("_head_pcm", None)
            return result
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
        hit = self.joint.get(arabic)
        return self._speak(arabic, t0 or time.time(), {},
                           arabic in self._cache and not (hit and hit["pcm"]))

    def _speak(self, arabic, t0, stages, cache_hit, prebuilt=None) -> SentenceResult:
        first_audio = None
        rate = getattr(self.tts, "sample_rate", 16000)
        if self._joiner is None or self._joiner.rate != rate:
            self._joiner = self._ProsodyJoiner(rate=rate)
        joiner = self._joiner
        # TK-JBM head already emitted by process_pcm: count it in
        # spoken duration / wav, never re-emit it.
        all_pcm = stages.get("_head_pcm", b"") if prebuilt is None else b""

        def emit_joined(pcm, r, boundary):
            nonlocal first_audio, all_pcm
            joined = joiner.feed(pcm, r, boundary)
            if joined:
                if first_audio is None:
                    first_audio = time.time() - t0
                self._emit_audio(joined, joiner.rate)
                all_pcm += joined

        if prebuilt is not None:
            english = prebuilt["english"]
            chunks = [(stages.get("_head_pcm") or prebuilt["pcm"],
                       prebuilt["rate"])]
            stages["mt"] = 0.0
            stages["joint_hit"] = True
            self.on_event("english", english)
            # head already emitted by process_pcm; do not re-emit
            all_pcm = chunks[0][0]
            first_audio = 0.0
        elif cache_hit and arabic in self._cache:
            english, chunks = self._cache[arabic]
            stages["mt"] = 0.0
            self.on_event("english", english)
            for i, (pcm, r) in enumerate(chunks):
                emit_joined(pcm, r,
                            "sentence" if i == len(chunks) - 1 else "clause")
        else:
            t = time.time()
            hit = self.joint.get(arabic)
            if hit and hit["pcm"]:
                # TK-JBM joint hit: both languages + audio already
                # stored together; skip MT and TTS entirely.
                english = hit["target"]
                stages["mt"] = 0.0
                stages["joint_hit"] = True
                self.on_event("english", english)
                emit_joined(hit["pcm"], hit["rate"], "sentence")
                stages["tts_total"] = 0.0
                stages["spoken_s"] = round(
                    len(all_pcm) / 2 / joiner.rate, 2)
                stages["seq"] = self.ledger.seq
                self._counter += 1
                wav = self._tmp / f"sentence-{self._counter:04d}.wav"
                audio.write_wav(wav, all_pcm, joiner.rate)
                self.on_event("audio", str(wav))
                result = SentenceResult(arabic, english, wav,
                                        time.time() - t0,
                                        first_audio or 0.0, True, stages)
                self.on_event("done", result)
                return result
            english = hit["target"] if hit else self.mt.translate(arabic)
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
            self.joint.put(arabic, english, all_pcm, joiner.rate)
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
