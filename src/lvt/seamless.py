"""Seamless continuous-speech layer — no cuts, no dropped sentences.

Designed 2026-12-26 after Mustafa's requirement: continuous lesson
speech with no interruptions/cuts, so listeners understand everything.
The 2026-12-25/26 lesson tests showed the audible failures are not
only mistranslation: sentences split mid-word at the max-length cut,
empty fragment chunks, clause-by-clause TTS joins with arbitrary
silence/loudness jumps, playback blocking the processing worker, and
a queue controller that recommended load-shedding nobody applied.

Math grounding (ingredients established; combination/costs ours):
- Lindley recursion for the listener timeline: if sentence n is
  ready at R_n with spoken duration D_n, playback starts at
      P_n = max(R_n, P_{n-1} + D_{n-1} + pause)
  and the audible gap is G_n = P_n - (P_{n-1}+D_{n-1}). Keeping
  G_n <= ~0.25 s is the seamlessness objective; the scheduler
  shrinks the inter-sentence pause as backlog grows (control law
  pause = clamp(0.22 - 0.03*backlog_s, 0.07, 0.22)) and the queue
  controller sheds beam/speculation before gaps can explode.
- Equal-power crossfade at clause joins: gains cos/sin keep total
  power constant (cos^2+sin^2=1), so joins have no loudness dip.
- RMS loudness normalisation per clause to a fixed target with
  clamped gain: consecutive clauses/sentences arrive at the same
  perceived level instead of jumping.
- Tapered clause scheduling: clause word budgets grow geometrically
  (6, 10, 16, 24...). First audio waits only for a short clause,
  later clauses are long enough for natural prosody; number of
  joins is O(log words) instead of O(words/9).
- Exactly-once sentence ledger: sequence numbers + consecutive
  duplicate suppression (speculative/final double-emission) +
  fragment rescue (a short chunk is held and merged with the next
  instead of being dropped or spoken as a fragment).
"""
import math
import re
import struct
import threading
import time
from collections import deque

# ---------------------------------------------------------- clause taper
_BREAK_WORDS = ("and", "but", "so", "because", "which", "that", "with",
                "from", "into", "between", "when", "while", "where",
                "et", "mais", "donc", "parce", "qui", "que", "avec",
                "dans", "entre", "quand")
_SENT_SPLIT = re.compile(r"(?<=[.!?;:…])\s+")


def tapered_clauses(text, budgets=(6, 10, 16, 24, 36)):
    """Split text into speakable clauses with growing word budgets.

    Sentence punctuation always breaks (prosody). Inside a sentence,
    breaks prefer conjunctions/prepositions near the budget; the
    first clause is short for fast first-audio, later ones long for
    natural intonation and fewer audible joins.
    """
    text = (text or "").strip()
    if not text:
        return []
    out = []
    for sentence in _SENT_SPLIT.split(text):
        words = sentence.split()
        idx = 0
        while words:
            budget = budgets[min(idx, len(budgets) - 1)]
            idx += 1
            if len(words) <= budget + 3:
                out.append(" ".join(words))
                break
            cut = budget
            # prefer a natural break at/just after the budget
            for i in range(min(len(words) - 1, budget + 4), max(2, budget - 4), -1):
                if words[i].strip(",").lower() in _BREAK_WORDS:
                    cut = i
                    break
            else:
                # or a comma near the budget
                for i in range(min(len(words) - 1, budget + 3), 2, -1):
                    if words[i - 1].endswith(","):
                        cut = i
                        break
            out.append(" ".join(words[:cut]))
            words = words[cut:]
    return [c for c in out if c.strip()] or [text]


# ------------------------------------------------------------- PCM utils
def _samples(pcm):
    n = len(pcm) // 2
    return list(struct.unpack(f"<{n}h", pcm[: n * 2]))


def _pack(samples):
    return struct.pack(f"<{len(samples)}h",
                       *[max(-32768, min(32767, int(s))) for s in samples])


def trim_silence(pcm, rate, threshold_db=-45.0, keep_ms=25):
    """Trim leading/trailing near-silence, keeping a small margin so
    clause joins do not stack arbitrary Piper silence into gaps."""
    if not pcm:
        return pcm
    samples = _samples(pcm)
    thresh = 32768 * (10 ** (threshold_db / 20.0))
    win = max(1, int(rate * 0.01))          # 10 ms energy windows
    loud = [i for i in range(0, len(samples), win)
            if max((abs(s) for s in samples[i:i + win]), default=0) > thresh]
    if not loud:
        return b""
    keep = int(rate * keep_ms / 1000)
    lo = max(0, loud[0] - keep)
    hi = min(len(samples), loud[-1] + win + keep)
    return _pack(samples[lo:hi])


def normalize_rms(pcm, target_db=-20.0, max_gain_db=12.0):
    """Scale clause to a fixed RMS level, gain clamped so noise in a
    quiet clause is never amplified into a jump."""
    if not pcm:
        return pcm
    samples = _samples(pcm)
    rms = math.sqrt(sum(s * s for s in samples) / max(len(samples), 1))
    if rms < 30:
        return pcm
    target = 32768 * (10 ** (target_db / 20.0))
    gain = target / rms
    limit = 10 ** (max_gain_db / 20.0)
    gain = max(1.0 / limit, min(limit, gain))
    if abs(gain - 1.0) < 0.03:
        return pcm
    return _pack([s * gain for s in samples])


def silence_pcm(ms, rate):
    return b"\x00\x00" * int(rate * ms / 1000)


class ProsodyJoiner:
    """Stateful clause joiner: trim + normalise each clause, hold back
    a 12 ms tail and equal-power crossfade it into the next clause,
    inserting a controlled pause only at sentence boundaries."""

    def __init__(self, rate=22050, clause_pause_ms=45,
                 sentence_pause_ms=210, crossfade_ms=12):
        self.rate = rate
        self.clause_pause_ms = clause_pause_ms
        self.sentence_pause_ms = sentence_pause_ms
        self.xf = int(rate * crossfade_ms / 1000)
        self._tail = []          # held-back samples for crossfade
        self._pending_pause_ms = 0

    def set_sentence_pause_ms(self, ms):
        self.sentence_pause_ms = max(60, min(260, int(ms)))

    def feed(self, pcm, rate, boundary="clause"):
        """Return joined PCM ready to emit (may be empty)."""
        if rate != self.rate:
            from .audio import resample_pcm16
            pcm = resample_pcm16(pcm, rate, self.rate)
        pcm = normalize_rms(trim_silence(pcm, self.rate))
        if not pcm:
            return b""
        samples = _samples(pcm)
        out = []
        if self._pending_pause_ms:
            out += [0] * int(self.rate * self._pending_pause_ms / 1000)
            self._pending_pause_ms = 0
        if self._tail and len(samples) > self.xf:
            # equal-power crossfade: cos^2 + sin^2 = 1
            head, rest = samples[: self.xf], samples[self.xf:]
            for i in range(self.xf):
                a = (i + 0.5) / self.xf * math.pi / 2
                out.append(self._tail[i] * math.cos(a) + head[i] * math.sin(a))
            out += rest
        else:
            out += self._tail + samples
        # hold back the tail for the next join; at a sentence boundary
        # flush it and schedule the controlled inter-sentence pause
        if boundary == "sentence":
            self._tail = []
            self._pending_pause_ms = self.sentence_pause_ms
            return _pack(out)
        if len(out) > self.xf:
            self._tail = out[-self.xf:]
            out = out[: -self.xf]
        else:
            self._tail = out
            out = []
        if self.clause_pause_ms:
            # clause pause rides before the held tail is crossfaded;
            # emit it now so timing is preserved in the stream
            out += [0] * int(self.rate * self.clause_pause_ms / 1000)
        return _pack(out)

    def flush(self):
        out = _pack(self._tail)
        self._tail = []
        self._pending_pause_ms = 0
        return out


# ------------------------------------------------- exactly-once ledger
class SentenceLedger:
    """Sequence + duplicate suppression + fragment rescue decisions.

    A chunk shorter than `fragment_s` (or transcript <3 words) is
    not a sentence: held and merged with the next chunk's audio so
    its words are never dropped or spoken as a fragment. Identical
    consecutive transcripts (speculative/final double emission) are
    spoken once.
    """

    def __init__(self, fragment_s=1.1, fragment_words=3, dup_window_s=4.0):
        self.fragment_s = fragment_s
        self.fragment_words = fragment_words
        self.dup_window_s = dup_window_s
        self.seq = 0
        self._last_text = ""
        self._last_t = 0.0
        self.dropped_duplicates = 0
        self.merged_fragments = 0

    def is_fragment_audio(self, duration_s):
        return duration_s < self.fragment_s

    def accept(self, text, now=None):
        """True if this transcript should be spoken (not a duplicate)."""
        now = time.time() if now is None else now
        norm = re.sub(r"\s+", " ", (text or "").strip().lower())
        if norm and norm == self._last_text and now - self._last_t < self.dup_window_s:
            self.dropped_duplicates += 1
            return False
        self._last_text = norm
        self._last_t = now
        self.seq += 1
        return True


# ------------------------------------------- listener timeline (Lindley)
def listener_timeline(ready_times, durations, pause_s=0.21):
    """Lindley recursion: playback starts, audible gaps between
    sentences. ready_times/durations in stream seconds."""
    starts, gaps = [], []
    prev_end = None
    for ready, dur in zip(ready_times, durations):
        if prev_end is None:
            start = ready
        else:
            start = max(ready, prev_end + pause_s)
            gaps.append(start - prev_end)
        starts.append(start)
        prev_end = start + dur
    return starts, gaps


def adaptive_pause_ms(backlog_s):
    """Control law: full natural pause when caught up, shrinking as
    backlog grows so the listener stream stays continuous."""
    return int(max(70, min(220, 220 - 30 * max(0.0, backlog_s))))


class PlaybackQueue:
    """Dedicated playback thread: writing to paplay can block for the
    whole spoken duration; that must never stall STT/MT of the next
    sentence (a measured source of gaps). Bounded queue = backpressure
    signal for the latency controller, never silent dropping."""

    def __init__(self, sink, max_items=64):
        self._sink = sink               # callable(pcm, rate)
        self._q = deque()
        self._cond = threading.Condition()
        self._max = max_items
        self._stop = False
        self.played_s = 0.0
        self.enqueued_s = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, pcm, rate):
        if not pcm:
            return
        with self._cond:
            while len(self._q) >= self._max and not self._stop:
                self._cond.wait(timeout=1.0)
            self._q.append((pcm, rate))
            self.enqueued_s += len(pcm) / 2 / rate
            self._cond.notify()

    @property
    def backlog_s(self):
        return max(0.0, self.enqueued_s - self.played_s)

    def _run(self):
        while True:
            with self._cond:
                while not self._q and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop and not self._q:
                    return
                pcm, rate = self._q.popleft()
                self._cond.notify_all()
            try:
                self._sink(pcm, rate)
            except Exception:
                pass
            self.played_s += len(pcm) / 2 / rate

    def close(self, drain=True, timeout=10.0):
        if drain:
            deadline = time.time() + timeout
            while self.backlog_s > 0.01 and time.time() < deadline:
                time.sleep(0.05)
        with self._cond:
            self._stop = True
            self._cond.notify_all()
