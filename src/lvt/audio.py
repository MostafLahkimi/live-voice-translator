"""Audio helpers: WAV I/O (stdlib only), energy VAD sentence chunking,
microphone capture and virtual-mic playback via PulseAudio/PipeWire tools."""
import math
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path


def write_wav(path, pcm16: bytes, sample_rate: int = 16000, channels: int = 1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got {width*8}-bit")
    if ch == 2:  # downmix to mono
        samples = struct.unpack(f"<{len(frames)//2}h", frames)
        mono = [(samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)]
        frames = struct.pack(f"<{len(mono)}h", *mono)
    return frames, rate


def rms_db(pcm16: bytes) -> float:
    if not pcm16:
        return -120.0
    n = len(pcm16) // 2
    samples = struct.unpack(f"<{n}h", pcm16[: n * 2])
    mean_sq = sum(s * s for s in samples) / max(n, 1)
    if mean_sq == 0:
        return -120.0
    return 20 * math.log10(math.sqrt(mean_sq) / 32768.0)


class SentenceChunker:
    """Energy VAD: feed 16-bit mono PCM frames, get complete sentences back.

    A sentence starts when level rises above threshold and ends after
    `silence_end_ms` of quiet (or at `max_sentence_ms`). Pure logic,
    unit-testable without a microphone.
    """

    def __init__(self, sample_rate=16000, threshold_db=-38.0,
                 silence_end_ms=350, min_sentence_ms=300, max_sentence_ms=12000,
                 speculate_after_ms=150, preroll_ms=240,
                 clause_pause_ms=None, min_clause_ms=None,
                 adaptive_threshold=False):
        self.rate = sample_rate
        self.threshold = threshold_db
        self.silence_end = silence_end_ms
        self.min_ms = min_sentence_ms
        self.max_ms = max_sentence_ms
        self._buf = bytearray()
        self._speaking = False
        self._silence_ms = 0.0
        self.speculate_after_ms = speculate_after_ms
        self._speculated = False
        self.speculate_snapshot = None
        # Seamless (2026-12-26): pre-roll ring so the first phoneme is
        # never clipped by VAD onset, and a pending fragment buffer so
        # sub-minimum speech is merged into the next sentence instead
        # of silently dropped.
        self.preroll_ms = preroll_ms
        self._preroll = bytearray()
        self._pending_fragment = bytearray()
        # Continuous-explanation clause streaming: after min_clause_ms
        # of speech, a clause_pause_ms breath ends the chunk (he keeps
        # talking; the next chunk starts immediately). Adaptive
        # threshold tracks the room noise floor so a quiet mic / noisy
        # room does not chop or glue speech.
        self.clause_pause_ms = clause_pause_ms
        self.min_clause_ms = min_clause_ms
        self.adaptive_threshold = adaptive_threshold
        self._noise_floor_db = threshold_db - 14.0

    @property
    def speaking(self):
        return self._speaking

    @property
    def silence_ms(self):
        return self._silence_ms

    def snapshot(self):
        """Current in-progress sentence PCM (for partial/speculative STT)."""
        return bytes(self._buf) if self._speaking else b""

    def feed(self, pcm16: bytes):
        """Return list of completed sentence PCM chunks (possibly empty)."""
        done = []
        frame_ms = (len(pcm16) / 2) / self.rate * 1000.0
        level = rms_db(pcm16)
        if self.adaptive_threshold and not self._speaking:
            # slow EMA of quiet-room level, clamped to sane bounds
            self._noise_floor_db = 0.97 * self._noise_floor_db + 0.03 * level
            self.threshold = max(-52.0, min(-30.0,
                                            self._noise_floor_db + 13.0))
        loud = level > self.threshold
        if loud and not self._speaking:
            # sentence onset: prepend pre-roll + any rescued fragment
            self._buf = bytearray(self._pending_fragment) + bytearray(self._preroll)
            self._pending_fragment = bytearray()
        if loud:
            self._speaking = True
            self._silence_ms = 0.0
            self._speculated = False
            self.speculate_snapshot = None
            self._buf += pcm16
        elif self._speaking:
            self._buf += pcm16  # keep trailing quiet; trimmed by STT anyway
            self._silence_ms += frame_ms
            if (not self._speculated
                    and self._silence_ms >= self.speculate_after_ms):
                # Quiet long enough that the sentence probably ended:
                # caller may start STT now, overlapping the remaining
                # silence wait. Discarded if speech resumes.
                self._speculated = True
                self.speculate_snapshot = bytes(self._buf)
            clause_done = (
                self.clause_pause_ms is not None
                and self.min_clause_ms is not None
                and self._silence_ms >= self.clause_pause_ms
                and (len(self._buf) / 2) / self.rate * 1000.0
                >= self.min_clause_ms)
            if clause_done or self._silence_ms >= self.silence_end:
                chunk = bytes(self._buf)
                self._reset()
                if (len(chunk) / 2) / self.rate * 1000.0 >= self.min_ms:
                    return [chunk]
                # fragment rescue: keep it, merge with next sentence
                self._pending_fragment = bytearray(chunk)
                return []
        if self._speaking:
            dur_ms = (len(self._buf) / 2) / self.rate * 1000.0
            if dur_ms >= self.max_ms:
                # Valley cut (lesson test 2026-12-25): a hard cut at
                # max_ms sliced words in half (الإلكتير|ونات), causing
                # fragment chunks and STT loops. Cut instead at the
                # quietest 90 ms window in the last 2.5 s and keep the
                # remainder as the start of the next sentence.
                cut = self._valley_cut()
                remainder = bytes(self._buf[cut:])
                # If the remainder is essentially silence, it is not a
                # new sentence (lesson test: 0.5 s empty fragment chunk
                # wasted a full STT pass and broke sentence counting).
                if rms_db(remainder) <= self.threshold:
                    done.append(bytes(self._buf))
                    self._reset()
                else:
                    done.append(bytes(self._buf[:cut]))
                    self._buf = bytearray(remainder)
                    self._silence_ms = 0.0
                    self._speculated = False
                    self.speculate_snapshot = None
        # maintain pre-roll ring while not speaking
        if not self._speaking:
            self._preroll += pcm16
            keep = int(self.rate * self.preroll_ms / 1000) * 2
            if len(self._preroll) > keep:
                self._preroll = self._preroll[-keep:]
        return [c for c in done
                if (len(c) / 2) / self.rate * 1000.0 >= self.min_ms]

    def _valley_cut(self) -> int:
        """Byte offset of the quietest point late in the buffer."""
        total = len(self._buf) // 2
        win = int(self.rate * 0.09)
        lo = max(int(self.rate * 3.5), total - int(self.rate * 2.5))
        best_i, best_e = total, None
        step = int(self.rate * 0.03)
        for i in range(lo, max(lo + 1, total - win), step):
            seg = bytes(self._buf[i * 2:(i + win) * 2])
            e = rms_db(seg)
            if best_e is None or e < best_e:
                best_e, best_i = e, i + win // 2
        return best_i * 2

    def flush(self):
        if self._speaking and self._buf:
            chunk = bytes(self._buf)
            self._reset()
            if (len(chunk) / 2) / self.rate * 1000.0 >= self.min_ms:
                return [chunk]
            self._pending_fragment = bytearray(chunk)
        if self._pending_fragment:
            # never drop rescued speech at end of stream
            chunk = bytes(self._pending_fragment)
            self._pending_fragment = bytearray()
            self._reset()
            if rms_db(chunk) > self.threshold:
                return [chunk]
        self._reset()
        return []

    def _reset(self):
        self._buf = bytearray()
        self._speaking = False
        self._silence_ms = 0.0
        self._speculated = False
        self.speculate_snapshot = None


VIRTUAL_MIC_SOURCE = "lvt_virtual_mic"


def is_real_mic_source(name) -> bool:
    """True for a physical microphone source.

    Excludes our own virtual microphone and every sink monitor:
    capturing either hears the translated output (or silence), never
    the speaker. Found on a real PC 2026-12-26: after the virtual
    mic was created and selected in Meet, it became the system
    default source, so default-source capture heard silence and no
    transcript ever appeared.
    """
    if not name:
        return False
    name = name.strip()
    return bool(name) and name != VIRTUAL_MIC_SOURCE \
        and not name.endswith(".monitor")


def parse_pactl_sources(text):
    """Source names from `pactl list short sources` output."""
    names = []
    for line in (text or "").splitlines():
        fields = line.split()
        if len(fields) >= 2:
            names.append(fields[1])
    return names


def select_real_mic_source(sources, default_source=None, override=None):
    """Pick the source to capture the speaker's real voice from.

    An explicit override (LVT_MIC_SOURCE) always wins. Otherwise the
    system default is honoured only while it is a real microphone;
    if it has become the virtual mic / a monitor, fall back to the
    first real microphone. None when no real microphone exists.
    """
    if override and override.strip():
        return override.strip()
    sources = list(sources or [])
    if default_source and default_source.strip() in sources \
            and is_real_mic_source(default_source):
        return default_source.strip()
    for name in sources:
        if is_real_mic_source(name):
            return name
    return None


def _pactl(*args):
    try:
        out = subprocess.run(["pactl", *args], capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout
    except Exception:
        pass
    return ""


def real_mic_source():
    """PulseAudio/PipeWire source name of the real microphone.

    LVT_MIC_SOURCE overrides everything (set it to a name from
    `pactl list short sources` to force a specific microphone).
    Returns None when pactl is unavailable or no real mic is found,
    in which case capture falls back to the system default.
    """
    override = os.environ.get("LVT_MIC_SOURCE", "")
    if override.strip():
        return override.strip()
    if not shutil.which("pactl"):
        return None
    sources = parse_pactl_sources(_pactl("list", "short", "sources"))
    default = _pactl("get-default-source").strip() or None
    return select_real_mic_source(sources, default)


def mic_capture_command(sample_rate=16000, source=None):
    """Command streaming raw s16le mono PCM from the real microphone.

    The device is named explicitly: capturing the default source is
    unsafe here because creating/selecting the LVT virtual mic can
    make IT the default, and then the translator hears itself.
    """
    if shutil.which("parecord"):
        cmd = ["parecord", "--raw", "--format=s16le",
               f"--rate={sample_rate}", "--channels=1"]
        device = source or real_mic_source()
        if device:
            cmd.append(f"--device={device}")
        return cmd
    if shutil.which("arecord"):
        return ["arecord", "-q", "-f", "S16_LE", "-r", str(sample_rate),
                "-c", "1", "-t", "raw"]
    return None


def play_to_virtual_mic(wav_path, sink_name):
    """Play a WAV into the null sink; Meet hears it via the remapped source."""
    if shutil.which("paplay"):
        cmd = ["paplay", f"--device={sink_name}", str(wav_path)]
    elif shutil.which("pw-play"):
        cmd = ["pw-play", f"--target={sink_name}", str(wav_path)]
    else:
        raise RuntimeError("paplay/pw-play not found — install pulseaudio-utils")
    subprocess.run(cmd, check=True)


def play_local(wav_path):
    """Play through the normal speakers (for testing without Meet)."""
    for tool in ("paplay", "pw-play", "aplay"):
        if shutil.which(tool):
            subprocess.run([tool, str(wav_path)], check=True)
            return
    raise RuntimeError("no audio player found (paplay/pw-play/aplay)")


def tone_wav(path, seconds=0.6, freq=440, sample_rate=16000):
    """Fallback beep so the pipeline can be tested with no TTS installed."""
    frames = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / sample_rate)))
        for i in range(int(seconds * sample_rate)))
    write_wav(Path(path), frames, sample_rate)
    return Path(path)


class StreamingPlayer:
    """Persistent raw-PCM player into the virtual mic (or speakers).

    Keeping one paplay process open avoids per-sentence process spawn
    (~50-150 ms) and lets TTS chunks be heard as they are synthesised.
    """

    def __init__(self, sample_rate=16000, sink_name=None):
        self.sample_rate = sample_rate
        self.sink_name = sink_name
        self._proc = None

    def _start(self):
        if shutil.which("paplay"):
            cmd = ["paplay", "--raw", "--format=s16le",
                   f"--rate={self.sample_rate}", "--channels=1"]
            if self.sink_name:
                cmd.append(f"--device={self.sink_name}")
        elif shutil.which("pw-play"):
            cmd = ["pw-play", "--raw", "--format=s16",
                   f"--rate={self.sample_rate}", "--channels=1", "-"]
            if self.sink_name:
                cmd.insert(1, f"--target={self.sink_name}")
        else:
            raise RuntimeError("paplay/pw-play not found — install pulseaudio-utils")
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, pcm16: bytes, sample_rate=None):
        if sample_rate and sample_rate != self.sample_rate:
            pcm16 = resample_pcm16(pcm16, sample_rate, self.sample_rate)
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        try:
            self._proc.stdin.write(pcm16)
            self._proc.stdin.flush()
        except BrokenPipeError:
            self._start()
            self._proc.stdin.write(pcm16)
            self._proc.stdin.flush()

    def close(self):
        if self._proc:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None


def resample_pcm16(pcm16: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample (fast, good enough for speech)."""
    if src_rate == dst_rate or not pcm16:
        return pcm16
    n = len(pcm16) // 2
    samples = struct.unpack(f"<{n}h", pcm16[: n * 2])
    out_n = max(1, int(n * dst_rate / src_rate))
    out = []
    for i in range(out_n):
        pos = i * (n - 1) / max(out_n - 1, 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        out.append(int(samples[lo] * (1 - frac) + samples[hi] * frac))
    return struct.pack(f"<{out_n}h", *out)
