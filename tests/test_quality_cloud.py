"""Quality/cloud upgrade tests: clause streaming, cloud requests,
fallback. No network, no models."""
import io
import json
import math
import struct
import sys
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lvt import audio, cloud  # noqa: E402
from lvt.config import Config  # noqa: E402


def tone(seconds, rate=16000, amp=9000):
    return b"".join(struct.pack(
        "<h", int(amp * math.sin(2 * math.pi * 220 * i / rate)))
        for i in range(int(rate * seconds)))


def silence(seconds, rate=16000):
    return b"\x00\x00" * int(rate * seconds)


def feed_all(chunker, pcm):
    out, frame = [], 960  # 30 ms
    for i in range(0, len(pcm), frame):
        out.extend(chunker.feed(pcm[i:i + frame]))
    out.extend(chunker.flush())
    return out


class TestQualityCloud(unittest.TestCase):
    def test_clause_streaming_continuous_speech(self):
        """Continuous explanation with short breaths emits clause chunks
        while he keeps talking, not one giant chunk at the end."""
        cfg = Config(mode="quality")
        chunker = audio.SentenceChunker(**cfg.chunker_kwargs())
        pcm = b"".join(tone(4) + silence(0.45) for _ in range(3))
        chunks = feed_all(chunker, pcm)
        assert len(chunks) >= 3
        for c in chunks:
            assert len(c) / 2 / 16000 <= 9.5


    def test_fast_mode_chunker_unchanged(self):
        kwargs = Config(mode="fast").chunker_kwargs()
        assert kwargs["silence_end_ms"] == 350
        assert "clause_pause_ms" not in kwargs


    def test_cloud_chunker_same_as_quality(self):
        assert (Config(mode="cloud").chunker_kwargs()
                == Config(mode="quality").chunker_kwargs())


    class FakeResp:
        def __init__(self, raw, ctype="application/json"):
            self._raw = raw
            self.headers = self
            self._ctype = ctype

        def read(self):
            return self._raw

        def get_content_type(self):
            return self._ctype

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False


    def test_asr_request_and_parse(self):
        seen = {}

        def opener(req, timeout=None):
            seen["url"] = req.full_url
            seen["auth"] = req.headers.get("Authorization")
            seen["body"] = req.data
            return self.FakeResp(json.dumps({"text": "مرحبا بالعالم"}).encode())

        stt = cloud.NvidiaCloudSTT("nvapi-test", opener=opener)
        assert stt.transcribe(tone(1)) == "مرحبا بالعالم"
        assert "invocation.api.nvcf.nvidia.com/v1/audio/transcriptions" in seen["url"]
        assert seen["auth"] == "Bearer nvapi-test"
        assert b"ar-AR" in seen["body"] and b"clause.wav" in seen["body"]


    def test_mt_request_context_and_parse(self):
        seen = {}

        def opener(req, timeout=None):
            seen["payload"] = json.loads(req.data)
            return self.FakeResp(json.dumps({"choices": [{"message": {
                "content": "Hello world."}}]}).encode())

        mt = cloud.NvidiaCloudMT("nvapi-test", "en", opener=opener)
        assert mt.translate("مرحبا بالعالم") == "Hello world."
        assert seen["payload"]["model"] == cloud.LLM_MODEL
        assert "natural spoken English" in seen["payload"]["messages"][0]["content"]
        mt.translate("كيف حالك")
        assert "مرحبا بالعالم" in seen["payload"]["messages"][1]["content"]


    def test_tts_request_and_wav_parse(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(22050)
            w.writeframes(tone(0.2, rate=22050))

        def opener(req, timeout=None):
            assert b"Magpie-Multilingual.FR-FR.Louise" in req.data
            assert b"fr-FR" in req.data
            return self.FakeResp(buf.getvalue(), "audio/wav")

        tts = cloud.NvidiaCloudTTS("nvapi-test", "fr", opener=opener)
        chunks = list(tts.stream_pcm("Bonjour"))
        assert chunks and chunks[0][1] == 22050


    def test_fallback_to_offline_on_cloud_failure(self):
        class Boom:
            def transcribe(self, pcm, rate=16000):
                raise OSError("no network")

        class Offline:
            def transcribe(self, pcm, rate=16000):
                return "نص محلي"

        warnings = []
        stt = cloud.FallbackSTT(Boom(), lambda: Offline(), "ASR", warnings)
        assert stt.transcribe(b"") == "نص محلي"
        assert warnings and "offline" in warnings[0]


    def test_key_loading_env(self):
        import os
        old = os.environ.get("NVIDIA_API_KEY")
        os.environ["NVIDIA_API_KEY"] = "nvapi-env"
        try:
            assert cloud.load_api_key() == "nvapi-env"
        finally:
            if old is None:
                del os.environ["NVIDIA_API_KEY"]
            else:
                os.environ["NVIDIA_API_KEY"] = old


if __name__ == "__main__":
    unittest.main()
