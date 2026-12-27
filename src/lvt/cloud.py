"""Optional NVIDIA cloud mode (build.nvidia.com free NIM trial APIs).

Pipeline, clause by clause (~4-9 s of speech per chunk, so dubbing
starts while he keeps talking — no long silence, then a burst):
  ASR  Parakeet-1.1B RNNT Multilingual (Arabic ar-AR among 25
       languages; hosted Whisper-large-v3 endpoint is deprecated,
       checked 2026-12-27) via NVCF HTTP invocation endpoint.
  MT   NVIDIA-hosted LLM (meta/llama-3.3-70b-instruct default,
       OpenAI-compatible chat completions) prompted for natural
       spoken translation with previous-clause context; it also
       repairs obvious ASR slips. Riva-Translate-4B-Instruct-v2
       (Arabic supported) can be selected via LVT_NVIDIA_LLM_MODEL.
  TTS  Magpie TTS Multilingual (en-US / fr-FR voices) via NVCF
       HTTP /v1/audio/synthesize.

Free tier (checked 2026-12-27): no credits any more; per-model
rate limits, unpublished, ~40 requests/minute reported; NVIDIA
Trial Terms = prototyping/evaluation, not production. Audio and
text are sent to NVIDIA servers — cloud mode is opt-in only.

Key: NVIDIA_API_KEY env var, or ~/.config/lvt/nvidia_api_key
(chmod 600). Never commit it, never paste it in chat. Without a
key (or on network/API failure) every stage falls back to the
offline quality engines, lazily built so cloud mode stays light.

NOTE: request shapes follow NVIDIA's published Try-API examples;
live behaviour is untested until Mustafa supplies his own key.
"""
import io
import json
import os
import urllib.request
import uuid
import wave
from pathlib import Path

from . import audio
from .engines import EngineUnavailable

ASR_FUNCTION_ID = os.environ.get(
    "LVT_NVIDIA_ASR_FUNCTION_ID", "71203149-d3b7-4460-8231-1be2543a1fca")
TTS_FUNCTION_ID = os.environ.get(
    "LVT_NVIDIA_TTS_FUNCTION_ID", "877104f7-e885-42b9-8de8-f6e4c6303969")
LLM_MODEL = os.environ.get("LVT_NVIDIA_LLM_MODEL",
                           "meta/llama-3.3-70b-instruct")
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
VOICES = {"en": ("en-US", "Magpie-Multilingual.EN-US.Aria"),
          "fr": ("fr-FR", "Magpie-Multilingual.FR-FR.Louise")}
LANG_NAMES = {"en": "English", "fr": "French"}


def load_api_key():
    key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if key:
        return key
    path = Path.home() / ".config" / "lvt" / "nvidia_api_key"
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _multipart(fields, file_field=None, file_name=None, file_bytes=None,
               file_type="audio/wav"):
    boundary = "lvt-" + uuid.uuid4().hex
    body = b""
    for name, value in fields.items():
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{name}"\r\n\r\n{value}\r\n').encode()
    if file_field:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{file_field}"; filename="{file_name}"\r\n'
                 f"Content-Type: {file_type}\r\n\r\n").encode()
        body += file_bytes + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, f"multipart/form-data; boundary={boundary}"


def _post(url, body, content_type, api_key, timeout=30, opener=None):
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": content_type,
        "Accept": "application/json, audio/wav",
    })
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=timeout) as resp:
        return resp.read(), resp.headers.get_content_type()


def build_asr_request(pcm16, sample_rate, api_key):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16)
    body, ctype = _multipart(
        {"language": "ar-AR"}, "file", "clause.wav", buf.getvalue())
    url = (f"https://{ASR_FUNCTION_ID}.invocation.api.nvcf.nvidia.com"
           "/v1/audio/transcriptions")
    return url, body, ctype


def parse_asr_response(raw):
    data = json.loads(raw.decode("utf-8", "replace"))
    if isinstance(data, dict):
        for key in ("text", "transcript", "transcription"):
            if data.get(key):
                return str(data[key]).strip()
        results = data.get("results") or []
        if results:
            alt = (results[0].get("alternatives") or [{}])[0]
            return str(alt.get("transcript", "")).strip()
    return ""


class NvidiaCloudSTT:
    def __init__(self, api_key, opener=None):
        self.api_key = api_key
        self.opener = opener
        self.last_confidence = 1.0

    def transcribe(self, pcm16, sample_rate=16000):
        url, body, ctype = build_asr_request(pcm16, sample_rate,
                                             self.api_key)
        raw, _ = _post(url, body, ctype, self.api_key, opener=self.opener)
        return parse_asr_response(raw)


def build_mt_request(text, target_lang, context, api_key):
    lang = LANG_NAMES.get(target_lang, "English")
    system = (
        f"You are a live dubbing translator. Translate the Arabic "
        f"speech clause into natural spoken {lang}, as the speaker "
        f"himself would say it. Keep technical terms, numbers and "
        f"names exact. Silently repair obvious speech-recognition "
        f"slips using the context. Output ONLY the translation, no "
        f"quotes, no explanation.")
    user = text
    if context:
        user = f"Previous clauses (context only): {context}\n\nTranslate: {text}"
    payload = {"model": LLM_MODEL, "temperature": 0.2, "top_p": 0.9,
               "max_tokens": 400,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    return CHAT_URL, json.dumps(payload).encode(), "application/json"


def parse_mt_response(raw):
    data = json.loads(raw.decode("utf-8", "replace"))
    return data["choices"][0]["message"]["content"].strip().strip('"')


class NvidiaCloudMT:
    def __init__(self, api_key, target_lang="en", opener=None):
        self.api_key = api_key
        self.target_lang = target_lang
        self.opener = opener
        self._context = ""

    def translate(self, text):
        if not text.strip():
            return ""
        url, body, ctype = build_mt_request(
            text, self.target_lang, self._context, self.api_key)
        raw, _ = _post(url, body, ctype, self.api_key, opener=self.opener)
        out = parse_mt_response(raw)
        self._context = (self._context + " " + text)[-400:]
        return out


def build_tts_request(text, target_lang, api_key):
    language, voice = VOICES.get(target_lang, VOICES["en"])
    body, ctype = _multipart({
        "text": text, "language": language, "voice": voice,
        "encoding": "LINEAR_PCM", "sample_rate_hz": "22050"})
    url = (f"https://{TTS_FUNCTION_ID}.invocation.api.nvcf.nvidia.com"
           "/v1/audio/synthesize")
    return url, body, ctype


def parse_tts_response(raw):
    """WAV bytes -> (pcm16, rate); raw PCM assumed 22050 if no header."""
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            return w.readframes(w.getnframes()), w.getframerate()
    except (wave.Error, EOFError):
        return raw, 22050


class NvidiaCloudTTS:
    sample_rate = 22050

    def __init__(self, api_key, target_lang="en", opener=None):
        self.api_key = api_key
        self.target_lang = target_lang
        self.opener = opener
        self.length_scale = 1.0

    def set_length_scale(self, scale):
        self.length_scale = scale  # Magpie has no rate knob here

    def stream_pcm(self, text):
        url, body, ctype = build_tts_request(
            text, self.target_lang, self.api_key)
        raw, _ = _post(url, body, ctype, self.api_key, opener=self.opener)
        pcm, rate = parse_tts_response(raw)
        if pcm:
            yield pcm, rate

    def stream_clause_pcm(self, text):
        from .engines import split_clauses
        clauses = split_clauses(text)
        for i, clause in enumerate(clauses):
            for pcm, rate in self.stream_pcm(clause):
                yield pcm, rate, ("sentence" if i == len(clauses) - 1
                                  else "clause")


class _Fallback:
    """Cloud first; on any failure, lazily build offline engine once."""

    def __init__(self, cloud, offline_factory, label, warnings):
        self.cloud = cloud
        self._factory = offline_factory
        self._offline = None
        self.label = label
        self.warnings = warnings
        self._warned = False
        self.sample_rate = getattr(cloud, "sample_rate", 16000)

    def _offline_engine(self):
        if self._offline is None:
            self._offline = self._factory()
        return self._offline

    def _fail(self, exc):
        if not self._warned:
            self.warnings.append(
                f"NVIDIA cloud {self.label} unavailable ({exc}); "
                "using offline quality engine")
            self._warned = True
        return self._offline_engine()


class FallbackSTT(_Fallback):
    @property
    def last_confidence(self):
        return getattr(self.cloud, "last_confidence", 1.0)

    def transcribe(self, pcm16, sample_rate=16000):
        try:
            text = self.cloud.transcribe(pcm16, sample_rate)
            if text:
                return text
            raise EngineUnavailable("empty cloud transcript")
        except Exception as e:
            return self._fail(e).transcribe(pcm16, sample_rate)


class FallbackMT(_Fallback):
    def translate(self, text):
        try:
            out = self.cloud.translate(text)
            if out:
                return out
            raise EngineUnavailable("empty cloud translation")
        except Exception as e:
            return self._fail(e).translate(text)


class FallbackTTS(_Fallback):
    def set_length_scale(self, scale):
        self.cloud.set_length_scale(scale)

    def stream_pcm(self, text):
        try:
            chunks = list(self.cloud.stream_pcm(text))
            if not chunks:
                raise EngineUnavailable("empty cloud audio")
            yield from chunks
        except Exception as e:
            yield from self._fail(e).stream_pcm(text)

    def stream_clause_pcm(self, text):
        try:
            chunks = list(self.cloud.stream_clause_pcm(text))
            if not chunks:
                raise EngineUnavailable("empty cloud audio")
            yield from chunks
        except Exception as e:
            eng = self._fail(e)
            if hasattr(eng, "stream_clause_pcm"):
                yield from eng.stream_clause_pcm(text)
            else:
                for pcm, rate in eng.stream_pcm(text):
                    yield pcm, rate, "sentence"


def build_cloud_engines(config, warnings):
    """Cloud engines with offline-quality fallback (lazy)."""
    from dataclasses import replace

    from .engines import build_engines
    offline_config = replace(config, mode="quality")
    cache = {}

    def offline():
        if "engines" not in cache:
            cache["engines"] = build_engines(offline_config)
            warnings.extend(cache["engines"][3])
        return cache["engines"]

    key = load_api_key()
    if not key:
        warnings.append(
            "NVIDIA_API_KEY not set — cloud mode falls back to offline "
            "quality. Get a free key: docs/CLOUD-NVIDIA.md")
        stt, mt, tts, _ = offline()
        return stt, mt, tts, warnings
    stt = FallbackSTT(NvidiaCloudSTT(key), lambda: offline()[0],
                      "ASR", warnings)
    mt = FallbackMT(NvidiaCloudMT(key, config.target_lang),
                    lambda: offline()[1], "MT", warnings)
    tts = FallbackTTS(NvidiaCloudTTS(key, config.target_lang),
                      lambda: offline()[2], "TTS", warnings)
    return stt, mt, tts, warnings
