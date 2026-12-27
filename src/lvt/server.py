"""Model server for the Rust core (lvt-core).

Rust owns capture + VAD + orchestration + playback streaming (low,
predictable overhead). This process owns only ML inference
(Whisper STT -> Argos/CTranslate2 MT -> Piper TTS), which is where
nearly all latency lives regardless of language.

Protocol (stdin/stdout, binary framed):
  frame = 1-byte type + 4-byte big-endian length + payload
  Requests (Rust -> server):
    'P' partial/speculative: payload = raw s16le 16 kHz PCM snapshot
    'F' final sentence:      payload = raw s16le 16 kHz PCM
    'R' reuse speculative:   payload = empty (play cached partial audio)
    'Q' quit
  Responses (server -> Rust):
    'H' hello JSON {sample_rate, mode, warnings}
    'T' text JSON {kind: partial|arabic|english, text}
    'A' audio chunk: raw s16le PCM at hello sample_rate
    'D' done JSON {arabic, english, first_audio_s, latency_s, cache_hit}
    'E' error JSON {error}
"""
import argparse
import json
import struct
import sys
import threading

from . import audio
from .config import Config
from .engines import build_engines, warm_up
from .pipeline import Pipeline


def read_frame(stream):
    head = stream.read(5)
    if len(head) < 5:
        return None, b""
    length = struct.unpack(">I", head[1:5])[0]
    payload = b""
    while len(payload) < length:
        chunk = stream.read(length - len(payload))
        if not chunk:
            break
        payload += chunk
    return chr(head[0]), payload


def write_frame(stream, kind: str, payload: bytes):
    stream.write(kind.encode() + struct.pack(">I", len(payload)) + payload)
    stream.flush()


def main(argv=None):
    p = argparse.ArgumentParser(description="LVT model server")
    p.add_argument("--mode", default="fast", choices=["cloud", "quality", "fast", "turbo", "max"])
    p.add_argument("--lang", default="en")
    p.add_argument("--whisper-model", default="")
    args = p.parse_args(argv)

    config = Config(target_lang=args.lang, mode=args.mode,
                    whisper_model=args.whisper_model)
    stt, mt, tts, warnings = build_engines(config)
    warm_up(stt, mt, tts)

    out = sys.stdout.buffer
    lock = threading.Lock()

    def send(kind, payload):
        with lock:
            write_frame(out, kind, payload)

    def on_event(kind, payload):
        if kind in ("partial", "arabic", "english"):
            send("T", json.dumps({"kind": kind, "text": payload},
                                 ensure_ascii=False).encode())

    rate = getattr(tts, "sample_rate", 16000)
    pipeline = Pipeline(config, stt, mt, tts, on_event=on_event,
                        output=lambda pcm, r: send(
                            "A", audio.resample_pcm16(pcm, r, rate)))
    send("H", json.dumps({"sample_rate": rate, "mode": args.mode,
                          "warnings": warnings}).encode())

    last_partial_arabic = None
    inp = sys.stdin.buffer
    while True:
        kind, payload = read_frame(inp)
        if kind is None or kind == "Q":
            break
        try:
            if kind == "P":
                last_partial_arabic = pipeline.prepare_speculative(payload)
            elif kind == "F":
                result = pipeline.process_pcm(payload)
                if result:
                    send("D", json.dumps({
                        "arabic": result.arabic, "english": result.english,
                        "first_audio_s": result.first_audio_s,
                        "latency_s": result.latency_s,
                        "cache_hit": result.cache_hit,
                        "stages": result.stages}, ensure_ascii=False).encode())
                else:
                    send("D", json.dumps({"arabic": "", "english": ""}).encode())
            elif kind == "R":
                result = pipeline.process_pcm(b"", speculative_arabic=last_partial_arabic) \
                    if last_partial_arabic else None
                if result:
                    send("D", json.dumps({
                        "arabic": result.arabic, "english": result.english,
                        "first_audio_s": result.first_audio_s,
                        "latency_s": result.latency_s,
                        "cache_hit": True}, ensure_ascii=False).encode())
                else:
                    send("D", json.dumps({"arabic": "", "english": ""}).encode())
        except Exception as e:  # keep serving after one bad sentence
            send("E", json.dumps({"error": str(e)}).encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
