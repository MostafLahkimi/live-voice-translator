#!/usr/bin/env python3
"""Measure end-of-sentence -> first-English-audio latency per mode.

Usage: .venv/bin/python scripts/benchmark.py [wav16k ...]
Without arguments it synthesises Arabic samples with the Piper Arabic
voice if present in .tmp/, else uses silence (timing only).
"""
import os
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lvt.config import Config
from lvt.engines import build_engines, warm_up
from lvt.pipeline import Pipeline

SENTENCES = [
    "مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات",
    "شكرا لك على وقتك اليوم",
    "أريد أن أتحدث عن مشروعي الجديد في الطاقة الشمسية",
    "هل يمكنك أن ترسل لي التقرير غدا في الصباح؟",
    "نعم، هذا جيد جدا",
]


def load_pcm16k(path):
    import numpy as np
    with wave.open(str(path)) as w:
        rate, frames = w.getframerate(), w.readframes(w.getnframes())
    x = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if rate != 16000:
        n = int(len(x) * 16000 / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype("<i2").tobytes()


def make_samples():
    ar_voice = ROOT / ".tmp/ar_JO-kareem-medium.onnx"
    samples = []
    if ar_voice.exists():
        from piper import PiperVoice
        v = PiperVoice.load(str(ar_voice))
        for i, s in enumerate(SENTENCES):
            path = Path(f"/tmp/lvt-bench-ar{i}.wav")
            with wave.open(str(path), "wb") as w:
                v.synthesize_wav(s, w)
            samples.append(load_pcm16k(path))
    return samples


def main():
    samples = [load_pcm16k(p) for p in sys.argv[1:]] or make_samples()
    if not samples:
        print("No samples: pass 16 kHz Arabic WAV files as arguments.")
        return 1
    for mode in ("turbo", "fast", "quality"):
        config = Config(mode=mode)
        stt, mt, tts, warnings = build_engines(config)
        if warnings:
            print(mode, "warnings:", warnings)
        warm_up(stt, mt, tts)
        firsts = []
        for i, pcm in enumerate(samples):
            pipe = Pipeline(config, stt, mt, tts, output=lambda *_: None)
            t0 = time.time()
            result = pipe.process_pcm(pcm)
            firsts.append(result.first_audio_s)
            print(f"{mode:7s} s{i} first-audio {result.first_audio_s:.2f}s "
                  f"stages={ {k: round(v, 2) for k, v in result.stages.items()} } "
                  f"ar={result.arabic!r} en={result.english!r}")
        print(f"{mode:7s} mean first-audio {sum(firsts)/len(firsts):.2f}s "
              f"(+0.35s silence detection, speculative STT overlaps 0.20s of it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
