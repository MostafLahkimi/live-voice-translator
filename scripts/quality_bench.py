#!/usr/bin/env python3
"""Quality benchmark: continuous Arabic explanation (شرح مسترسل).

Synthesises two long Arabic explanation paragraphs (general + physics)
with Piper, joins clauses with short 250 ms breaths (continuous speech,
no sentence pauses), then measures STT variants (base/small, beam 1/5,
Silero vad_filter on/off) and MT variants (Argos, NLLB beam 2/5):
word accuracy vs the known text, wall time, peak RSS.

Usage: .venv/bin/python scripts/quality_bench.py
Writes /tmp/lvt-quality-bench.json. Generated voice, not a real mic:
numbers rank configurations, they do not promise field accuracy.
"""
import json
import os
import re
import resource
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lvt import audio  # noqa: E402

PARAGRAPHS = [
    ("عندما نشرح فكرة جديدة للطلاب، يجب أن نبدأ من المثال البسيط، "
     "ثم ننتقل خطوة خطوة إلى القانون العام، لأن العقل يفهم الصورة قبل المعادلة، "
     "وبعد ذلك نربط الفكرة بحياتهم اليومية حتى تبقى في الذاكرة مدة طويلة"),
    ("في الخلية الشمسية يسقط الضوء على السيليكون، فتمتص المادة الفوتونات، "
     "وتتحرر الإلكترونات من روابطها، ثم يدفعها الجهد الداخلي في اتجاه واحد، "
     "فيتولد تيار كهربائي نستطيع قياسه واستعماله في تشغيل الأجهزة"),
]


def synth(text, idx):
    from piper import PiperVoice
    voice = PiperVoice.load(str(ROOT / "models/ar_JO-kareem-medium.onnx"))
    parts = []
    for j, clause in enumerate(re.split(r"[،,]\s*", text)):
        path = Path(f"/tmp/lvt-qb-{idx}-{j}.wav")
        with wave.open(str(path), "wb") as w:
            voice.synthesize_wav(clause, w)
        pcm, rate = audio.read_wav(path)
        parts.append(audio.resample_pcm16(pcm, rate, 16000))
        parts.append(b"\x00\x00" * int(16000 * 0.25))  # breath, not a stop
    return b"".join(parts)


def norm_words(s):
    s = re.sub(r"[ً-ٰٟ،,.؟?!؛:]", "", s or "")
    return s.split()


def word_accuracy(ref, hyp):
    """1 - WER via Levenshtein on words, clamped at 0."""
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
            prev = cur
    return max(0.0, 1 - d[-1] / max(len(r), 1))


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    audios = [synth(t, i) for i, t in enumerate(PARAGRAPHS)]
    for i, pcm in enumerate(audios):
        print(f"paragraph {i}: {len(pcm)/2/16000:.1f}s continuous")
    report = {"paragraphs": PARAGRAPHS, "stt": {}, "mt": {}}

    from lvt.engines import WhisperSTT
    for model in ("base", "small"):
        stt = WhisperSTT(model, "ar")
        for beam, vad in ((1, False), (5, False), (5, True)):
            # monkey-patch decode knobs via instance attrs if supported,
            # else fall back to direct model call below
            rows = []
            for text, pcm in zip(PARAGRAPHS, audios):
                import array
                import numpy as np
                samples = array.array("h")
                samples.frombytes(pcm)
                data = np.array(samples, dtype=np.float32) / 32768.0
                t0 = time.time()
                segs, _ = stt._model.transcribe(
                    data, language="ar", beam_size=beam, best_of=beam,
                    temperature=0.0, condition_on_previous_text=True,
                    without_timestamps=True, vad_filter=vad,
                    vad_parameters={"min_silence_duration_ms": 500,
                                    "speech_pad_ms": 200} if vad else None,
                    initial_prompt="شرح مسترسل بالعربية الفصحى في العلوم والحياة اليومية.",
                    no_repeat_ngram_size=3, repetition_penalty=1.05)
                hyp = " ".join(s.text.strip() for s in segs).strip()
                rows.append({"hyp": hyp, "acc": round(word_accuracy(text, hyp), 3),
                             "s": round(time.time() - t0, 2)})
            key = f"{model}-beam{beam}-vad{int(vad)}"
            report["stt"][key] = {"rows": rows, "rss_mb": round(rss_mb())}
            print(key, [r["acc"] for r in rows], [r["s"] for r in rows],
                  f"rss {rss_mb():.0f}MB")
            for r in rows:
                print("   ", r["hyp"])
        del stt

    from lvt.engines import CTranslate2MT, NLLBMT
    from lvt.glossary import GlossaryTranslator
    engines = {}
    try:
        engines["argos"] = GlossaryTranslator(
            CTranslate2MT(ROOT / "models", "ar", "en"), "en")
    except Exception as e:
        print("argos unavailable", e)
    for beam in (2, 5):
        try:
            variant = ("nllb-600m-ocjs" if (ROOT / "models/nllb-600m-ocjs/model.bin").exists()
                       else "nllb-600m-int8")
            engines[f"nllb-beam{beam}"] = GlossaryTranslator(
                NLLBMT(ROOT / "models", "ar", "en", beam_size=beam,
                       variant=variant), "en", mask_style="inline")
        except Exception as e:
            print(f"nllb beam{beam} unavailable", e)
    for name, mt in engines.items():
        rows = []
        for text in PARAGRAPHS:
            t0 = time.time()
            out = mt.translate(text)
            rows.append({"out": out, "s": round(time.time() - t0, 2)})
        report["mt"][name] = {"rows": rows, "rss_mb": round(rss_mb())}
        print(name, [r["s"] for r in rows], f"rss {rss_mb():.0f}MB")
        for r in rows:
            print("   ", r["out"])

    Path("/tmp/lvt-quality-bench.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("report: /tmp/lvt-quality-bench.json")


if __name__ == "__main__":
    main()
