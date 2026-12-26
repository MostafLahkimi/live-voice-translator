#!/usr/bin/env python3
"""Continuous-lesson test: synthesize an Arabic physics lesson, feed it
through the VAD chunker as continuous speech (short pauses), process
each chunk through the real pipeline, and measure latency, backlog
growth, transcription/translation quality and glossary term accuracy.

Usage: .venv/bin/python scripts/lesson_test.py [mode] [pause_ms] [live]
live = TK-JBM simulation: a partial snapshot at 62% of each sentence
commits the bilingual head during speech (tiny STT in fast mode);
single-server Lindley timeline over measured service times gives
first-audio-after-speech-end honestly (work overlapped with speech
is not charged after the end, CPU contention is).
Writes JSON report to /tmp/lvt-lesson-<mode>.json and prints a table.
"""
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lvt import audio
from lvt.config import Config
from lvt.engines import build_engines, warm_up
from lvt.pipeline import Pipeline

# (arabic sentence, expected english terms that must appear)
LESSON = [
    ("مرحبًا بكم في درس اليوم عن أشباه الموصلات والخلايا الشمسية",
     ["semiconductors", "solar cell"]),
    ("أشباه الموصلات مواد تقع موصليتها الكهربائية بين الموصلات والعوازل",
     ["semiconductors"]),
    ("أهم مثال عليها هو السيليكون الذي يستعمل في معظم الأجهزة الإلكترونية",
     ["silicon"]),
    ("فجوة الطاقة في السيليكون تساوي واحدًا فاصلة اثني عشر إلكترون فولت عند درجة حرارة الغرفة",
     ["band gap", "silicon"]),
    ("عندما يسقط الضوء على المادة تمتص الفوتونات وتتحرر الإلكترونات",
     ["photon", "electron"]),
    ("كل فوتون طاقته أكبر من فجوة الطاقة يولد زوجًا من إلكترون وثقب",
     ["photon", "band gap", "electron", "hole"]),
    ("نطعم السيليكون بالفسفور فنحصل على شبه موصل من النوع إن",
     ["silicon", "phosphorus"]),
    ("ونطعمه بالبورون فنحصل على شبه موصل من النوع بي",
     ["boron"]),
    ("عند وصل النوعين تتكون الوصلة الثنائية ويظهر جهد داخلي",
     ["junction", "voltage"]),
    ("في الخلية الشمسية يفصل هذا الجهد الإلكترونات عن الثقوب",
     ["solar cell", "voltage", "electron", "hole"]),
    ("فيتولد تيار كهربائي يتناسب مع شدة الإضاءة الساقطة",
     ["current"]),
    ("جهد الدائرة المفتوحة لخلية سيليكون نموذجية يقارب صفرًا فاصلة ستة فولت",
     ["voltage", "silicon", "volt"]),
    ("وتيار القصر قد يصل إلى أربعين ميلي أمبير لكل سنتيمتر مربع",
     ["current", "milliampere"]),
    ("كفاءة أفضل خلايا السيليكون التجارية تتجاوز ستة وعشرين في المئة",
     ["efficiency", "silicon"]),
    ("أهم مصادر الفقد هي الانعكاس عن السطح وإعادة الاتحاد داخل المادة",
     ["recombination"]),
    ("نقلل الانعكاس بطبقة مضادة للانعكاس ونقلل إعادة الاتحاد بتحسين جودة البلورة",
     ["recombination"]),
    ("ترتفع درجة حرارة الخلية إلى خمسة وستين درجة مئوية تحت الشمس",
     ["temperature"]),
    ("في الختام تذكروا أن الخلية الشمسية تحول طاقة الفوتونات مباشرة إلى كهرباء",
     ["solar cell", "photon"]),
]


def synth_lesson(pause_ms):
    """Arabic TTS each sentence; return (full_pcm16k, sentence_durations)."""
    from piper import PiperVoice
    voice = PiperVoice.load(str(ROOT / "models/ar_JO-kareem-medium.onnx"))
    parts, durations = [], []
    for i, (text, _) in enumerate(LESSON):
        path = Path(f"/tmp/lvt-lesson-ar{i}.wav")
        with wave.open(str(path), "wb") as w:
            voice.synthesize_wav(text, w)
        pcm, rate = audio.read_wav(path)
        pcm = audio.resample_pcm16(pcm, rate, 16000)
        durations.append(len(pcm) / 2 / 16000)
        parts.append(pcm)
        parts.append(b"\x00\x00" * int(16000 * pause_ms / 1000))
    return b"".join(parts), durations


def chunk_continuous(pcm, config):
    """Feed 30 ms frames through the VAD chunker like a live mic.
    Returns [(chunk_pcm, end_time_s_in_stream)]."""
    chunker = audio.SentenceChunker(
        config.sample_rate, config.vad_threshold_db, config.silence_end_ms,
        config.min_sentence_ms, config.max_sentence_ms,
        config.speculate_after_ms)
    frame = int(16000 * 0.03) * 2
    out, fed = [], 0
    for i in range(0, len(pcm), frame):
        fed += len(pcm[i:i + frame]) / 2 / 16000
        for chunk in chunker.feed(pcm[i:i + frame]):
            out.append((chunk, fed))
    for chunk in chunker.flush():
        out.append((chunk, fed))
    return out


def norm(s):
    return re.sub(r"[ً-ٰٟ]", "", s or "").lower()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "fast"
    pause_ms = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    live = len(sys.argv) > 3 and sys.argv[3] == "live"
    config = Config(mode=mode)
    pcm, durations = synth_lesson(pause_ms)
    total_speech = sum(durations)
    print(f"lesson: {len(LESSON)} sentences, speech {total_speech:.1f}s, "
          f"pause {pause_ms}ms, stream {len(pcm)/2/16000:.1f}s")
    chunks = chunk_continuous(pcm, config)
    print(f"VAD chunks: {len(chunks)} (expected {len(LESSON)})")

    stt, mt, tts, warnings = build_engines(config)
    if warnings:
        print("warnings:", warnings)
    warm_up(stt, mt, tts)
    pipe = Pipeline(config, stt, mt, tts, output=lambda *_: None)

    rows, clock = [], 0.0  # clock = when worker becomes free (stream time)
    server_free = 0.0      # TK-JBM live single-server timeline
    for i, (chunk, end_t) in enumerate(chunks):
        chunk_dur = len(chunk) / 2 / 16000
        speech_end = end_t - config.silence_end_ms / 1000
        partial_service = head_ready = None
        if live:
            # Partial snapshot at 70% of the chunk, released in
            # stream time at that point; service measured on wall.
            snap = chunk[:int(len(chunk) * 0.62)]
            release = (end_t - chunk_dur) + 0.62 * chunk_dur
            t0 = time.time()
            pipe.prepare_speculative(snap, kind="partial")
            partial_service = time.time() - t0
            start_p = max(release, server_free)
            # First head audio ready after partial STT + MT + first
            # TTS clause (streaming), while full head synthesis
            # still occupies the server until partial_service ends.
            head_ready = start_p + getattr(pipe, "_partial_stt_s", 0) \
                + getattr(pipe, "_commit_first_audio_s", partial_service)
            server_free = start_p + partial_service
        start = max(clock, end_t)          # queueing: wait if busy
        t0 = time.time()
        result = pipe.process_pcm(chunk)
        proc = time.time() - t0
        clock = start + proc
        first_after_end = None
        if live:
            # Final task released at VAD end, same single server.
            start_f = max(end_t, server_free)
            server_free = start_f + proc
            emit = head_ready if (result and result.stages.get(
                "head_arabic")) else start_f + (result.first_audio_s
                                                if result else proc)
            # Head can be emitted as soon as ready (simultaneous
            # interpretation); negative = started before speech end.
            first_after_end = round(emit - speech_end, 2)
        expected = LESSON[i][1] if i < len(LESSON) else []
        en = result.english if result else ""
        hits = [t for t in expected if t in norm(en)]
        rows.append({
            "i": i, "chunk_s": round(len(chunk) / 2 / 16000, 2),
            "end_t": round(end_t, 2), "proc_s": round(proc, 2),
            "first_audio_s": round(result.first_audio_s, 2) if result else None,
            "lag_s": round(clock - end_t, 2),   # end of speech -> done
            "arabic": result.arabic if result else "",
            "english": en, "terms_expected": expected, "terms_hit": hits,
            "stages": {k: (round(v, 2) if isinstance(v, (int, float)) else v)
                       for k, v in (result.stages.items() if result else [])
                       if not k.startswith("_")},
            "partial_service_s": round(partial_service, 2)
            if partial_service else None,
            "first_audio_after_end_s": first_after_end,
        })
        print(f"[{i:2d}] chunk {rows[-1]['chunk_s']:.1f}s proc {proc:.2f}s "
              f"first {rows[-1]['first_audio_s']}s lag {rows[-1]['lag_s']:.1f}s "
              f"terms {len(hits)}/{len(expected)}"
              + (f" first_after_end {first_after_end}s "
                 f"head '{result.stages.get('head_english','')}'"
                 if live and result else ""))
        print(f"     AR: {rows[-1]['arabic']}")
        print(f"     EN: {en}")

    n = len(rows)
    # Global term scoring: chunk boundaries shift, so index-based
    # scoring undercounts. Count each expected term instance once if
    # it appears anywhere in the English output (capped by expected).
    from collections import Counter
    expected_all = Counter(t for _, ts in LESSON for t in ts)
    en_all = norm(" ".join(r["english"] for r in rows))
    term_exp = sum(expected_all.values())
    term_hit = sum(min(c, en_all.count(t)) for t, c in expected_all.items())
    # Listener timeline (Lindley recursion, seamless.py): when each
    # English sentence actually starts being heard and the audible
    # gap before it. Ready time = stream end of Arabic + queue wait
    # + first-audio processing; spoken duration from pipeline stages.
    from lvt.seamless import listener_timeline
    ready, spoken = [], []
    clock2 = 0.0
    for r in rows:
        if not r["english"]:
            continue
        start = max(clock2, r["end_t"])
        ready.append(start + (r["first_audio_s"] or r["proc_s"]))
        spoken.append(r["stages"].get("spoken_s", 0) or 0)
        clock2 = start + r["proc_s"]
    _, gaps = listener_timeline(ready, spoken)
    summary = {
        "empty_chunks": sum(1 for r in rows if not r["english"]),
        "listener_gaps_s": [round(g, 2) for g in gaps],
        "mean_gap_s": round(sum(gaps) / len(gaps), 2) if gaps else None,
        "max_gap_s": round(max(gaps), 2) if gaps else None,
        "gaps_over_1s": sum(1 for g in gaps if g > 1.0),
        "spoken_total_s": round(sum(spoken), 1),
        "mode": mode, "pause_ms": pause_ms, "sentences": len(LESSON),
        "speech_s": round(total_speech, 1), "chunks": n,
        "dropped_or_merged": len(LESSON) - n,
        "mean_proc_s": round(sum(r["proc_s"] for r in rows) / max(n, 1), 2),
        "mean_first_audio_s": round(
            sum(r["first_audio_s"] or 0 for r in rows) / max(n, 1), 2),
        "final_lag_s": rows[-1]["lag_s"] if rows else None,
        "max_lag_s": max((r["lag_s"] for r in rows), default=None),
        "terms": f"{term_hit}/{term_exp}",
        "peak_ram_mb": __import__("resource").getrusage(
            __import__("resource").RUSAGE_SELF).ru_maxrss // 1024,
        "live_tkjbm": live,
        "joint_memory": pipe.joint.stats(),
    }
    if live:
        fae = [r["first_audio_after_end_s"] for r in rows
               if r["first_audio_after_end_s"] is not None]
        summary["mean_first_audio_after_end_s"] = round(
            sum(fae) / len(fae), 2) if fae else None
        summary["first_after_end_le_1s"] = f"{sum(1 for x in fae if x <= 1.0)}/{len(fae)}"
        summary["heads_committed"] = sum(
            1 for r in rows if r["stages"].get("head_arabic"))
        summary["mean_partial_service_s"] = round(sum(
            r["partial_service_s"] or 0 for r in rows) / max(len(rows), 1), 2)
    print("\nSUMMARY", json.dumps(summary, ensure_ascii=False))
    out = Path(f"/tmp/lvt-lesson-{mode}.json")
    out.write_text(json.dumps({"summary": summary, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("report:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
