"""Live Voice Translator — GUI (Tkinter) + CLI.

Usage:
  python -m lvt.app                 # GUI: pick language, Start, speak Arabic
  python -m lvt.app --cli           # terminal mode, same pipeline
  python -m lvt.app --demo          # no mic: run one sample sentence end-to-end
  python -m lvt.app --text "مرحبا"  # translate+synthesize one Arabic sentence
  python -m lvt.app --output local  # hear it on speakers instead of virtual mic
"""
import argparse
import subprocess
import sys
import threading

from . import audio
from .config import Config, LANGUAGES, VIRTUAL_MIC_LABEL
from .engines import build_engines, warm_up
from .pipeline import Pipeline


def make_pipeline(config, output, on_event):
    stt, mt, tts, warnings = build_engines(config)
    for w in warnings:
        on_event("warning", w)
    warm_up(stt, mt, tts)  # first sentence must not pay cold-start
    return Pipeline(config, stt, mt, tts, on_event=on_event, output=output)


class MicRunner:
    """Streams the microphone, chunks sentences by VAD, runs the pipeline."""

    def __init__(self, config, pipeline, on_event):
        self.config, self.pipeline, self.on_event = config, pipeline, on_event
        self._stop = threading.Event()
        self._proc = None
        self._thread = None
        import queue as _queue
        self._queue = _queue.Queue()
        self._worker = threading.Thread(target=self._work, daemon=True)
        self._worker.start()

    def _work(self):
        held = None            # rescued fragment audio awaiting merge
        while not self._stop.is_set():
            try:
                sentence, reuse = self._queue.get(timeout=0.5)
            except Exception:
                if held is not None:
                    # no continuation arrived: speak the fragment rather
                    # than dropping his words (exactly-once ledger)
                    sentence, reuse, held = held, None, None
                else:
                    continue
            dur = len(sentence) / 2 / self.config.sample_rate
            if held is not None:
                sentence = held + sentence
                held = None
                reuse = None
                self.pipeline.ledger.merged_fragments += 1
            elif self.pipeline.ledger.is_fragment_audio(dur) and reuse is None:
                held = sentence      # wait briefly for its continuation
                continue
            self.on_event("status", "Translating… / جارٍ الترجمة")
            try:
                self.pipeline.process_pcm(sentence, speculative_arabic=reuse)
            except Exception as e:  # keep listening after one bad sentence
                self.on_event("warning", str(e))
            self.on_event("status", "Listening… speak Arabic / أستمع… تكلم بالعربية")

    def start(self):
        cmd = audio.mic_capture_command(self.config.sample_rate)
        if cmd is None:
            raise RuntimeError("parecord/arecord not found — install pulseaudio-utils")
        device = next((a.split("=", 1)[1] for a in cmd
                       if a.startswith("--device=")), "default")
        self.on_event("status",
                      f"Listening on real microphone: {device} / "
                      f"أستمع من الميكروفون الحقيقي: {device}")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        chunker = audio.SentenceChunker(**self.config.chunker_kwargs())
        # Quality/cloud: clause chunks already stream every ~4-9 s;
        # partial/speculative STT would steal CPU/network and its
        # truncated reuse hurt accuracy. Accuracy first there.
        self._streaming_partials = self.config.mode in ("fast", "turbo")
        frame_bytes = int(self.config.sample_rate * 0.03) * 2  # 30 ms frames
        spec = {"thread": None, "arabic": None, "snapshot_len": 0}
        last_partial = 0.0
        import time as _time

        def run_speculative(snapshot, kind="speculative"):
            try:
                spec["arabic"] = self.pipeline.prepare_speculative(
                    snapshot, kind=kind)
            except Exception as e:
                self.on_event("warning", str(e))

        while not self._stop.is_set():
            frame = self._proc.stdout.read(frame_bytes)
            if not frame:
                break
            sentences = chunker.feed(frame)
            # Speculative STT at 150 ms quiet: overlaps silence wait.
            snap = chunker.speculate_snapshot
            if self._streaming_partials and snap and self._queue.empty() and self.pipeline.controller.rho < 0.85 and (spec["thread"] is None or not spec["thread"].is_alive()):
                spec["snapshot_len"] = len(snap)
                spec["arabic"] = None
                spec["thread"] = threading.Thread(
                    target=run_speculative, args=(snap,), daemon=True)
                spec["thread"].start()
                chunker.speculate_snapshot = None
            # Partial STT while speaking: live transcript + warm cache.
            now = _time.time()
            if (self._streaming_partials and chunker.speaking
                    and not sentences and self._queue.empty()
                    and self.pipeline.controller.rho < 0.85
                    and now - last_partial > self.config.partial_interval_ms / 1000
                    and (spec["thread"] is None or not spec["thread"].is_alive())):
                snapshot = chunker.snapshot()
                if len(snapshot) > self.config.sample_rate:  # >0.5 s speech
                    last_partial = now
                    spec["snapshot_len"] = len(snapshot)
                    spec["arabic"] = None
                    spec["thread"] = threading.Thread(
                        target=run_speculative, args=(snapshot,), daemon=True)
                    spec["thread"].start()
            for sentence in sentences:
                # Queue, never process inline: lesson test showed
                # processing (3-19 s) blocking mic reads, which drops
                # live speech. A worker drains sentences in order;
                # speculative/partial STT only runs when queue is empty.
                reuse = None
                if spec["thread"] is not None and self._queue.empty():
                    spec["thread"].join(timeout=2)
                    silence_bytes = int(self.config.sample_rate
                                        * self.config.silence_end_ms / 1000) * 2
                    if (spec["arabic"] and spec["snapshot_len"]
                            >= len(sentence) - silence_bytes - 6400):
                        reuse = spec["arabic"]
                    spec["thread"] = None
                self._queue.put((sentence, reuse))

    def stop(self):
        self._stop.set()
        if self._proc:
            self._proc.terminate()


def run_cli(config, output):
    def on_event(kind, payload):
        if kind == "arabic":
            print(f"\n[عربي] {payload}", flush=True)
        elif kind == "english":
            print(f"[EN]   {payload}", flush=True)
        elif kind == "warning":
            print(f"⚠ {payload}", flush=True)
        elif kind == "status":
            print(f"… {payload}", flush=True)
    pipeline = make_pipeline(config, output, on_event)
    print(f"Target language: {LANGUAGES[config.target_lang][0]}")
    print(f"In Google Meet choose microphone: {VIRTUAL_MIC_LABEL}")
    print("Tell the other party the translation is automated. Ctrl+C to stop.")
    runner = MicRunner(config, pipeline, on_event)
    runner.start()
    incoming = None
    if config.incoming_mode != "original":
        from .incoming import IncomingTranslator
        def inc_event(kind, payload):
            if kind == "incoming_source":
                print(f"\n[other] {payload}", flush=True)
            elif kind == "incoming_arabic":
                print(f"[عربي وارد] {payload}", flush=True)
            elif kind == "warning":
                print(f"⚠ {payload}", flush=True)
        incoming = IncomingTranslator(config, on_event=inc_event)
        incoming.start()
        print("Incoming translation on — headphones required.")
    try:
        runner._thread.join()
    except KeyboardInterrupt:
        runner.stop()
        if incoming:
            incoming.stop()


def run_gui(config, output):
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("Live Voice Translator — مترجم صوتي مباشر")
    root.geometry("640x520")

    lang_var = tk.StringVar(value=config.target_lang)
    status = tk.StringVar(value="Stopped / متوقف")
    transcript = tk.Text(root, height=18, wrap="word", font=("Sans", 13))

    def log(line):
        transcript.insert("end", line + "\n")
        transcript.see("end")

    def on_event(kind, payload):
        # called from worker thread -> marshal to UI thread
        if kind == "arabic":
            root.after(0, log, f"[عربي] {payload}")
        elif kind == "english":
            root.after(0, log, f"[EN] {payload}")
        elif kind == "warning":
            root.after(0, log, f"⚠ {payload}")
        elif kind == "status":
            root.after(0, status.set, payload)

    runner_holder = {}

    def toggle():
        if runner_holder.get("runner"):
            runner_holder["runner"].stop()
            runner_holder["runner"] = None
            start_btn.config(text="▶ Start / ابدأ")
            status.set("Stopped / متوقف")
            return
        config.target_lang = lang_var.get()
        try:
            pipeline = make_pipeline(config, output, on_event)
            runner = MicRunner(config, pipeline, on_event)
            runner.start()
        except Exception as e:
            log(f"⚠ {e}")
            return
        runner_holder["runner"] = runner
        start_btn.config(text="■ Stop / أوقف")
        status.set("Listening… speak Arabic / أستمع… تكلم بالعربية")
        log(f"In Google Meet choose microphone: {VIRTUAL_MIC_LABEL}")
        log("أخبر الطرف الآخر أن الترجمة آلية.")

    ttk.Label(root, text="Target language / اللغة الهدف:").pack(pady=(10, 2))
    ttk.Combobox(root, textvariable=lang_var, state="readonly",
                 values=["en", "fr"]).pack()
    ttk.Label(root, text="en = English · fr = Français").pack()
    start_btn = ttk.Button(root, text="▶ Start / ابدأ", command=toggle)
    start_btn.pack(pady=10)
    ttk.Label(root, textvariable=status).pack()
    transcript.pack(fill="both", expand=True, padx=10, pady=10)
    root.mainloop()


def main(argv=None):
    p = argparse.ArgumentParser(description="Live Voice Translator v1")
    p.add_argument("--cli", action="store_true", help="terminal mode (no GUI)")
    p.add_argument("--demo", action="store_true", help="one sample sentence, no mic")
    p.add_argument("--text", help="translate+synthesize this Arabic sentence")
    p.add_argument("--lang", default="en", choices=["en", "fr"],
                   help="target language: en English, fr Français")
    p.add_argument("--voice", default="piper", choices=["piper", "clone"],
                   help="piper fast voice, or clone = my voice (heavy, optional)")
    p.add_argument("--incoming", default="original",
                   choices=["original", "text", "voice"],
                   help="other speaker: original only, Arabic text, or Arabic voice (headphones required)")
    p.add_argument("--incoming-lang", default="en", choices=["en", "fr"])
    p.add_argument("--output", default="virtual",
                   choices=["virtual", "local", "none"])
    p.add_argument("--whisper-model", default="")
    p.add_argument("--mode", default="fast", choices=["cloud", "max", "quality", "fast", "turbo"],
                   help="cloud=NVIDIA free NIM APIs (needs NVIDIA_API_KEY, falls back to quality), quality=small+NLLB offline, fast=base (default), turbo=tiny")
    args = p.parse_args(argv)

    config = Config(target_lang=args.lang, whisper_model=args.whisper_model,
                    mode=args.mode, voice=args.voice,
                    incoming_mode=args.incoming,
                    incoming_lang=args.incoming_lang)

    if args.demo or args.text:
        events = []
        pipeline = make_pipeline(config, args.output,
                                 lambda k, v: events.append((k, v)))
        arabic = args.text or "مرحبًا، اسمي مصطفى وأنا أدرس الإلكترونيات"
        result = pipeline.process_text(arabic)
        print(f"[عربي] {result.arabic}")
        print(f"[EN]   {result.english}")
        print(f"Audio: {result.wav_path}  (first audio {result.first_audio_s:.2f}s, total {result.latency_s:.2f}s)")
        for kind, payload in events:
            if kind == "warning":
                print(f"⚠ {payload}")
        return 0

    if args.cli:
        run_cli(config, args.output)
    else:
        run_gui(config, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
