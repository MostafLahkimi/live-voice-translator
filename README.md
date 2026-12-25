# Live Voice Translator

**Speak Arabic. Be heard in natural English.**

Live Voice Translator is a Linux desktop program that listens to your Arabic
speech, translates it by meaning (not word by word), and speaks it in English
into a **virtual microphone**. Any app that lets you choose a microphone —
Google Meet, Zoom, Microsoft Teams, Discord, WhatsApp Web, and others —
receives the translated English voice as your microphone input.

Everything runs **locally on your computer**: no cloud, no account, no fees
after a one-time model download.

> العربية: [README.ar.md](README.ar.md)

![Architecture](docs/architecture.png)

## How it works

1. **Real microphone** captures your Arabic speech.
2. **Rust core** (`rust/`) — the hot path: audio capture, voice-activity
   detection (350 ms of silence ends a sentence), speculative recognition
   starting after 150 ms of silence, and streaming playback to the virtual
   microphone. Measured overhead: ~1.5 µs per 30 ms frame vs ~57 µs in
   Python, with no garbage-collection pauses.
3. **Speech recognition** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
   (Arabic, offline). Partial recognition starts *while you speak*, not only
   after you finish.
4. **Translation** — an Argos Arabic→English model running directly on
   [CTranslate2](https://github.com/OpenNMT/CTranslate2) (offline).
5. **Speech synthesis** — [Piper](https://github.com/rhasspy/piper) English
   voice, streamed sentence by sentence: audio starts after the first chunk,
   not after the whole sentence is generated.
6. **Virtual microphone** — PipeWire/PulseAudio (null-sink + remap-source),
   labelled **"LVT Virtual Microphone (translated voice)"**.
7. **Your call app** selects that microphone, and the other side hears English.

The interface shows the live Arabic and English transcript so you can verify
what was said. The ML models stay in a Python model server
(`src/lvt/server.py`) that the Rust core talks to over a framed protocol —
Rust speeds up everything *around* the models; model inference itself is most
of the remaining latency in any language. A pure-Python fallback with the same
models and modes works if the Rust core is not built.

## Modes and measured latency

Latency = end of your sentence → first English audio, measured on a slow,
shared virtual CPU (likely slower than your PC). Add 0.35 s silence detection,
minus 0.20 s saved by speculative start.

| Mode | Command | Whisper model | Measured latency | Trade-off |
|---|---|---|---|---|
| `turbo` | `./run.sh --mode turbo` | tiny | ~1.6 s | Fastest, more Arabic errors |
| `fast` (default) | `./run.sh` | base | ~2.4 s | Balanced |
| `quality` | `./run.sh --mode quality` | small | ~5.4 s | Best Arabic, slowest |

On an ordinary unshared PC, `fast` is expected to approach ~1 s and `turbo`
to go below it — but we do not promise an exact number on hardware we have
not tested. Short, clear sentences mean lower latency and fewer errors.

## Install (Ubuntu / Debian Linux)

```bash
git clone https://github.com/MostafLahkimi/live-voice-translator.git
cd live-voice-translator
./scripts/install.sh
```

The installer downloads ~700 MB once (Whisper model ~480 MB, translation
model ~79 MB, English voice ~65 MB, libraries). After that the program works
**fully offline**. Requirements: a modern CPU, 4 GB RAM minimum (8 GB
better), no GPU needed.

Optional Rust core (without it, Python runs everything):

```bash
# Install Rust once: https://rustup.rs
cd rust && cargo build --release   # no external crates, builds offline
cd .. && ./run.sh                  # uses the Rust core automatically
./run.sh --python                  # force the Python fallback
```

## Usage with Google Meet (or Zoom / Teams / Discord)

```bash
./scripts/setup-virtual-mic.sh   # create the virtual microphone (once per session)
./run.sh                         # open the program, choose English, press Start
```

In Google Meet: **Settings ⚙ → Audio → Microphone →**
**"LVT Virtual Microphone (translated voice)"**.
Keep speakers on your normal output so you hear the other side, and use
headphones so your microphone does not pick up speaker audio. The same
virtual microphone appears in Zoom, Teams, Discord, and any other app with a
microphone picker.

Speak a short Arabic sentence, then pause: the translation appears as text
and is spoken in English into the call.

Remove the virtual microphone afterwards:

```bash
./scripts/teardown-virtual-mic.sh
```

### Test without a call

```bash
./run.sh --demo --output local        # sample sentence, translated to your speakers
./run.sh --text "شكرا لك على وقتك" --output local
./run.sh --cli --output local         # speak Arabic, hear English in your speakers
```

## Project structure

```
live-voice-translator/
├── rust/
│   ├── src/main.rs      Rust core: capture + VAD + orchestration + streaming
│   ├── src/lib.rs       Sentence detector + frame protocol (+ tests)
│   └── tests/vad.rs     Rust tests
├── src/lvt/
│   ├── server.py        Model server called by the Rust core
│   ├── app.py           Python GUI/CLI — full fallback
│   ├── pipeline.py      Sentence pipeline: partial/speculative ASR, cache, streaming
│   ├── engines.py       Whisper / CTranslate2 MT / Piper, tuned for speed
│   ├── audio.py         WAV + sentence detector + persistent streaming player
│   └── config.py        Modes and configuration
├── scripts/             Installer, virtual-mic setup/teardown, benchmark.py
├── tests/               Python unit tests
├── docs/architecture.png
├── README.md            This file (English)
└── README.ar.md         Arabic README
```

## Development

```bash
./scripts/install.sh                 # models + Python environment
cd rust && cargo test                # Rust tests
cd .. && .venv/bin/python -m pytest tests/   # Python tests
.venv/bin/python scripts/benchmark.py        # latency benchmark
```

**Adding a target language:** the code is already structured for French,
Spanish, and German targets. A new language needs (1) an Argos translation
model from Arabic, (2) a Piper voice for that language, and (3) an entry in
`src/lvt/config.py`. English is the fully wired and tested target in v2.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute.

## Roadmap

- **Voice cloning** — speak English in a voice close to your own
  (XTTS/OpenVoice + a ~1-minute voice sample). Not in v2: the current voice
  is a good stock English voice, and we will not claim cloning works until it
  is tested with a real sample.
- More target languages fully wired (French, Spanish, German).
- Lower latency: streaming partial translation, smaller/faster models.
- Windows/macOS virtual-microphone support.

## Honest limits

- **Translation quality** is good for short, clear sentences and can err on
  technical terms or dialect. Speak clear Modern Standard Arabic in short
  sentences. A real error seen in testing: «مشروعي الجديد في الإلكترونيات»
  was once translated as "my new e-mail project". The live transcript helps
  you catch this.
- **Speech recognition** works best with a close microphone in a quiet room.
- Latency is seconds per sentence (speak → pause → translation plays), not
  word-by-word simultaneous interpretation.

## Privacy

- **Tell the other party the translation is automated.** Do not use this
  program to hide that.
- All processing is on your computer; your voice is never sent to a server.

## Troubleshooting

- **Virtual microphone not in Meet:** run `./scripts/setup-virtual-mic.sh`
  before opening Meet, then refresh the Meet page. Check with
  `pactl list short sources | grep lvt`.
- **The other side cannot hear me:** make sure the call app selected
  "LVT Virtual Microphone", not your real microphone, and the program is in
  Start state.
- **Program does not hear me:** make sure your real microphone is the system
  default input and speak closer to it.
- **⚠ fallback warning:** an engine is not installed; re-run
  `./scripts/install.sh`.

## License

[MIT](LICENSE) © Mostaf Lahkimi

## Languages: English and French

Choose the target language: `./run.sh --lang en` (English, direct
Arabic→English) or `./run.sh --lang fr` (Français). No direct Argos
Arabic→French model exists, so French uses an Arabic→English→French
pivot with a French Piper voice (`fr_FR-siwis-medium`) — verified:
«مرحبا اسمي مصطفى وأنا أدرس الإلكترونيات» →
"Bonjour, je m'appelle Mustafa, et j'étudie électronique."
French adds ~0.2–0.4 s (second MT hop). Install French lazily:
`./scripts/install.sh fr`.

## Accuracy: glossaries for physics and all fields

`glossaries/` holds 651 user-editable terms (physics 346, academic,
mathematics, computer science/AI, engineering, business) mapping
Arabic → exact English and French. Known terms are masked before
translation and restored exactly afterwards, so الإلكترونيات is
always "electronics" / "électronique", never "e-mail". Add your own
terms in the same JSON format. Numbers, units and symbols are
protected through translation (300000 stays 300000).

Measured on sample sentences (physics, maths, CS, teaching, general)
Arabic→English and Arabic→French: technical terms correct in all
samples; sentence grammar occasionally imperfect. We do **not** claim
90% understanding for every topic — accuracy tips: quality mode for
conferences, short clear sentences, clear Modern Standard Arabic,
close microphone, check the live transcript.

## Incoming direction: hear the other speaker in Arabic

`./run.sh --incoming text` shows the other speaker (English/French)
as live Arabic text; `--incoming voice` also speaks Arabic into your
earphones; `--incoming original` (default) leaves audio untouched.
Set the other speaker's language with `--incoming-lang en|fr`.
Install with `./scripts/install.sh incoming`. **Headphones are
required** in voice mode to avoid feedback; an echo guard suppresses
our own output leaking back.

## Original algorithms

Documented in `src/lvt/algorithms.py` and `src/lvt/glossary.py`, each
unit-tested, with honest limits: speculative sentence-boundary
prediction (recognition starts at 150 ms of quiet, overlapping the
350 ms silence wait), glossary-aware constrained translation
correction, number/unit/symbol protection, terminology consistency
memory, confidence-gated re-transcription, adaptive latency/quality
controller, echo/feedback guard, and Arabic sentence segmentation.

## Size and latency: light enough for any computer

Per-language lazy downloads: English-only install is the smallest
(Whisper tiny+base, one MT model ~92 MB, two voices ~122 MB);
French/incoming add ~140 MB each only if requested. Measured peak
RAM ~0.7 GB in turbo mode. Text→first-audio measured 1.2 s (en) /
1.5 s (fr) on a slow shared ~1.5-CPU VM; end-of-sentence→first-audio
in turbo mode measured ~1.6 s there. On an ordinary PC turbo is
projected at or below 1 s — projected, not promised; turbo trades
Arabic recognition accuracy for speed.

## My voice (optional cloning)

`./run.sh --voice clone` speaks English/French in a voice cloned
from your own ~1-minute sample (XTTS-v2 path in
`src/lvt/voice_clone.py`). Honest trade-off: cloning models are
heavy (~2 GB, seconds per sentence on CPU) and conflict with the
≤1 s / any-computer goal, so Piper remains the fast default. Clone
only your own voice and tell interlocutors translation is automated.
