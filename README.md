<div align="center">

# 🎙️ Live Voice Translator

### Speak Arabic. Be heard in natural English or French.

**A virtual microphone for Google Meet, Zoom, Teams and Discord —**
**fully offline, built for weak computers, honest about its limits.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-blue.svg)](#install-one-command)
[![Offline](https://img.shields.io/badge/Offline-after%20one--time%20download-green.svg)](#privacy)
[![RAM](https://img.shields.io/badge/RAM-%3C0.7%20GB%20in%20fast%2Fturbo-brightgreen.svg)](#modes-measured-not-promised)
[![Arabic README](https://img.shields.io/badge/README-%D8%A7%D9%84%D8%B9%D8%B1%D8%A8%D9%8A%D8%A9-orange.svg)](README.ar.md)

![Live Voice Translator](docs/social-preview.png)

*Created by **Mostaf Lahkimi** so people can talk, teach and help each other
across cultures — in their own language, heard in the listener's language,
without barriers.*

</div>

---

## ✨ What it does

You speak **Arabic** into your real microphone. The program recognises your
speech, translates it **by meaning** (not word by word), and speaks it in
**English or French** into a **virtual microphone**. Any app that lets you
choose a microphone — Google Meet, Zoom, Microsoft Teams, Discord,
WhatsApp Web — receives the translated voice as your microphone input.

The other direction works too: the other speaker's English/French can reach
you as live Arabic text, or as Arabic voice in your earphones.

Everything runs **locally on your computer**: no cloud, no account, no fees
after a one-time model download. Your voice never leaves your machine.

![Architecture](docs/architecture.png)

## 🚀 Install (one command)

```bash
git clone https://github.com/MostafLahkimi/live-voice-translator.git
cd live-voice-translator
./start.sh
```

That is all. On first run `./start.sh` installs what is needed (one-time
download), creates the virtual microphone, and starts the translator.
Then, in Google Meet: **Settings ⚙ → Audio → Microphone →
"LVT Virtual Microphone (translated voice)"** — and speak Arabic.

```bash
./start.sh              # English, balanced mode (default)
./start.sh fr           # French
./start.sh en turbo     # fastest — weakest computers
./start.sh en quality   # best offline grammar, continuous explanation
./start.sh en cloud     # NVIDIA free NIM APIs: fastest accurate dubbing
                        # (internet + free key, see docs/CLOUD-NVIDIA.md)
```

**Requirements:** Ubuntu/Debian Linux, a modern CPU, **4 GB RAM is enough**
for `turbo`/`fast` (measured peak RAM < 0.7 GB), no GPU. Use headphones so
your microphone does not pick up speaker audio.

<details>
<summary><b>Manual steps, testing without a call, and the Rust core</b></summary>

```bash
./scripts/install.sh            # one-time: models + Python environment
./scripts/install.sh fr         # add French (lazy, only if you want it)
./scripts/install.sh quality    # add NLLB quality models
./scripts/install.sh incoming   # add incoming-direction models
./scripts/setup-virtual-mic.sh  # create the virtual microphone (per session)
./run.sh                        # start (Rust core if built, else Python)
./scripts/teardown-virtual-mic.sh
```

Test without a call:

```bash
./run.sh --demo --output local                 # sample sentence → your speakers
./run.sh --text "شكرا لك على وقتك" --output local
./run.sh --cli --output local                  # speak Arabic, hear English
```

Optional Rust core (capture/VAD/orchestration hot path, zero external
crates, builds offline; Python fallback has the same models and modes):

```bash
# Install Rust once: https://rustup.rs
cd rust && cargo build --release && cd ..
./run.sh            # uses the Rust core automatically
./run.sh --python   # force the Python fallback
```

</details>

## 🎛️ Modes (measured, not promised)

Measured on a **continuous 18-sentence Arabic physics lesson** (synthesised
speech, 138 s, 0.4 s pauses) on a slow, shared VM CPU (~1.5 cores) — a
normal PC is several times faster. "First audio" = end of your sentence →
first translated audio.

| Mode | Command | Models | First audio | Terms correct | Peak RAM | Download |
|---|---|---|---|---|---|---|
| **`turbo`** | `./start.sh en turbo` | Whisper tiny + Argos | **−0.44 s** (starts before you finish) · 18/18 ≤ 1 s | 26/34 | 0.61 GB | ~0.2 GB |
| **`fast`** ⭐ default | `./start.sh` | Whisper base + Argos | **0.86 s** mean · 14/18 ≤ 1 s | 30–31/34 | 0.62–0.66 GB | ~0.35 GB |
| **`cloud`** | `./start.sh en cloud` | NVIDIA Parakeet ASR (Arabic) + hosted LLM MT + Magpie TTS | target < ~2 s after each clause; **not yet measured live** (needs your free key) | — | light locally | quality models for fallback |
| **`quality`** | `./start.sh en quality` | Whisper small (beam 2, Silero VAD) + NLLB-600M OCJS-pruned (446 MB) | clause streaming; 5–8 s lag on slow shared VM CPU | word accuracy 0.90–0.92 continuous explanation | ~1.6 GB | ~0.9 GB on disk after pruning |
| **`max`** | `./start.sh en max` | Whisper large-v3-turbo + NLLB-600M | 25.9 s | 33/34 | ~2.3 GB | ~2.3 GB |

- `turbo`/`fast` are for **weak computers and live conversation**.
- `cloud` is for **fast, accurate dubbing while always online**:
  clause chunks (~3–9 s) are dubbed while you keep talking, no long
  silence then a burst. Free NVIDIA trial tier (~40 req/min reported,
  prototyping terms), audio/text go to NVIDIA; automatic fallback to
  `quality` offline. Arabic guide: docs/CLOUD-NVIDIA.md.
- `quality` is for **lessons and conferences offline**: much stronger
  grammar, French translated **directly** Arabic→French (no pivot).
  Continuous-explanation word accuracy measured 2026-12-27:
  small+beam2 0.93 vs base+beam1 0.63–0.81 (synthesised speech).
- `max` is the best quality we measured, but it is **not** live-lesson
  speed on weak hardware — strong PC, conferences with pauses.
- Honest note: under heavy CPU contention `fast` measured 1.66 s mean
  instead of 0.86 s. Numbers are from synthesised speech; your clear human
  voice may do better, but that is not measured yet.
- **OCJS storage**: quality/max NLLB is orbit-pruned locally to the
  Arabic/English/French subspace (256k → 84k tokens, 623 → 446 MB,
  lesson terms 34/34, exact kept rows — see docs/ALGORITHMS.md).
- NLLB-200 models are CC-BY-NC: personal/open use is fine; do not sell
  the model itself.

## 🧠 The mathematics inside

When a problem appears, we look for the answer in mathematics and build an
algorithm for this system. Full derivations and measurements:
**[docs/ALGORITHMS.md](docs/ALGORITHMS.md)**.

### TK-JBM — Twin-Key Joint Bilingual Memory (the ≤ 1 s breakthrough)

Both languages stored **together in one record**: Arabic skeleton key +
Arabic text + target text + pre-synthesised audio, payloads interned so
many Arabic variants share one payload, twin-key indexed, a 64-dim int8
joint embedding of *both* languages (64 bytes/record), front-coded
storage (647 glossary pairs → 39 KB), 32 MB LRU session budget.

The timing secret: speech recognition costs nearly constant time per call,
so no faster model crosses ≤ 1 s serially on a weak CPU. Instead, at ~62%
of your sentence the **stable head is committed, translated and
synthesised while you are still speaking**; at sentence end the head audio
plays immediately while the tail is processed underneath it. Work moves
*inside* your speaking time. Result: `turbo` first audio starts **before**
your sentence ends (−0.44 s mean, 18/18 ≤ 1 s); `fast` averages 0.86 s.

### EFTR — Echo-Folding & Term Resonance

Born from a real failure: a 0.4 s fragment made recognition loop one word
~140 times and backlog lag exploded to 21.4 s; mangled terms
(السيلي كون، الخلية الشنسية) silently broke the glossary (12/34 terms).
EFTR folds repetition under a duration-anchored word budget (more than
~4 words/second is physically impossible) and resonates mangled/split
terms back to canonical glossary keys via Arabic phonetic skeletons.
Same lesson after EFTR: **32/34 terms, max lag 6.7 s**.

### More math-grounded pieces

- **Viterbi dynamic programming** — globally optimal term segmentation,
  O(n·W), instead of greedy matching.
- **Bayesian confidence + expected-cost cascade** — escalate to a bigger
  model only when `(1−P)·L > C`.
- **M/G/1 queueing controller** — Pollaczek–Khinchine wait formula;
  sheds load before backlog can explode.
- **Information-theoretic echo score** — entropy detects decoder loops.
- **Seamless layer** — pre-roll VAD (first phoneme never clipped),
  fragment rescue, exactly-once sentence ledger (nothing dropped or
  repeated), tapered clause scheduling, equal-power prosody joins
  (cos²+sin²=1), adaptive pace, non-blocking playback.

> Honesty: the mathematical ingredients are established; the combinations,
> cost functions and thresholds are designed and measured here. We make
> **no world-first claim** and no claim of equalling cloud ChatGPT-class
> translation — we approach it in grammar and terminology, measured, with
> the remaining gap stated plainly.

## 🌍 Languages, glossaries, incoming direction

- **English** — direct Arabic→English. **French** — `./start.sh fr`
  (Arabic→English→French pivot in light modes, +0.2–0.4 s; direct
  Arabic→French in `quality`/`max`). Verified:
  «مرحبا اسمي مصطفى وأنا أدرس الإلكترونيات» →
  *"Bonjour, je m'appelle Mustafa, et j'étudie électronique."*
- **669 editable glossary terms** in [`glossaries/`](glossaries/) — physics
  (364), mathematics, computer science/AI, engineering, business, academic —
  Arabic → exact English **and** French, masked before translation and
  restored exactly, so الإلكترونيات is always "electronics", never
  "e-mail". Numbers, units and symbols are protected (300000 stays 300000).
  Add your own terms in the same JSON format.
- **Incoming direction** — `./run.sh --incoming text` shows the other
  speaker as live Arabic text; `--incoming voice` speaks Arabic into your
  earphones (**headphones required**, echo guard included);
  `--incoming original` leaves audio untouched.

## 🎤 Your own voice (optional)

`./run.sh --voice clone` speaks English/French in a voice cloned from your
own ~1-minute sample (XTTS-v2 path), aiming for your timbre and manner.
Honest trade-off: cloning models are heavy (~2 GB, seconds per sentence on
CPU) and conflict with the ≤ 1 s / any-computer goal, so the fast stock
voice remains the default. Clone only your own voice, and tell the other
party the translation is automated.

## 🗂️ Project structure

```
live-voice-translator/
├── start.sh                 ⭐ one command: install + virtual mic + run
├── run.sh                   start (Rust core if built, else Python)
├── rust/                    Rust core: capture, VAD, orchestration, streaming
├── src/lvt/
│   ├── bilingual_memory.py  TK-JBM joint bilingual memory
│   ├── lesson_wave.py       EFTR echo-folding & term resonance
│   ├── seamless.py          no-cuts continuous-speech layer
│   ├── math_algos.py        Viterbi DP, Bayesian cascade, M/G/1, entropy
│   ├── algorithms.py        speculative boundaries, guards, segmentation
│   ├── glossary.py          term masking/restoration, number protection
│   ├── pipeline.py          sentence pipeline, partial/speculative ASR
│   ├── engines.py           Whisper / CTranslate2 MT / Piper, speed-tuned
│   ├── incoming.py          other speaker → Arabic text/voice
│   ├── voice_clone.py       optional own-voice cloning path
│   ├── server.py            model server called by the Rust core
│   └── app.py               Python GUI/CLI — full fallback
├── glossaries/              669 editable terms (physics, maths, CS, …)
├── scripts/                 installer, virtual mic, benchmark, lesson test
├── tests/                   Python unit tests (105 passing)
├── docs/
│   ├── ALGORITHMS.md        the mathematics, derived and measured
│   ├── architecture.png     system architecture
│   └── social-preview.png   repository preview image
├── README.md                this file (English)
└── README.ar.md             Arabic README
```

## 🛠️ Development

```bash
./scripts/install.sh                          # models + Python environment
cd rust && cargo test && cd ..                # Rust tests
.venv/bin/python -m pytest tests/             # Python tests
.venv/bin/python scripts/benchmark.py         # latency benchmark
.venv/bin/python scripts/lesson_test.py fast 400 live   # continuous-lesson test
```

**Adding a target language:** an Argos (or NLLB) model from Arabic, a Piper
voice, and an entry in `src/lvt/config.py`. See
[CONTRIBUTING.md](CONTRIBUTING.md) — contributions with before/after
measurements are especially welcome.

## 🗺️ Roadmap

- [ ] Real-microphone + Meet validation on weak PCs (4 GB RAM) — your
      reports welcome
- [ ] Own-voice cloning tested with a real sample, then latency work
- [ ] More target languages fully wired (Spanish, German, …)
- [ ] Storage mathematics: large-model quality on small devices
- [ ] Windows/macOS virtual-microphone support

## ⚖️ Honest limits

- Translation is good for short, clear sentences; grammar and some words
  still err, especially with dialect or noise. Speak clear Modern Standard
  Arabic, short sentences, close microphone. The live transcript helps you
  verify what was said.
- We do **not** claim 90% understanding for every topic, flawless
  operation, or world-number-one status. Those need real-microphone
  testing on many machines — help us measure.
- Listener gaps remain in `quality` mode on slow CPUs because spoken
  English is shorter than the Arabic and processing adds time per sentence.

## 🔒 Privacy

- **Tell the other party the translation is automated.** Do not use this
  program to hide that.
- All processing is on your computer; your voice is never sent to a server.
- No account, no tracking, no fees.

## 🩹 Troubleshooting

- **Virtual microphone not in Meet:** run `./start.sh` (or
  `./scripts/setup-virtual-mic.sh`) before opening Meet, then refresh the
  Meet page. Check: `pactl list short sources | grep lvt`.
- **The other side cannot hear me:** the call app must select
  "LVT Virtual Microphone", not your real microphone.
- **Program does not hear me:** it captures your real microphone by
  name (never the LVT virtual mic, even if that became the system
  default) and prints `Listening on real microphone: …` at startup.
  If that line names the wrong device, force yours:
  `LVT_MIC_SOURCE=<name from pactl list short sources> ./start.sh`.
  Speak closer to the microphone.
- **⚠ fallback warning:** an engine is not installed; re-run
  `./scripts/install.sh`.

## 📄 License

[MIT](LICENSE) © Mostaf Lahkimi — free to use, study, improve and share.
Model licences differ (e.g. NLLB-200 is CC-BY-NC); see the modes table.

---

<div align="center">

**Speak your language. Be understood in theirs. No barriers.** 🌍

*If this helps you talk with friends, teach, or learn across cultures,
a ⭐ helps others find it.*

</div>
