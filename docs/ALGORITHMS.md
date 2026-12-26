# Algorithms — الخوارزميات

Original algorithms designed for this system (Arabic continuous
lesson → English/French virtual microphone, weak CPU, offline),
grounded in established mathematics. Ingredients are known math;
the combinations, cost functions and thresholds are designed and
measured here. **No claim of world-first novelty for ingredients.**

## EFTR — Echo-Folding & Term Resonance (`src/lvt/lesson_wave.py`)
Born from the 2026-12-25 continuous-lesson failure: STT loops
(«سنة» ×140, backlog lag 21 s) and mangled terms (السيلي كون,
الخلية الشنسية) silently breaking the glossary guarantee.
- **Duration-anchored word budget**: > ~4 words/s of transcript is
  physically impossible for the audio → echo-folded.
- **Phonetic skeleton**: Arabic confusion classes unified
  (ض/د، ص/س، ش/س، ث/س، ذ/ز، ظ/ز، ط/ت، ق/ك، ح/خ، ة/ه…) so
  الضوء/الدوء and فنحصل/فنحسل collide exactly.
- **Term resonance**: skeleton edit-distance ratio ≥ 0.82 against
  glossary + repair lexicon, windows of 1–4 tokens (split words
  rejoin), clear-winner margin required.

## Viterbi term segmentation (`src/lvt/math_algos.py`)
Greedy longest-window resonance can steal tokens from a better
neighbouring match. Token positions are DAG states; edges are
"keep" (0) or "replace window with term" with log-odds score
`s = 10·(ratio − 0.82) − 0.35·(window−1)`. Dynamic programming
finds the globally optimal segmentation in O(n·W), W=4.

## Bayesian STT confidence + expected-cost cascade
Whisper diagnostics (avg_logprob, no_speech_prob,
compression_ratio, words/s) combine as naive-Bayes log-odds into
P(transcript good). Re-transcribing with a larger model costs C;
accepting a bad transcript costs L. Escalate iff `(1−P)·L > C`
— the Bayes decision rule. Quality mode = base primary, small
only on doubtful sentences.

## Queueing latency controller (M/G/1)
Sentences arrive at rate λ, service S = STT+MT+TTS. Utilisation
ρ = λ·E[S]; Pollaczek–Khinchine mean wait
`Wq = λ·E[S²] / (2(1−ρ))` diverges as ρ→1 — exactly the measured
lesson backlog explosion. EWMA tracking of λ, E[S], E[S²];
ρ>0.85 sheds load, ρ<0.45 may upgrade quality.

## Information-theoretic echo score
Normalised token entropy + unique-token ratio: degenerate decoder
loops have low entropy whatever the repeated unit is — an
orthogonal guard to EFTR's exact-period folding.

## Inline term code-switching for NLLB
Qterm placeholders break NLLB syntax; substituting the exact
target term into the Arabic sentence lets NLLB copy it while
keeping grammar (measured 2026-12-25: "The band gap in silicon
is equal to 1.12 electron volts at room temperature.").
Argos keeps placeholders, which it handles intact.

## Modes
| mode | STT | MT | download | use |
|---|---|---|---|---|
| turbo | whisper tiny | Argos | ~0.2 GB | weakest computers |
| fast | whisper base | Argos | ~0.35 GB | default |
| quality | base→small cascade | NLLB-600M int8 | ~1.1 GB | lessons |
| max | whisper large-v3-turbo | NLLB-600M int8 | ~2.3 GB | best quality |

NLLB-200 is CC-BY-NC: personal/open use fine; do not sell the
model itself. Measured numbers live in README.md / README.ar.md.

## Seamless layer (`src/lvt/seamless.py`, 2026-12-26)
- **Lindley listener timeline**: playback start
  `P_n = max(R_n, P_{n-1}+D_{n-1}+pause)`; audible gap is the
  objective. Pause control law shrinks 220→70 ms as backlog grows.
- **Equal-power crossfade** (cos²+sin²=1) + silence trim + clamped
  RMS normalisation at clause joins: no loudness dips/jumps, no
  stacked Piper silence.
- **Tapered clause scheduling**: budgets 6,10,16,24,36 words —
  fast first audio, O(log n) joins, natural later prosody.
- **Adaptive pace**: TTS length_scale targets ~82% of the Arabic
  sentence duration (clamped), filling listener gaps.
- **Exactly-once ledger + fragment rescue + pre-roll VAD + 12 s
  cap**: no dropped, duplicated, clipped or mid-sentence-split
  speech. Async playback queue so paplay blocking never stalls STT.
- Measured quality lesson: 18/18 sentences, 0 empty, first-audio
  5.0 s mean, max lag 7.4 s, terms 31/34, mean listener gap 2.8 s
  on slow shared CPU. Gaps remain; no world-first/number-one claim.

## TK-JBM — Twin-Key Joint Bilingual Memory (`src/lvt/bilingual_memory.py`, 2026-12-26)
For Mustafa's 4 GB RAM PC and the ≤1 s first-audio barrier.
Measurement that forced the design: Whisper STT cost is nearly
constant per call (tiny ~1.1 s, base ~1.7–2.1 s on the shared VM,
almost independent of audio length — encoder-bound), so serial
end-of-sentence STT+MT+TTS-first summed to ~3.2 s mean first-audio
(fast, 2026-12-26 baseline). No faster model crosses ≤1 s serially
on weak CPU; the work must move *inside* the speaking time.
- **Joint record**: Arabic skeleton key + Arabic text + target text
  + pre-synthesised target audio in ONE record; target payloads
  interned (many Arabic STT variants share one payload).
- **Twin keys**: Arabic skeleton index + target-token index +
  64-dim int8 joint embedding (hashed n-grams of BOTH languages in
  one vector; cosine = integer dot product, 64 B/record).
- **Front-coded storage**: sorted skeleton keys share prefixes;
  glossary preload 647 pairs → 630 entries, 39 KB serialised
  (0.65× naive). Session audio under a 32 MB byte-budget LRU;
  glossary pinned. RAM stays <1 GB in fast/turbo (measured below).
- **Stable-prefix commit**: partial transcript at ~62% of the
  sentence; all but the last 2 words (truncation uncertainty) are
  committed, EFTR-resonated, translated and synthesised *during
  speech*, stored as a joint record. At sentence end the head
  audio emits immediately; final STT + tail MT/TTS hide under the
  head's spoken duration. Tail split by DP token alignment
  (align_tail) — naive common-prefix re-spoke most of the sentence
  (spoken 163 s vs 115 s baseline, measured and fixed).
- **Queueing**: first-audio-after-end = max(0, head_ready −
  speech_end) on a single-server Lindley timeline over measured
  service times; M/G/1 load-shed skips a partial when the server
  is >1 s behind, so backlog cannot cascade.
- Tiny-STT heads were measured and rejected for fast mode
  (mistranslated heads, e.g. "We're schilling…", cannot be
  unsaid); fast partials use base, turbo keeps tiny throughout.
Measured live lesson (18 sentences, synthesised Arabic, slow
shared VM, single-server timeline simulation):
| mode | first-audio after speech end | ≤1 s | terms | peak RAM |
|---|---|---|---|---|
| fast baseline (no TK-JBM) | 3.21 s mean | 0/18 | 30/34 | 676 MB |
| fast + TK-JBM | 0.86 s mean (1.66 s in a second run under heavy VM contention) | 14/18 (7/18 contended) | 30–31/34 | 616–662 MB |
| turbo + TK-JBM | −0.44 s mean (starts before speech ends) | 18/18 | 26/34 | 613 MB |
Listener gaps: fast 1.83 s → 0.72–1.02 s mean; turbo 0.55 s.
Honest limits: simulation, not real microphone/Meet on Mustafa's
PC; head fragment translation can be grammatically imperfect;
fast ≤1 s is mean-level on this VM, not every sentence; turbo
crosses ≤1 s consistently here at lower term accuracy. Ingredients
(front-coding, interning, hashed embeddings, prefix commit) are
established; the joint bilingual record + twin keys + commit
horizon combination is designed and measured here. No world-first
claim. Reproduce: `.venv/bin/python scripts/lesson_test.py fast 400 live`

## OCJS — Orbit-Closed Joint Storage (`src/lvt/storage.py`, 2026-12-26 part 2)
Goal: large-model quality on small/weak devices (Mustafa's 4 GB RAM
PC; beyond that, AI on tiny devices). Mathematics searched and
measured: quantisation (already int8), low-rank SVD, tensor
decomposition, sparse coding, product quantisation, weight sharing,
distillation caches.
- **Measured rejection of low-rank**: FFN weight (4096x1024) singular
  spectrum is flat — rank 128 keeps 40% of Frobenius energy, rank 512
  only 79% at 0.625x storage. SVD/PQ/sparse perturb every weight;
  the runtime (CTranslate2) has no int4/PQ kernel anyway.
- **The waste is vocabulary, not depth**: NLLB-600M int8 is 623 MB;
  its tied embedding (encoder = decoder = projection, one shared
  matrix) is 256,206 x 1024 int8 = 262 MB (42%) for 200 languages.
  We need Arabic -> English/French.
- **Orbit closure selection**: keep token iff (a) script closure —
  every alphabetic char Arabic or in en/fr/Greek-science alphabet
  (outside-orbit tokens can never arise from ar/en/fr text nor need
  generating); (b) rank horizon — vocab index < 140,000 (frequency
  ordered), or Arabic-script (all kept, source side), or length <= 2
  subword atoms; (c) corpus closure — every token SPM emits for our
  651 glossary terms (ar/en/fr); (d) specials + arb_Arab/eng_Latn/
  fra_Latn. Result: 83,982 tokens.
- **Exact-row joint storage**: kept embedding rows and per-row int8
  scales copied bit-identically; all other variables untouched.
  On the kept subspace the pruned model is the large model, with
  zero approximation error. Decoder softmax shrinks O(256206*d) ->
  O(83982*d) per token: storage and latency fall together.
- **Decomposition fallback**: rare input tokens outside the orbit
  split greedily into kept subword atoms (closure guaranteed: every
  alphabet character is kept), never <unk>.
- **Pitfall measured**: Python `str.splitlines()` splits on unicode
  whitespace inside tokens, shifting vocab indices and silently
  misaligning language-token rows (output flipped to Esperanto).
  Vocabulary must be read with `split("\n")` only.
Measured (18-sentence Arabic physics lesson, text MT, slow shared VM):
| variant | model.bin | vocab | terms | s/sentence | peak RSS |
|---|---|---|---|---|---|
| full NLLB int8 | 622.6 MB | 256,206 | 34/34 | 2.51 | 719 MB |
| OCJS script-only | 499.4 MB | 136,360 | 34/34 (output identical) | 1.81 | 602 MB |
| OCJS horizon 140k (default) | 445.5 MB | 83,982 | 34/34 | 1.71 | 547 MB |
| OCJS horizon 100k | 426.0 MB | 64,927 | 33/34 | 1.57 | 526 MB |
| OCJS horizon 60k | 406.5 MB | 45,984 | 32/34 | 2.27* | 551 MB |
*VM contention varies run to run; size/RSS/terms are the solid axes.
Quality mode now prefers `models/nllb-600m-ocjs` (installer prunes
after download and removes the full model; LVT_KEEP_FULL_NLLB=1 keeps
it). Total quality stack on disk: Whisper base+small cascade +
OCJS NLLB 446 MB + Piper voice — fits a 4 GB RAM PC with RAM to
spare (MT peak RSS 547 MB measured). Honest limits: download is
still the full 623 MB once (pruning is local; a pre-pruned download
would need hosting + CC-BY-NC redistribution care); rare-word
generation beyond the orbit composes from subwords and can loop
(horizon 60k "Well, well..." — why 140k is default); body weights
(360 MB int8 transformer) remain — int4/PQ would need a runtime
kernel CTranslate2 does not have. Ingredients (vocab pruning, tied
embeddings, subword fallback) are established; the orbit-closure
selection + exact-row joint storage + decomposition composition is
designed and measured here. No world-first claim.
Reproduce: `.venv/bin/python scripts/prune_nllb.py [horizon]`

## QMS — Quantum-inspired Matrix-product Storage (`src/lvt/quantum_storage.py`, 2026-12-26 part 3)
Mustafa's idea: think quantum-mechanically — make quantum-style
computation possible on ordinary computers. The classical shadow of
quantum mechanics is the tensor network: a many-qubit state is stored
as a matrix product state (MPS) when entanglement is limited, bond
dimension chi capping entanglement entropy S <= log2(chi). Applied to
a weight matrix: paired bit-interleaved tensorisation of row/column
indices, TT-SVD (= Schmidt decompositions across cuts, randomised
SVD), int8-quantised MPS cores O(d·phys·chi²) instead of O(m·n),
contracted back to dense int8 on install for CTranslate2.

**Measured verdict — the body is maximally entangled.** Representative
NLLB body matrices (132 total, 352 MB of the OCJS 446 MB): Schmidt
spectra are flat, entanglement entropy saturates log2(chi) at every
cut, and MPS truncation is destructive: 1024×1024 attention at
chi=32 stores 74 KB (ratio 0.072) with relative error 0.95; chi=64
ratio 0.27, error 0.84. FFN 4096×1024 chi=64 ratio 0.079, error
0.94. Plain low-rank SVD is equally flat (rank 128/1024: error
0.78). Trained transformer weights are random-matrix-like across
index-bit cuts; there is no low-entanglement structure to exploit.
Synthetic smooth matrices compress exactly as theory predicts
(unit-tested), so the method is sound — the weights are the obstacle.
Physics limit, plainly: classical tensor-network simulation cost is
exponential in entanglement (chi ~ 2^S); this is not a quantum
computer, no quantum speedup is claimed, and no storage magic exists
below the Shannon floor (body code entropy 7.36 bits/weight).

**Entanglement-guided fallback (the usable win):** when spectra are
flat, QMS falls back to sub-byte requantisation + bit-packing,
reconstructed to ordinary int8 at install (CT2 stores reciprocal
per-row scale: float = code/weight_scale — measured, a sign error
here destroys output). Lesson test, raw NLLB ar→en, 18 sentences,
beam 1, slow shared CPU (`scripts/quantum_storage_test.py`):
| variant | stored model.bin | terms | s/sentence |
|---|---|---|---|
| OCJS baseline | 446 MB | 27/34 | 1.38 |
| QMS int5 | **281 MB** | 26/34 | 1.40 |
| QMS int4 | **226 MB** | 25/34 | 1.47 |
Runtime RAM/latency unchanged after reconstruction (~1.0 GB peak for
the baseline process; variant peaks in the script are cumulative).
Mean per-matrix relative error int5 0.060, int4 0.129. Tokenizer
files (+5.5 MB) excluded from stored size. Ingredients (MPS/TT-SVD,
randomised SVD, sub-byte quantisation) are established; the
entanglement-measured selection between them for this system is our
composition. No world-first claim. Next honest step for smaller:
distillation/retraining into a genuinely smaller model, not storage
tricks on random-like weights.
