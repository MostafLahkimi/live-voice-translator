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
