"""Math-grounded original algorithms for Live Voice Translator.

Designed 2026-12-25 from the sea of mathematics, applied originally to
this system (Arabic continuous lesson -> English/French virtual mic,
weak CPU, offline). Ingredients are established mathematics; the
combination, cost functions and thresholds are designed and measured
here. No claim of world-first novelty for the ingredients.

1. Viterbi term segmentation (dynamic programming).
   EFTR resonance was greedy longest-window-first, which can steal
   tokens from a better neighbouring match. Here token positions are
   states of a DAG; edges are "keep token" (score 0) or "replace
   window i..j with glossary term T" with log-odds score
       s = a*(ratio - theta) - b*(j-i)        (a=10, theta=0.82, b=0.35)
   The globally optimal segmentation is found by DP in O(n*W) time,
   W=4 window width — microseconds, exact optimum of the stated cost.

2. Bayesian STT confidence + expected-cost cascade.
   Whisper segment diagnostics (avg_logprob, no_speech_prob,
   compression_ratio) are combined as naive-Bayes log-odds:
       logit P(good|x) = w0 + w1*avg_logprob + w2*logit(1-no_speech)
                         - w3*max(0, compression-2.2) - w4*echo_risk
   Re-transcribing with a larger model costs C seconds; accepting a
   bad transcript costs L (mistranslation spoken aloud). Escalate iff
   (1-P(good))*L > C  — the Bayes decision rule minimising expected
   loss. Fast sentences stay fast; only doubtful ones pay.

3. Queueing-theoretic latency controller (M/G/1).
   Sentences arrive at rate lambda, service time S (STT+MT+TTS).
   Utilisation rho = lambda*E[S]; mean waiting (Pollaczek-Khinchine)
       Wq = lambda*E[S^2] / (2*(1-rho))
   diverges as rho->1, which is exactly the lesson backlog explosion
   measured 2026-12-25 (lag 21 s). The controller tracks EWMA of
   lambda, E[S], E[S^2]; when rho > 0.85 it sheds load in order of
   least quality loss (beam, clause length, speculative work, then
   mode downgrade); when rho < 0.45 it may upgrade quality. This is
   admission control from queueing theory, tuned to speech.

4. Information-theoretic echo score.
   Normalised token entropy H/log(n) plus compression ratio detect
   degenerate decoder loops (low entropy = repetition) independently
   of the exact repeated unit — a second, orthogonal EFTR guard.
"""
import math
from collections import Counter


# ------------------------------------------------- 1. Viterbi segmentation
def viterbi_segment(tokens, edge_score, max_window=4):
    """Optimal segmentation by dynamic programming.

    edge_score(i, j) -> (score, replacement_or_None) for window
    tokens[i:j]; replacement None means keep original tokens.
    Returns list of output strings. Exact optimum of sum of scores.
    """
    n = len(tokens)
    NEG = float("-inf")
    best = [NEG] * (n + 1)
    best[0] = 0.0
    back = [None] * (n + 1)          # back[j] = (i, replacement)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_window), j):
            if best[i] == NEG:
                continue
            score, repl = edge_score(i, j)
            if score is None:
                continue
            if best[i] + score > best[j]:
                best[j] = best[i] + score
                back[j] = (i, repl)
    if back[n] is None and n:
        return list(tokens)
    out, j = [], n
    while j > 0:
        i, repl = back[j]
        out.append(repl if repl is not None else " ".join(tokens[i:j]))
        j = i
    return list(reversed(out))


def resonance_edge_score(resonator, tokens):
    """Build edge_score for EFTR resonance under the log-odds cost."""
    from .lesson_wave import skeleton

    def edge(i, j):
        n = j - i
        if n == 1:
            keep = (0.0, None)
        else:
            keep = None               # multi-token keep = sum of singles
        window = " ".join(tokens[i:j])
        if n == 1 and window in getattr(resonator, "protected", ()):
            return (0.0, None)   # already a known word: never rewrite
        sk = skeleton(window)
        cand, score = resonator._best(sk)
        if sk in resonator._by_skel:
            cand, score = resonator._by_skel[sk], 1.0
        if not cand or cand == window:
            return keep if keep else (None, None)
        # درس vs الدرس: same skeleton, only the ال prefix differs —
        # the spoken word was already correct, do not rewrite it.
        if score >= 0.999 and (
                cand.removeprefix("ال") == window
                or window.removeprefix("ال") == cand):
            return keep if keep else (None, None)
        need = resonator.threshold if n == 1 else max(resonator.threshold, 0.86)
        if score < need:
            return keep if keep else (None, None)
        # log-odds: reward above threshold, penalise swallowing tokens
        s = 10.0 * (score - resonator.threshold) - 0.35 * (n - 1)
        if n == 1 and s <= 0:
            return keep
        return (s, cand) if (keep is None or s > 0) else keep
    return edge


# --------------------------------------- 2. Bayesian confidence + cascade
def stt_confidence(avg_logprob=-0.3, no_speech_prob=0.05,
                   compression_ratio=1.5, words_per_second=2.5):
    """P(transcript is good) via naive-Bayes log-odds of Whisper
    diagnostics. Calibrated roughly on the 2026-12-25 lesson test:
    clean sentences avg_logprob~-0.2..-0.45, loops <~-0.8 with
    compression>2.4."""
    p_speech = min(max(1.0 - no_speech_prob, 1e-4), 1 - 1e-4)
    logit = (1.6
             + 3.2 * avg_logprob
             + 0.9 * math.log(p_speech / (1 - p_speech)) / 4.0
             - 2.2 * max(0.0, compression_ratio - 2.2)
             - 1.4 * max(0.0, words_per_second - 3.6))
    return 1.0 / (1.0 + math.exp(-logit))


def should_escalate(confidence, escalate_cost_s=3.0, bad_cost_s=12.0):
    """Bayes decision: escalate iff expected loss of accepting,
    (1-P)*L, exceeds escalation cost C."""
    return (1.0 - confidence) * bad_cost_s > escalate_cost_s


# ------------------------------------------ 3. Queueing latency controller
class QueueController:
    """M/G/1 utilisation tracker + load-shedding recommendation."""

    def __init__(self, alpha=0.35):
        self.alpha = alpha            # EWMA weight
        self.lam = None               # arrivals / second
        self.es = None                # E[S]
        self.es2 = None               # E[S^2]
        self._last_arrival = None

    def _ewma(self, old, x):
        return x if old is None else (1 - self.alpha) * old + self.alpha * x

    def observe(self, arrival_t, service_s):
        if self._last_arrival is not None and arrival_t > self._last_arrival:
            inst_lam = 1.0 / (arrival_t - self._last_arrival)
            self.lam = self._ewma(self.lam, inst_lam)
        self._last_arrival = arrival_t
        self.es = self._ewma(self.es, service_s)
        self.es2 = self._ewma(self.es2, service_s * service_s)

    @property
    def rho(self):
        if self.lam is None or self.es is None:
            return 0.0
        return self.lam * self.es

    def mean_wait(self):
        """Pollaczek-Khinchine mean queue waiting time (seconds)."""
        rho = self.rho
        if rho <= 0 or self.es2 is None:
            return 0.0
        if rho >= 0.999:
            return float("inf")
        return self.lam * self.es2 / (2.0 * (1.0 - rho))

    def action(self):
        """'upgrade' | 'hold' | 'shed_light' | 'shed_hard'."""
        rho = self.rho
        if rho > 0.95:
            return "shed_hard"        # downgrade mode / drop speculation
        if rho > 0.85:
            return "shed_light"       # beam 1, shorter clauses, no partials
        if 0 < rho < 0.45:
            return "upgrade"          # headroom: better model/beam affordable
        return "hold"


# ------------------------------------- 4. Information-theoretic echo score
def echo_score(text):
    """0..1 degeneracy score: 1 = pure repetition. Combines normalised
    token entropy (information theory) with unique-token ratio."""
    tokens = (text or "").split()
    if len(tokens) < 6:
        return 0.0
    counts = Counter(tokens)
    n = len(tokens)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    norm_entropy = entropy / math.log2(n) if n > 1 else 0.0
    unique_ratio = len(counts) / n
    return max(0.0, min(1.0, 1.0 - 0.5 * norm_entropy - 0.5 * unique_ratio))
