"""Original, self-contained algorithms for the Live Voice Translator.

This module deliberately contains no model, network, microphone, or file I/O.
Every component is a small deterministic rule that can be unit-tested in
isolation and inserted around the speech-recognition / machine-translation /
text-to-speech pipeline:

1. :func:`protect` / :func:`restore`
   *Number, unit, and symbol protection.*  Machine translation is good at
   prose and notoriously casual with ``3.14``, ``5 V``, ``E=mc²``, and Greek
   letters.  Those spans are replaced by placeholders such as ``⟦0⟧`` before
   translation and put back afterwards, byte for byte.

2. :class:`TermMemory`
   *Terminology consistency memory.*  The first translation chosen for a
   source term in a session wins; later variants produced by the translator
   are rewritten to that choice, so one concept keeps one name throughout a
   lecture instead of drifting between synonyms.

3. :class:`AdaptiveController`
   *Adaptive latency controller.*  Chooses ``turbo`` / ``fast`` / ``quality``
   processing from measured processing time, an estimated CPU load, and the
   length of the upcoming sentence, with hysteresis so the mode does not
   flap back and forth on every segment.

4. :class:`EchoGuard`
   *Echo / feedback guard.*  Decides whether an incoming recognised segment
   is probably our own text-to-speech output leaking back into the
   microphone, by combining a timing window with text similarity against
   recently spoken translations.

5. :func:`needs_retranscription` / :func:`segment_score`
   *Confidence gate.*  A tiny, explicit rule for when a recognition result
   is too unsure to speak and should be re-transcribed (for example with a
   larger model) instead of being translated as if it were certain.

6. :func:`split_sentences`
   *Sentence segmentation for long Arabic speech.*  Splits a long Arabic
   transcript on punctuation and conjunctions into clauses short enough to
   translate and speak one at a time, which bounds latency.

Honest limits, stated once here and again per component: these are heuristics,
not learned models.  They are predictable and cheap, and they will miss
unusual notations, unusual terminology, and acoustically ambiguous echoes.
Nothing in this module guarantees a translation is correct; it only removes
specific, well-understood ways for a live pipeline to go wrong.
"""

from __future__ import annotations

import math
import re
import time
import unicodedata
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from typing import Callable, Optional, Sequence, Union

__all__ = [
    "protect",
    "restore",
    "TermMemory",
    "AdaptiveController",
    "EchoGuard",
    "text_similarity",
    "needs_retranscription",
    "segment_score",
    "score_segment",
    "split_sentences",
]


# ---------------------------------------------------------------------------
# 1. Number / unit / symbol protection
# ---------------------------------------------------------------------------
#
# Algorithm: a single left-to-right scan with one master regular expression
# whose alternatives are ordered from most specific to least specific
# (equation > number-with-unit > bare number > formula fragment > standalone
# unit > Greek/symbol).  Python's ``re`` tries alternatives left to right at
# each position, so ordering *is* the priority rule.  Each match is swapped
# for ``⟦i⟧`` and the original span is stored in a list, so restoration is
# exact even if the translator reorders the placeholders.
#
# Limits: single-letter units (``V``, ``A``, ``W``, ``K`` ...) are protected
# only next to a number, because alone they are indistinguishable from
# ordinary words ("A" the article).  Chemical formulae are protected only
# when they contain a digit (``H2O``, ``CO2``), so acronyms are left alone.
# A formula whose variables spell a long English word ("Energy = ...") is
# intentionally not treated as a formula.

_DIGITS = r"[0-9٠-٩۰-۹]"  # Western, Arabic-Indic, Eastern Arabic digits
_SUPERSCRIPT = r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]"
_SUBSCRIPT = r"[₀₁₂₃₄₅₆₇₈₉₊₋]"
_GREEK = r"[Ͱ-Ͽ]"  # Greek and Coptic block: α β γ Δ λ π Ω ...
_VAR = rf"(?:[A-Za-z]|{_GREEK})"

# A number: optional sign, thousands separators, a decimal part using ".",
# the Arabic decimal separator "٫", or a decimal comma, an optional exponent,
# an optional "×10^…" scientific tail, or a simple fraction.  The thousands
# alternative is tried first so "1,000" is one number while "1,5" (decimal
# comma) still parses through the second alternative.
_NUMBER = (
    rf"[+\-±]?(?:"
    rf"{_DIGITS}{{1,3}}(?:[,٬]{_DIGITS}{{3}})+(?:[.٫]{_DIGITS}+)?"
    rf"|{_DIGITS}+/{_DIGITS}+"
    rf"|{_DIGITS}+(?:[.٫,]{_DIGITS}+)?"
    rf")"
    rf"(?:[eE][+\-]?{_DIGITS}+)?"
    rf"(?:\s*[×x]\s*10(?:\^[+\-]?{_DIGITS}+|⁻?{_SUPERSCRIPT}+))?"
)

# Units, longest first so "kHz" wins over "Hz" and "m/s²" over "m/s".
_UNITS = [
    "kg/m³", "g/cm³", "W/m²", "m/s²", "m/s^2", "km/h", "cm/s", "m/s",
    "J/mol", "mol/L", "N·m", "N*m", "kWh", "Wh",
    "keV", "MeV", "GeV", "eV", "kHz", "MHz", "GHz", "THz", "Hz",
    "µm", "μm", "nm", "mm", "cm", "km", "pm",
    "kPa", "MPa", "GPa", "Pa",
    "mV", "kV", "mA", "µA", "μA", "mW", "kW", "MW", "GW",
    "mJ", "kJ", "kΩ", "MΩ", "Ω",
    "µF", "μF", "nF", "pF", "mH", "µH", "μH", "mT",
    "kg", "mg", "µg", "μg", "mL", "dB", "ppm", "ppb",
    "ms", "µs", "μs", "ns", "min", "mol", "rad", "°C", "°F",
    "m²", "m³", "cm²", "cm³",
    # Single-letter units: only ever matched directly after a number.
    "V", "A", "W", "J", "K", "T", "F", "H", "S", "C", "L", "m", "g", "s", "h",
    "%", "٪", "°",
]
_UNIT = "(?:" + "|".join(re.escape(u) for u in _UNITS) + ")"
# Standalone (numberless) units must be unambiguous: at least two characters,
# or a symbol.  "min" is excluded here -- alone it usually means "minimum".
_STANDALONE_UNIT = "(?:" + "|".join(
    re.escape(u) for u in _UNITS if (len(u) >= 2 and u != "min") or u in "٪°Ω"
) + ")"

# A cluster of one to three juxtaposed variables, each optionally carrying a
# superscript, subscript, ^/_ exponent, or trailing digits: "E", "mc²",
# "nRT", "ΔE", "x₁".  Capping the cluster at three letters and demanding a
# non-letter after it is what stops "Energy = ..." or "E = energy" from
# being swallowed as a formula.
_VAR_CLUSTER = (
    rf"(?:{_VAR}(?:[_^]\{{?[A-Za-z0-9+\-]+\}}?|{_SUPERSCRIPT}+|{_SUBSCRIPT}+"
    rf"|{_DIGITS}+)?){{1,3}}"
)
_ATOM = (
    rf"(?:√\([^()]{{1,40}}\)|\([^()]{{1,40}}\)"
    rf"|{_NUMBER}(?:\s*{_VAR_CLUSTER})?"
    rf"|{_VAR_CLUSTER}(?:\s+{_GREEK}(?:{_SUPERSCRIPT}+|{_SUBSCRIPT}+)?)?)"
)
_OPERATOR = r"[-+*/·×÷±]"
# An equation: atoms joined by operators, a relation, then more atoms.
# Juxtaposition without an operator is only allowed inside a cluster
# ("mc²"), never across a space, so "x = y and z" stops after "y".
_EQUATION = (
    rf"(?<![A-Za-zͰ-Ͽ]){_ATOM}(?:\s*{_OPERATOR}\s*{_ATOM})*"
    rf"\s*(?:=|≈|≠|≤|≥|∝|≡)\s*[+\-]?\s*{_ATOM}"
    rf"(?:\s*{_OPERATOR}\s*{_ATOM})*"
    rf"(?![A-Za-zͰ-Ͽ])"
)

_PROTECT_RE = re.compile(
    "|".join(
        [
            # A placeholder already present in the source is protected as a
            # whole, so restoration can never confuse it with one of ours.
            r"⟦\s*[0-9٠-٩۰-۹]+\s*⟧",
            _EQUATION,
            # Number with a unit, percent, or degree: "5 V", "3.14 m/s",
            # "٥٠٪", "25 °C".  The lookahead stops "5 meters" matching "5 m".
            rf"{_NUMBER}\s*{_UNIT}(?![A-Za-zµμ])",
            # Bare number (integers, decimals, fractions, scientific).
            rf"(?<![\w.]){_NUMBER}(?![\w])",
            # Chemical formula containing a digit: H2O, CO2, H2SO4.
            r"(?<![A-Za-z])(?=[A-Za-z0-9]*[0-9])"
            r"(?:[A-Z][a-z]?[0-9]*){2,}(?![A-Za-z])",
            # Variable expression with a super/subscript: mc², x₁, a_n, x^2.
            rf"(?<![A-Za-zͰ-Ͽ]){_VAR}(?:[_^]\{{?[A-Za-z0-9+\-]+\}}?"
            rf"|{_SUPERSCRIPT}+|{_SUBSCRIPT}+)"
            rf"(?:{_VAR}(?:[_^]\{{?[A-Za-z0-9+\-]+\}}?|{_SUPERSCRIPT}+"
            rf"|{_SUBSCRIPT}+)?)*"
            rf"(?![A-Za-zͰ-Ͽ])",
            # Greek letter, optionally with a short subscript word: α, Δx,
            # λmax.  The lookahead keeps it from eating a following word.
            rf"{_GREEK}(?:[_^]\{{?[A-Za-z0-9+\-]+\}}?|{_SUPERSCRIPT}+"
            rf"|{_SUBSCRIPT}+|[A-Za-z]{{1,3}})?(?![A-Za-zͰ-Ͽ])",
            # Standalone unambiguous unit: "measured in Hz".
            rf"(?<![A-Za-zµμ]){_STANDALONE_UNIT}(?![A-Za-zµμ])",
            # A run of mathematical symbols: π, ∞, ∑, ∫, →, ±, √ ...
            r"[π∞√∑∫∂∇±≤≥≠≈→←↔×÷·]+",
        ]
    )
)

# Restoration must survive a translator that spaces or re-brackets the
# placeholder: "⟦ 0 ⟧", "⟦0 ]", "[ 0 ]", "⟦١⟧" (Arabic-Indic index), even
# "⟦1 0⟧" for index 10.
_RESTORE_RE = re.compile(r"[⟦\[]\s*([0-9٠-٩۰-۹](?:\s*[0-9٠-٩۰-۹])*)\s*[⟧\]]")
_DIGIT_VALUE = {}
for _i in range(10):
    _DIGIT_VALUE[str(_i)] = _i
    _DIGIT_VALUE[chr(0x0660 + _i)] = _i  # Arabic-Indic
    _DIGIT_VALUE[chr(0x06F0 + _i)] = _i  # Eastern Arabic


def protect(text: str) -> tuple[str, list[str]]:
    """Mask numbers, units, symbols, and formulae behind placeholders.

    Returns ``(masked_text, placeholders)`` where ``placeholders[i]`` is the
    original span replaced by ``⟦i⟧``.  Feed ``masked_text`` to the
    translator, then pass its output to :func:`restore`.

    >>> masked, saved = protect("الجهد 5 V والتردد 50 Hz")
    >>> masked, saved
    ('الجهد ⟦0⟧ والتردد ⟦1⟧', ['5 V', '50 Hz'])

    Limits: see the module notes.  In particular a lone ``V``/``A``/``W``
    with no number is left as prose, and a number written out in words
    ("five volts") is not detected at all.
    """
    if not text:
        return text, []
    placeholders: list[str] = []

    def _swap(match: re.Match[str]) -> str:
        placeholders.append(match.group(0))
        return f"⟦{len(placeholders) - 1}⟧"

    return _PROTECT_RE.sub(_swap, text), placeholders


def restore(
    text: str,
    placeholders: Union[Sequence[str], Mapping[object, str]],
) -> str:
    """Put protected spans back into translated text.

    ``placeholders`` is the list returned by :func:`protect` (a mapping from
    index, or from ``"⟦i⟧"``, to the original span is also accepted).
    Placeholders that the translator spaced out (``⟦ 0 ⟧``), re-bracketed
    (``[0]``), or renumbered in Arabic-Indic digits are still recognised.
    An unknown index is left untouched rather than guessed at, and a
    duplicated placeholder is restored in both places.

    Limit: if the translator deletes a placeholder entirely, the span is
    lost; no restoration rule can invent where it belonged.  Callers that
    care should compare placeholder counts before and after translation.
    """
    if not text or not placeholders:
        return text

    if isinstance(placeholders, Mapping):
        lookup: dict[int, str] = {}
        for key, value in placeholders.items():
            if isinstance(key, int):
                lookup[key] = value
            else:
                digits = [c for c in str(key) if c in _DIGIT_VALUE]
                if digits:
                    lookup[int("".join(str(_DIGIT_VALUE[c]) for c in digits))] = value
    else:
        lookup = dict(enumerate(placeholders))

    def _put_back(match: re.Match[str]) -> str:
        index = int(
            "".join(
                str(_DIGIT_VALUE[c]) for c in match.group(1) if c in _DIGIT_VALUE
            )
        )
        return lookup.get(index, match.group(0))

    return _RESTORE_RE.sub(_put_back, text)


# ---------------------------------------------------------------------------
# 2. Terminology consistency memory
# ---------------------------------------------------------------------------

_ARABIC_DIACRITICS = re.compile(r"[ً-ٰٟـ]")  # harakat + tatweel


def _normalise_term(term: str) -> str:
    """Key form of a term: case/space/diacritic-insensitive, alefs unified."""
    term = _ARABIC_DIACRITICS.sub("", term.strip().casefold())
    term = term.translate(str.maketrans("إأآٱ", "اااا", ""))
    term = term.replace("ى", "ي")
    return re.sub(r"\s+", " ", term)


class TermMemory:
    """Session memory that keeps one chosen translation per source term.

    Algorithm: *first choice wins.*  :meth:`remember` (or :meth:`observe`
    for a translator's own output) records the first translation seen for a
    source term as the session's chosen wording.  Any different wording seen
    later is remembered as a *variant*, and :meth:`apply` rewrites variants
    in new translations back to the chosen wording, longest variant first so
    a short variant cannot partially overwrite a longer phrase.  Matching is
    whole-phrase and case-insensitive, and the replacement adopts the
    capitalisation of the text it replaces ("Voltage" -> chosen "potential"
    becomes "Potential" at a sentence start).

    Limits: this enforces consistency, not correctness -- if the first
    translation was wrong, it will be consistently wrong until
    ``remember(..., overwrite=True)``.  It also cannot rewrite a variant it
    has never seen; pass the source text to :meth:`apply` with
    ``on_missing="append"`` if a missing term must be surfaced rather than
    silently dropped.  Memory is per instance (per session) and unbounded
    unless the caller calls :meth:`clear`; a lecture's vocabulary is small
    enough that this is a deliberate simplicity trade-off.
    """

    def __init__(self) -> None:
        # normalised source term -> {"source", "chosen", "variants": set}
        self._entries: dict[str, dict] = {}

    # -- recording ---------------------------------------------------------
    def remember(
        self,
        source_term: str,
        translation: str,
        variants: Optional[Iterable[str]] = None,
        *,
        overwrite: bool = False,
    ) -> str:
        """Record ``translation`` as the chosen wording; return the choice.

        If the term already has a chosen translation and ``overwrite`` is
        false, the existing choice is kept and ``translation`` is filed as a
        variant instead -- consistency beats later second thoughts.
        """
        source_term = source_term.strip()
        translation = translation.strip()
        if not source_term or not translation:
            raise ValueError("source_term and translation must be non-empty")
        key = _normalise_term(source_term)
        entry = self._entries.get(key)
        if entry is None:
            entry = {"source": source_term, "chosen": translation, "variants": set()}
            self._entries[key] = entry
        elif overwrite:
            if _normalise_term(entry["chosen"]) != _normalise_term(translation):
                entry["variants"].add(entry["chosen"])
            entry["chosen"] = translation
            entry["variants"].discard(translation)
        elif _normalise_term(entry["chosen"]) != _normalise_term(translation):
            entry["variants"].add(translation)
        for variant in variants or ():
            variant = variant.strip()
            if variant and _normalise_term(variant) != _normalise_term(entry["chosen"]):
                entry["variants"].add(variant)
        return entry["chosen"]

    def observe(self, source_term: str, candidate_translation: str) -> str:
        """Feed a translator's wording for a term; return what to actually say.

        The first candidate becomes the chosen translation; every later,
        different candidate becomes a variant and the chosen wording is
        returned instead.
        """
        return self.remember(source_term, candidate_translation)

    # -- lookup ------------------------------------------------------------
    def get(self, source_term: str, default: Optional[str] = None) -> Optional[str]:
        """Return the chosen translation for ``source_term``, or ``default``."""
        entry = self._entries.get(_normalise_term(source_term))
        return entry["chosen"] if entry else default

    @property
    def terms(self) -> dict[str, str]:
        """A copy of ``{source term: chosen translation}`` for this session."""
        return {e["source"]: e["chosen"] for e in self._entries.values()}

    def __contains__(self, source_term: object) -> bool:
        return isinstance(source_term, str) and _normalise_term(source_term) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Forget every term (start a new session)."""
        self._entries.clear()

    # -- enforcement -------------------------------------------------------
    def apply(
        self,
        translated_text: str,
        source_text: Optional[str] = None,
        *,
        on_missing: str = "ignore",
    ) -> str:
        """Rewrite known variants in ``translated_text`` to chosen wordings.

        If ``source_text`` is given, terms occurring in it whose chosen
        translation is absent from the result are handled per ``on_missing``:
        ``"ignore"`` (default; trust the translator's phrasing) or
        ``"append"`` (append ``(chosen)`` so the term is at least spoken --
        audible, but guarantees the concept is named).
        """
        if on_missing not in ("ignore", "append"):
            raise ValueError("on_missing must be 'ignore' or 'append'")
        result = translated_text

        # Longest variant first, across all terms, so phrases win over the
        # single words inside them.
        rewrites = [
            (variant, entry["chosen"])
            for entry in self._entries.values()
            for variant in entry["variants"]
        ]
        for variant, chosen in sorted(rewrites, key=lambda p: -len(p[0])):
            pattern = re.compile(
                r"(?<!\w)" + re.escape(variant) + r"(?!\w)", re.IGNORECASE
            )

            def _replace(match: re.Match[str], chosen: str = chosen) -> str:
                found = match.group(0)
                if found.isupper() and len(found) > 1:
                    return chosen.upper()
                if found[:1].isupper():
                    return chosen[:1].upper() + chosen[1:]
                return chosen

            result = pattern.sub(_replace, result)

        if source_text and on_missing == "append":
            normalised_source = _normalise_term(source_text)
            for key, entry in self._entries.items():
                if key in normalised_source and not re.search(
                    r"(?<!\w)" + re.escape(entry["chosen"]) + r"(?!\w)",
                    result,
                    re.IGNORECASE,
                ):
                    result = f"{result.rstrip()} ({entry['chosen']})"
        return result


# ---------------------------------------------------------------------------
# 3. Adaptive latency controller
# ---------------------------------------------------------------------------

_MODE_RANK = {"turbo": 0, "fast": 1, "quality": 2}  # higher = slower/better


class AdaptiveController:
    """Choose ``turbo`` / ``fast`` / ``quality`` from live measurements.

    Algorithm: an exponentially weighted moving average (alpha = 0.3) of
    measured processing time and of CPU load smooths one-off spikes.  The
    averaged time is scaled by a sentence-length factor
    ``clamp(0.75 + chars/400, 0.75, 1.75)`` -- a 100-character sentence is
    the neutral point -- to predict the cost of the *upcoming* sentence.
    The predicted cost and CPU load are then compared with thresholds:

    * severe pressure (predicted >= 900 ms, or CPU >= 0.88) -> ``turbo``,
      immediately: falling behind a live speaker is the worst failure.
    * high pressure (predicted >= 620 ms, or CPU >= 0.75) -> at most
      ``fast``.
    * comfortable (predicted <= 300 ms, CPU <= 0.50, sentence <= 220 chars)
      -> ``quality`` is allowed.
    * otherwise ``fast``.

    Hysteresis, in two forms, stops mode flapping: the exit thresholds are
    stricter than the entry thresholds (leaving ``turbo`` needs predicted
    <= 560 ms and CPU <= 0.68; staying in ``quality`` tolerates up to
    420 ms / 0.62), and upgrades require ``upgrade_streak`` (default 3)
    consecutive comfortable samples and move one step at a time, while
    downgrades are fast (immediate to ``turbo``, two samples to ``fast``).

    Limits: this is a rule over three numbers, not a scheduler.  CPU load is
    whatever estimate the caller supplies (0..1, or 0..100 as a percent),
    processing time is only as honest as the caller's timing, and the
    thresholds are tuned for sentence-at-a-time speech, not for batch work.
    """

    def __init__(self, initial_mode: str = "fast", upgrade_streak: int = 3) -> None:
        if initial_mode not in _MODE_RANK:
            raise ValueError(f"unknown mode {initial_mode!r}")
        if upgrade_streak < 1:
            raise ValueError("upgrade_streak must be >= 1")
        self._mode = initial_mode
        self._upgrade_streak = upgrade_streak
        self._ema_ms: Optional[float] = None
        self._ema_cpu: Optional[float] = None
        self._pending_upgrade = 0
        self._pending_downgrade = 0
        #: Predicted cost of the most recent sample, for diagnostics.
        self.last_predicted_ms: Optional[float] = None

    @property
    def mode(self) -> str:
        """The mode currently in force."""
        return self._mode

    def reset(self, mode: str = "fast") -> None:
        """Forget all measurements and return to ``mode``."""
        if mode not in _MODE_RANK:
            raise ValueError(f"unknown mode {mode!r}")
        self.__init__(mode, self._upgrade_streak)

    def update(
        self,
        processing_time_ms: float,
        cpu_load: float,
        sentence_chars: int,
        *,
        sentence_length: Optional[int] = None,
    ) -> str:
        """Feed one measurement; return the mode to use next.

        ``cpu_load`` may be a fraction (0..1) or a percent (1..100).
        ``sentence_chars`` is the length of the upcoming sentence;
        ``sentence_length`` is accepted as an alias keyword.
        """
        if sentence_length is not None:
            sentence_chars = sentence_length
        if (
            not math.isfinite(processing_time_ms)
            or not math.isfinite(cpu_load)
            or processing_time_ms < 0
            or cpu_load < 0
            or sentence_chars < 0
        ):
            raise ValueError("measurements must be finite and non-negative")
        cpu = cpu_load / 100.0 if cpu_load > 1.0 else float(cpu_load)
        cpu = min(cpu, 1.0)

        alpha = 0.3
        self._ema_ms = (
            float(processing_time_ms)
            if self._ema_ms is None
            else (1 - alpha) * self._ema_ms + alpha * processing_time_ms
        )
        self._ema_cpu = (
            cpu if self._ema_cpu is None else (1 - alpha) * self._ema_cpu + alpha * cpu
        )
        length_factor = min(1.75, max(0.75, 0.75 + sentence_chars / 400.0))
        predicted = self._ema_ms * length_factor
        self.last_predicted_ms = predicted
        desired = self._desired(predicted, self._ema_cpu, sentence_chars)

        if _MODE_RANK[desired] < _MODE_RANK[self._mode]:  # downgrade: be quick
            self._pending_upgrade = 0
            if desired == "turbo":
                self._mode = "turbo"
                self._pending_downgrade = 0
            else:
                self._pending_downgrade += 1
                if self._pending_downgrade >= 2:
                    self._mode = desired
                    self._pending_downgrade = 0
        elif _MODE_RANK[desired] > _MODE_RANK[self._mode]:  # upgrade: be sure
            self._pending_downgrade = 0
            self._pending_upgrade += 1
            if self._pending_upgrade >= self._upgrade_streak:
                # One step at a time: turbo -> fast -> quality.
                step = _MODE_RANK[self._mode] + 1
                self._mode = next(m for m, r in _MODE_RANK.items() if r == step)
                self._pending_upgrade = 0
        else:
            self._pending_upgrade = 0
            self._pending_downgrade = 0
        return self._mode

    # ``choose`` reads better at some call sites; it is the same operation.
    choose = update

    def _desired(self, predicted_ms: float, cpu: float, sentence_chars: int) -> str:
        if predicted_ms >= 900 or cpu >= 0.88:
            return "turbo"
        if self._mode == "turbo" and not (predicted_ms <= 560 and cpu <= 0.68):
            return "turbo"  # hysteresis: not clearly better yet
        if predicted_ms >= 620 or cpu >= 0.75:
            return "fast"
        if predicted_ms <= 300 and cpu <= 0.50 and sentence_chars <= 220:
            return "quality"
        if self._mode == "quality" and predicted_ms <= 420 and cpu <= 0.62:
            return "quality"  # hysteresis band around the quality threshold
        return "fast"


# ---------------------------------------------------------------------------
# 4. Echo / feedback guard
# ---------------------------------------------------------------------------


def _normalise_for_echo(text: str) -> list[str]:
    """Token list for similarity: case/punctuation/diacritic/digit unified."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _ARABIC_DIACRITICS.sub("", text)
    text = "".join(
        str(_DIGIT_VALUE[c]) if c in _DIGIT_VALUE else c for c in text
    )
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def text_similarity(a: str, b: str) -> float:
    """Similarity of two texts in [0, 1], tolerant of partial echo.

    Algorithm: the maximum of token-set Jaccard similarity, a discounted
    token-containment score (an echo is often only a fragment of what was
    spoken, or the spoken text plus a little room noise), and a character
    sequence ratio (which forgives one mis-recognised word).  Containment is
    discounted when the incoming text is much longer than the reference, so
    a speaker who quotes our output and keeps talking is not treated as a
    pure echo.  Single-token texts only score 1.0 on an exact match.

    Limit: this compares recognised *text*, so it inherits recognition
    errors; two different sentences on the same topic can score moderately,
    which is why :class:`EchoGuard` also demands timing overlap.
    """
    tokens_a, tokens_b = _normalise_for_echo(a), _normalise_for_echo(b)
    if not tokens_a or not tokens_b:
        return 0.0
    if tokens_a == tokens_b:
        return 1.0
    set_a, set_b = set(tokens_a), set(tokens_b)
    if min(len(set_a), len(set_b)) < 2:
        return 0.0
    jaccard = len(set_a & set_b) / len(set_a | set_b)
    containment = len(set_a & set_b) / min(len(set_a), len(set_b))
    length_ratio = max(len(tokens_a), len(tokens_b)) / min(len(tokens_a), len(tokens_b))
    if length_ratio > 1.8:
        containment *= 1.8 / length_ratio
    sequence = SequenceMatcher(None, " ".join(tokens_a), " ".join(tokens_b)).ratio()
    return max(jaccard, 0.92 * containment, sequence)


class EchoGuard:
    """Decide whether an incoming segment is our own TTS leaking back in.

    Algorithm: every spoken translation is remembered with its start and end
    time (:meth:`note_spoken`).  An incoming segment is suppressed only when
    *both* conditions hold: its time interval overlaps the spoken interval
    widened by a small pre-roll (recognition timestamps lag) and an echo
    tail (room reverberation and buffer delay), *and* its recognised text is
    similar enough to what was spoken (:func:`text_similarity` >=
    ``similarity_threshold``).  Timing alone never suppresses -- the other
    party may legitimately talk over our output -- and similarity alone
    never suppresses either, because a speaker repeating a phrase a minute
    later is not an echo.

    Limits: if the caller supplies no timestamps, wall-clock arrival time is
    used, which is approximate.  A very short, common phrase ("yes") spoken
    by the user at the exact moment our identical output plays will be
    suppressed; that ambiguity is inherent to text-plus-timing evidence and
    would need acoustic echo cancellation to resolve properly.
    """

    def __init__(
        self,
        *,
        similarity_threshold: float = 0.72,
        echo_tail_s: float = 1.5,
        pre_roll_s: float = 0.25,
        memory_s: float = 30.0,
        max_entries: int = 20,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [0, 1]")
        self.similarity_threshold = similarity_threshold
        self.echo_tail_s = echo_tail_s
        self.pre_roll_s = pre_roll_s
        self.memory_s = memory_s
        self.max_entries = max_entries
        self._clock = clock
        self._spoken: list[dict] = []

    def note_spoken(
        self,
        text: str,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        *,
        duration_s: Optional[float] = None,
    ) -> None:
        """Remember a translation we are about to speak / have just spoken.

        If neither ``end_time`` nor ``duration_s`` is given, duration is
        estimated at roughly 15 characters per second of speech.
        """
        if not text.strip():
            return
        start = self._clock() if start_time is None else start_time
        if end_time is not None:
            end = end_time
        elif duration_s is not None:
            end = start + duration_s
        else:
            end = start + max(0.4, len(text) / 15.0)
        if end < start:
            raise ValueError("end_time must not precede start_time")
        self._spoken.append({"text": text, "start": start, "end": end})
        self._prune(end)

    def decide(
        self,
        incoming_text: str,
        segment_start: Optional[float] = None,
        segment_end: Optional[float] = None,
    ) -> str:
        """Return ``"suppress"`` for likely echo, else ``"allow"``."""
        return self.explain(incoming_text, segment_start, segment_end)[0]

    def is_echo(
        self,
        incoming_text: str,
        segment_start: Optional[float] = None,
        segment_end: Optional[float] = None,
    ) -> bool:
        """Boolean form of :meth:`decide`."""
        return self.decide(incoming_text, segment_start, segment_end) == "suppress"

    def explain(
        self,
        incoming_text: str,
        segment_start: Optional[float] = None,
        segment_end: Optional[float] = None,
    ) -> tuple[str, float, Optional[str]]:
        """Return ``(decision, best_similarity, matched_spoken_text)``."""
        if not incoming_text.strip():
            return "allow", 0.0, None
        start = self._clock() if segment_start is None else segment_start
        end = start if segment_end is None else segment_end
        if end < start:
            raise ValueError("segment_end must not precede segment_start")
        self._prune(end)

        best_score, best_text = 0.0, None
        for entry in self._spoken:
            window_start = entry["start"] - self.pre_roll_s
            window_end = entry["end"] + self.echo_tail_s
            if end < window_start or start > window_end:
                continue  # no timing overlap: cannot be this echo
            score = text_similarity(incoming_text, entry["text"])
            if score > best_score:
                best_score, best_text = score, entry["text"]
        decision = (
            "suppress" if best_score >= self.similarity_threshold else "allow"
        )
        return decision, best_score, best_text

    def _prune(self, now: float) -> None:
        self._spoken = [
            e for e in self._spoken if e["end"] + self.memory_s >= now
        ][-self.max_entries :]


# ---------------------------------------------------------------------------
# 5. Confidence gate
# ---------------------------------------------------------------------------


def _as_probability(confidence: Optional[float]) -> Optional[float]:
    """Normalise a confidence to [0, 1]; ``None``/NaN stay unknown."""
    if confidence is None:
        return None
    value = float(confidence)
    if math.isnan(value):
        return None
    if 1.0 < value <= 100.0:  # a percent, as some engines report
        value /= 100.0
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be in [0, 1] (or [0, 100] as percent)")
    return value


def needs_retranscription(
    confidence: Optional[float], threshold: float = 0.65
) -> bool:
    """Confidence gate: should this segment be re-transcribed before use?

    Algorithm: a plain threshold comparison, ``confidence < threshold``,
    with two deliberate choices: an *unknown* confidence (``None`` or NaN)
    counts as needing re-transcription, because speaking a guess as fact is
    worse than a short delay; and a confidence given as a percent (65 rather
    than 0.65) is understood, since engines differ.

    Limit: the threshold is only meaningful if the engine's confidence is
    roughly calibrated.  0.65 is a starting point to tune against real
    recordings, not a universal constant.
    """
    limit = _as_probability(threshold)
    if limit is None:
        raise ValueError("threshold must be a number")
    value = _as_probability(confidence)
    return value is None or value < limit


def segment_score(
    confidences: Iterable[Union[float, Mapping[str, float]]],
    weights: Optional[Iterable[float]] = None,
) -> float:
    """Score a segment from per-word/per-chunk confidences, in [0, 1].

    Algorithm: ``0.7 * weighted_mean + 0.3 * minimum``.  The mean reflects
    the segment overall; the minimum term stops one badly recognised word
    (often the technical term that matters most) from being averaged away by
    many easy words.  ``weights`` may carry chunk durations so longer chunks
    count more.  Items may be plain floats or mappings with a
    ``"confidence"`` key, as recognisers commonly emit.  An empty segment
    scores 0.0 -- no evidence is not confidence.

    Limit: the 0.7/0.3 blend is a heuristic; it ranks segments for the gate,
    it does not estimate a true probability of correctness.
    """
    values: list[float] = []
    for item in confidences:
        raw = item["confidence"] if isinstance(item, Mapping) else item
        value = _as_probability(raw)
        values.append(0.0 if value is None else value)
    if not values:
        return 0.0
    if weights is None:
        weight_list = [1.0] * len(values)
    else:
        weight_list = [float(w) for w in weights]
        if len(weight_list) != len(values):
            raise ValueError("weights must match confidences in length")
        if any(w < 0 or not math.isfinite(w) for w in weight_list):
            raise ValueError("weights must be finite and non-negative")
    total = sum(weight_list)
    mean = (
        sum(v * w for v, w in zip(values, weight_list)) / total
        if total > 0
        else sum(values) / len(values)
    )
    return 0.7 * mean + 0.3 * min(values)


#: Alias with the other natural name.
score_segment = segment_score


# ---------------------------------------------------------------------------
# 6. Sentence segmentation for long Arabic speech
# ---------------------------------------------------------------------------

_STRONG_ENDERS = ".؟?!…؛;"
# Conjunctions / discourse markers that can start a speakable Arabic clause.
_CLAUSE_STARTERS = (
    "وبالتالي", "على الرغم من ذلك", "في حين أن", "كما أن", "حيث إن",
    "إذ إن", "بينما", "ولذلك", "لذلك", "وكذلك", "لكن", "ثم", "حيث", "إذ",
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?<=[،,؛;:])\s+"  # after a comma/semicolon/colon
    r"|\s+(?=(?:" + "|".join(map(re.escape, _CLAUSE_STARTERS)) + r")\b)"
    r"|\s+(?=و\s)"  # standalone conjunction "و"
    r"|(?<=[،,])\s*(?=و[؀-ۿ])"  # "، و..." with و attached to the next word
)


def _split_strong(text: str) -> list[str]:
    """Split on sentence-ending punctuation, keeping the punctuation."""
    parts, start = [], 0
    for i, char in enumerate(text):
        if char == "\n":
            if text[start:i].strip():
                parts.append(text[start:i].strip())
            start = i + 1
        elif char in _STRONG_ENDERS:
            if char == ".":
                before = text[i - 1] if i else ""
                after = text[i + 1] if i + 1 < len(text) else ""
                # Decimal point (3.5 / ٣.٥) or a one-letter abbreviation
                # ("د. أحمد") is not a sentence boundary.
                if (before.isdigit() and after.isdigit()) or (
                    before.isalpha()
                    and (i < 2 or text[i - 2].isspace())
                    and after.isspace()
                ):
                    continue
            # Absorb a run of enders ("؟!", "...") into one boundary.
            if i + 1 < len(text) and text[i + 1] in _STRONG_ENDERS:
                continue
            if text[start : i + 1].strip():
                parts.append(text[start : i + 1].strip())
            start = i + 1
    if text[start:].strip():
        parts.append(text[start:].strip())
    return parts


def _pack_clauses(clauses: list[str], max_chars: int) -> list[str]:
    """Greedily pack clauses into speakable chunks of at most ``max_chars``.

    A clause longer than the limit is split at word boundaries (never
    mid-word); a tiny trailing fragment is merged into the previous chunk
    when the overflow is small, because speaking a two-word orphan sounds
    worse than a slightly long clause.
    """
    chunks: list[str] = []
    current = ""
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        while len(clause) > max_chars:  # split an over-long clause by words
            cut = clause.rfind(" ", 0, max_chars + 1)
            if cut <= 0:
                cut = max_chars
            head, clause = clause[:cut].strip(), clause[cut:].strip()
            if current:
                chunks.append(current)
                current = ""
            chunks.append(head)
        if not current:
            current = clause
        elif len(current) + 1 + len(clause) <= max_chars:
            current = f"{current} {clause}"
        elif len(clause) < 12 and len(current) + 1 + len(clause) <= max_chars + 5:
            current = f"{current} {clause}"
        else:
            chunks.append(current)
            current = clause
    if current:
        if (
            chunks
            and len(current) < 12
            and len(chunks[-1]) + 1 + len(current) <= max_chars + 5
        ):
            chunks[-1] = f"{chunks[-1]} {current}"
        else:
            chunks.append(current)
    return chunks


def split_sentences(text: str, max_chars: int = 180) -> list[str]:
    """Split long Arabic speech text into speakable sentences/clauses.

    Algorithm: first split on strong punctuation (``. ؟ ! … ؛ ;`` and
    newlines), keeping the punctuation for text-to-speech prosody and taking
    care not to split a decimal point or a one-letter abbreviation.  Any
    resulting sentence longer than ``max_chars`` is then split into clauses
    at Arabic/Latin commas and colons and before conjunctions (``ثم``,
    ``لكن``, ``بينما``, ``لذلك``, ``وبالتالي``, a standalone ``و``, or
    ``، و…``), and the clauses are greedily packed back into chunks of at
    most ``max_chars`` so the translator and synthesiser get units that are
    neither a whole paragraph (high latency, one error ruins everything)
    nor a fragment (no context, choppy speech).

    Limits: this is punctuation-and-conjunction heuristics, not Arabic
    syntax parsing.  Unpunctuated speech-to-text output with no conjunctions
    falls back to word-boundary splitting at the length limit, and a clause
    boundary can occasionally land in a grammatically awkward place; the
    words themselves are never altered, dropped, or reordered.
    """
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20 to hold a clause")
    if not text or not text.strip():
        return []
    text = re.sub(r"[ \t]+", " ", text.strip())
    sentences: list[str] = []
    for sentence in _split_strong(text):
        if len(sentence) <= max_chars:
            sentences.append(sentence)
        else:
            clauses = _CLAUSE_SPLIT_RE.split(sentence)
            sentences.extend(_pack_clauses(clauses, max_chars))
    return sentences
