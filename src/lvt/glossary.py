"""Glossary-aware constrained translation correction.

Original algorithm (project innovation): before MT, known Arabic
technical terms are masked with placeholders; after MT, placeholders
are restored as the exact glossary translation. This stops classic
errors such as الإلكترونيات -> "e-mail" and guarantees terminology
consistency across a session. Longest terms match first so multi-word
terms win over their parts. User-editable: glossaries/*.json, format
{"terms": {"<arabic>": {"en": "...", "fr": "..."}}}.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GLOSSARY_DIR = ROOT / "glossaries"
_PLACEHOLDER = "Qterm{}"  # survives Argos MT intact (measured)
_RESTORE_RE = re.compile(r"Qterm\s*(\d+)", re.IGNORECASE)


def load_glossaries(directory=GLOSSARY_DIR):
    """Merge all glossaries/*.json into {arabic: {lang: translation}}."""
    terms = {}
    directory = Path(directory)
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for ar, entry in data.get("terms", {}).items():
                if isinstance(entry, dict):
                    terms.setdefault(ar.strip(), {}).update(entry)
    return terms


class GlossaryTranslator:
    """Wrap an MT engine with glossary masking + number protection."""

    def __init__(self, mt, target_lang="en", terms=None,
                 mask_style="placeholder"):
        self.mt = mt
        self.target_lang = target_lang
        # placeholder: QtermN (Argos). inline: substitute the exact
        # target term into the Arabic sentence (code-switching) —
        # measured 2026-12-25: NLLB copies it and keeps grammar,
        # while QtermN placeholders break its syntax.
        self.mask_style = mask_style
        self.terms = terms if terms is not None else load_glossaries()
        # Longest first; only terms with a translation for this target.
        self._keys = sorted(
            (k for k, v in self.terms.items() if v.get(target_lang)),
            key=len, reverse=True)
        self.session_terms = {}   # terminology consistency memory
        # EFTR term resonance: repair STT-mangled terms (السيلي كون,
        # الخلية الشنسية) to canonical keys before exact masking.
        from .lesson_wave import REPAIR_LEXICON, TermResonator
        self._resonator = TermResonator(list(self._keys) + REPAIR_LEXICON)

    def mask(self, text):
        found = []
        masked = text
        for key in self._keys:
            if key in masked:
                translation = self.terms[key][self.target_lang]
                if self.mask_style == "inline":
                    masked = masked.replace(key, f" {translation} ")
                else:
                    placeholder = _PLACEHOLDER.format(len(found))
                    masked = masked.replace(key, f" {placeholder} ")
                found.append((key, translation))
                self.session_terms[key] = translation
        return re.sub(r"\s+", " ", masked).strip(), found

    def restore(self, text, found):
        def repl(m):
            idx = m.group(1)
            i = int(idx)
            return found[i][1] if i < len(found) else m.group(0)
        out = _RESTORE_RE.sub(repl, text)
        # If MT dropped a placeholder entirely, append the term so the
        # technical word is never silently lost. Inline style: NLLB
        # may inflect the term (électrique/électricité), appending
        # would duplicate it — only append in placeholder style.
        if self.mask_style == "placeholder":
            for key, translation in found:
                if translation.lower() not in out.lower():
                    out = f"{out} ({translation})".strip()
        return re.sub(r"\s+", " ", out).strip()

    def translate(self, text):
        if not text.strip():
            return ""
        if len(text) > 240:
            # Long continuous explanation: MT models degrade on
            # paragraph-length input; translate clause by clause
            # (algorithms.split_sentences) and rejoin.
            from .algorithms import split_sentences
            parts = split_sentences(text, max_chars=200)
            if len(parts) > 1:
                return " ".join(self.translate(part) for part in parts)
        from .lesson_wave import normalize_numbers
        text = self._resonator.resonate(normalize_numbers(text))
        masked, found = self.mask(text)
        try:
            from .algorithms import protect, restore as restore_numbers
            masked, placeholders = protect(masked)
            # ⟦n⟧ placeholders are mangled by Argos MT (measured);
            # QnumN survives intact, convert before/after MT.
            masked = re.sub(r"⟦(\d+)⟧", r"Qnum\1", masked)
        except Exception:
            placeholders = None
        out = self.mt.translate(masked)
        if placeholders:
            out = re.sub(r"Qnum\s*(\d+)", r"⟦\1⟧", out, flags=re.IGNORECASE)
            out = restore_numbers(out, placeholders)
        out = self.restore(out, found) if found else out
        from .postedit import postedit
        return postedit(out, self.target_lang)
