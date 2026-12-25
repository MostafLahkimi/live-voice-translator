"""Light English/French post-editing of MT output.

Argos/NLLB output on mangled STT input often breaks subject-verb
agreement ("photons is arrived", "electrons is free"). A small,
conservative rule set fixes the most audible errors without touching
meaning. Rules only fire on known plural subjects / clear patterns.
"""
import re

_PLURAL_SUBJECTS = (
    "photons|electrons|holes|semiconductors|materials|devices|cells|"
    "atoms|molecules|particles|waves|fields|charges|carriers|ions|"
    "protons|neutrons|results|values|equations|systems|layers|"
    "they|we|these|those|students|people|terms|sources|losses")
_SINGULAR_SUBJECTS = (
    "photon|electron|hole|semiconductor|material|device|cell|atom|"
    "molecule|particle|wave|field|charge|carrier|ion|proton|neutron|"
    "result|value|equation|system|layer|it|he|she|this|that|"
    "voltage|current|temperature|efficiency|energy|light|silicon|"
    "temperature|power|resistance|capacitance|frequency")

_RULES_EN = [
    # plural subject + is/has/was -> are/have/were
    (re.compile(rf"\b({_PLURAL_SUBJECTS})\s+is\b", re.I), r"\1 are"),
    (re.compile(rf"\b({_PLURAL_SUBJECTS})\s+has\b", re.I), r"\1 have"),
    (re.compile(rf"\b({_PLURAL_SUBJECTS})\s+was\b", re.I), r"\1 were"),
    # singular subject + are/have -> is/has
    (re.compile(rf"\b({_SINGULAR_SUBJECTS})\s+are\b", re.I), r"\1 is"),
    (re.compile(rf"\b({_SINGULAR_SUBJECTS})\s+have\b", re.I), r"\1 has"),
    # "is arrived / is free" style participle errors after plural handled
    # above; singular: "is arrive" -> "arrives" too risky, skip.
    # double spaces / space before punctuation
    (re.compile(r"\s+([.,;:!?])"), r"\1"),
    (re.compile(r"\s{2,}"), " "),
]


def postedit(text, lang="en"):
    if not text:
        return text
    out = text.strip()
    if lang == "en":
        for rx, repl in _RULES_EN:
            out = rx.sub(repl, out)
        # capitalise first letter
        if out and out[0].islower():
            out = out[0].upper() + out[1:]
        if out and out[-1] not in ".!?":
            out += "."
    elif lang == "fr":
        out = re.sub(r"\s{2,}", " ", out)
        if out and out[0].islower():
            out = out[0].upper() + out[1:]
    return out
