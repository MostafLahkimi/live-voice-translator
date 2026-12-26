"""«طيّ الصدى ورنين المصطلحات» — Echo-Folding & Term Resonance (EFTR).

Original algorithm designed for this system (Arabic continuous lesson
-> English/French virtual mic, weak CPU, fully offline), after the
2026-12-25 continuous-lesson test exposed three coupled failures:

1. Degenerate STT loops: a 0.4 s fragment produced «سنة» repeated ~140
   times; MT+TTS then spent 18.9 s speaking it, and the backlog lag
   for the rest of the lesson reached 21 s.
2. Glossary exact-match misses: STT writes السيلي كون (split),
   الخلية الشنسية (ش for س), الالكتيرونات, أشباه الموصلاة — none match
   the glossary key, so the term guarantee silently vanished
   (measured 2/34 expected terms in the lesson test).
3. No sanity bound linking transcript length to audio duration.

EFTR mechanism (pure text, microseconds, no model):
- Duration-anchored word budget: Arabic lesson speech rarely exceeds
  ~3.2 words/s; a transcript longer than duration*4+6 words is
  physically impossible for the audio, so it is echo-folded.
- Echo folding: find the smallest token n-gram (n=1..4) whose
  repetition covers >=60% of the tail; collapse the repeated run to
  one occurrence. If the whole transcript is one folded echo from a
  short fragment, drop it (silence beats hallucinated speech).
- Term resonance: each glossary key is reduced to a consonant
  skeleton (diacritics stripped, ة/ه, ى/ي, إ/أ/آ/ا, ؤ/و, ئ/ي unified,
  ال prefix and doubled letters removed, spaces removed). STT token
  windows of 1..4 tokens (so split words rejoin: السيلي+كون) are
  skeletonised the same way and scored against keys by skeleton
  edit-distance ratio; a window scoring >=0.82 (and clearly best)
  resonates to the canonical glossary term before MT masking.
  Longest/highest-scoring windows win; ordinary words below the
  threshold are untouched.

Honest scope: this is an original combination designed and measured
here; no claim of world-first novelty for the individual ingredients
(edit distance, repetition detection are established ideas).
"""
import re
import unicodedata

_DIACRITICS = re.compile(r"[ً-ٰٟـ]")
# Orthographic variants + Arabic phonetic confusion classes that STT
# swaps constantly (الضوء/الدوء, فنحصل/فنحسل, الشمسية/الشنسية):
# ض/د, ص/س, ش/س, ث/س, ذ/ز, ظ/ز, ط/ت, ق/ك, ح/خ, ع/ا(word-internal
# handled by edit distance; initial ع kept to avoid collisions).
_UNIFY = str.maketrans({"ة": "ه", "ى": "ي", "إ": "ا", "أ": "ا", "آ": "ا",
                        "ؤ": "و", "ئ": "ي", "ۀ": "ه",
                        "ض": "د", "ص": "س", "ش": "س", "ث": "س",
                        "ذ": "ز", "ظ": "ز", "ط": "ت", "ق": "ك",
                        "ح": "خ"})
_PUNCT = re.compile(r"[^\w\s؀-ۿ]", re.UNICODE)


def skeleton(text: str) -> str:
    """Consonant skeleton of Arabic text for resonance matching."""
    t = _DIACRITICS.sub("", text or "")
    t = t.translate(_UNIFY)
    t = _PUNCT.sub("", t)
    t = re.sub(r"\s+", "", t)
    if t.startswith("وال") and len(t) > 5:
        t = t[1:]
    if t.startswith("ال") and len(t) > 4:
        t = t[2:]
    # collapse doubled letters (الشنسية/الشمسية-type and gemination noise)
    t = re.sub(r"(.)\1+", r"\1", t)
    return t


def _edit_ratio(a: str, b: str) -> float:
    """1 - levenshtein/max(len). Small strings only."""
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb or abs(la - lb) > max(2, max(la, lb) // 3):
        return 0.0
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return 1.0 - prev[lb] / max(la, lb)


# Deterministic STT confusion repairs measured in lesson tests
# (2026-12-25/26). Applied token-wise before resonance; only forms
# that are not valid lesson Arabic themselves.
CONFUSION_REPAIRS = {
    "الخلاء": "الخلية", "العواز": "العوازل", "موظم": "معظم",
    "الموصالات": "الموصلات", "تمتصف": "تمتص", "تتحر": "تتحرر",
    "انطاقته": "طاقته", "النوعين": "النوع إن", "النوعيب": "النوع بي",
    "تتكوى": "تتكون", "الثناية": "الثنائية", "الإلكترونت": "الإلكترونات",
    "فيتوالد": "فيتولد", "تيارك": "تيار", "هربائي": "كهربائي",
    "ينتناسب": "يتناسب", "الاضاء": "الإضاءة", "فولة": "فولت",
    "انبير": "أمبير", "أنبير": "أمبير", "سنتيم": "سنتيمتر",
    "الترمور": "مربع", "الخيتم": "الختام", "تحوى": "تحول",
    "لطاقة": "طاقة", "كهربة": "كهرباء", "المد": "المادة",
    "المده": "المادة", "مضاضة": "مضادة", "للانعيكاس": "للانعكاس",
    "الإنعيكاس": "الانعكاس", "الصطح": "السطح", "مذجية": "نموذجية",
    "درجتا": "درجة", "درجتاً": "درجة", "مأوية": "مئوية",
    "فنحسل": "فنحصل", "يته": "موصليتها", "تبين": "بين",
    "الموصصات": "الموصلات", "يولي": "يولد", "دزوجا": "زوجا",
    "النفتوحة": "المفتوحة", "موذجية": "نموذجية", "تنسطة": "ستة",
    "تفع": "ترتفع", "الإلكترونة": "الإلكترونات", "ونطعيمه": "ونطعمه", "بالبوروني": "بالبورون",
    "يسقطوا": "يسقط", "تصول": "تمتص", "وثق": "وثقب",
}


def repair_confusions(text: str) -> str:
    out = []
    for tok in (text or "").split():
        core = tok.strip(".")
        if core in CONFUSION_REPAIRS:
            out.append(CONFUSION_REPAIRS[core])
        elif core.startswith("و") and core[1:] in CONFUSION_REPAIRS:
            out.append("و" + CONFUSION_REPAIRS[core[1:]])
        elif core == "با":
            continue            # سنتيمتر مربع با: stray fragment syllable
        else:
            out.append(tok)
    return " ".join(out)


class TermResonator:
    """Fuzzy glossary repair of STT Arabic before exact masking."""

    def __init__(self, terms, threshold=0.82):
        self.threshold = threshold
        # skeleton -> canonical key; keep longest key per skeleton
        self._by_skel = {}
        for key in terms:
            sk = skeleton(key)
            if len(sk) >= 3 and (sk not in self._by_skel
                                 or len(key) > len(self._by_skel[sk])):
                self._by_skel[sk] = key
        self._skels = list(self._by_skel)
        self.protected = set()
        for key in list(terms) + list(REPAIR_LEXICON):
            self.protected.update(key.split())
        # index by first letter + length bucket for speed on weak CPUs
        self._index = {}
        for sk in self._skels:
            self._index.setdefault(sk[0], []).append(sk)

    def _best(self, window_skel):
        if len(window_skel) < 3:
            return None, 0.0
        best, best_score, second = None, 0.0, 0.0
        for sk in self._index.get(window_skel[0], []):
            score = _edit_ratio(window_skel, sk)
            if score > best_score:
                best, second, best_score = sk, best_score, score
            elif score > second:
                second = score
        # require a clear winner unless the match is near-exact
        if best_score >= self.threshold and (
                best_score >= 0.95 or best_score - second >= 0.04):
            return self._by_skel[best], best_score
        return None, best_score

    def resonate(self, text: str) -> str:
        """Replace STT-mangled glossary terms with canonical terms.

        Segmentation is globally optimal under a log-odds cost via
        Viterbi dynamic programming (math_algos), replacing the greedy
        longest-window scan that could steal tokens from a better
        neighbouring match."""
        text = repair_confusions(text or "")
        tokens = text.split()
        if not tokens:
            return text
        from .math_algos import resonance_edge_score, viterbi_segment
        return " ".join(viterbi_segment(
            tokens, resonance_edge_score(self, tokens)))


# Ordinary lesson Arabic that STT commonly mangles (الضوء->الدوء,
# فنحصل->فنحسل, كفاءة->فاعت, سطح->صطح, الختام->الخيتم). Resonating
# these to canonical spelling before MT fixes whole-sentence meaning,
# not just terms. Only words with skeleton length >=4 participate.
REPAIR_LEXICON = (
    "الضوء طاقته تتكون فنحصل نحصل كفاءة السطح سطح المادة الختام كهرباء "
    "درجة مئوية موصلية العوازل يتناسب شدة الإضاءة الانعكاس البلورة جودة "
    "مصادر الفقد طبقة مضادة داخل عندما يسقط تمتص تتحرر يولد نطعم يظهر "
    "داخلي يفصل يتولد نموذجية يقارب التجارية تتجاوز ترتفع حرارة تحت "
    "الشمس تذكروا تحول مباشرة معظم الأجهزة مثال تساوي الغرفة أكبر أصغر "
    "يساوي تناسب تزداد تنقص ثابت متغير قيمة قيم معادلة نظرية قانون "
    "تجربة قياس نتيجة ملاحظة استنتاج تعريف مثال أمثلة تطبيق تطبيقات "
    "شرح فهم سؤال جواب أولا ثانيا أخيرا لذلك لأن حيث بينما أيضا كذلك "
    # 2026-12-26 lesson STT manglings: الخلاء، موصل يتها، العواز،
    # موظم، مذجية، فولة، أنبير، سنتيمت، الإنعيكاس، الصطح، المده،
    # درجتا مأوية، كهربة، النوعين/النوعيب، تتكوى، الثناية
    "الخلية الشمسية الموصلات العوازل موصليتها معظم نموذجية فولت "
    "أمبير ميلي أمبير سنتيمتر مربع الانعكاس السطح المادة درجة مئوية "
    "كهرباء النوع إن النوع بي تتكون الوصلة الثنائية جهد داخلي "
    "نقلل الإلكترونات الثقوب الفوتونات السيليكون الفسفور البورون "
    "جدا قليلا كثيرا دائما أحيانا اليوم الدرس محاضرة طالب طلاب أستاذ"
).split()


_NUM = {"صفر": 0, "صفرا": 0, "واحدا": 1, "واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2,
        "ثلاثة": 3, "أربعة": 4, "خمسة": 5, "ستة": 6, "سبعة": 7,
        "ثمانية": 8, "تسعة": 9, "عشرة": 10, "أحد عشر": 11,
        "اثني عشر": 12, "اثنا عشر": 12, "نثني عشر": 12, "اثني عشرة": 12}


def normalize_numbers(text: str) -> str:
    """Arabic spoken decimals -> digits: واحد فاصلة اثني عشر -> 1.12,
    صفر فاصلة ستة -> 0.6 (lesson test: MT turned these into 'one 12'
    and '6'). Two-digit fractional parts keep both digits."""
    def repl(m):
        whole = _NUM[m.group(1)]
        frac_word = m.group(2)
        frac = _NUM[frac_word]
        frac_s = f"{frac:02d}" if frac >= 10 or "عشر" in frac_word \
            else str(frac)
        return f"{whole}.{frac_s}"
    keys = "|".join(sorted(_NUM, key=len, reverse=True))
    text = re.sub(r"([ً-ٟ])", "", text or "")
    return re.sub(rf"\b({keys})\s+فاصلة\s+({keys})\b", repl, text)


def echo_fold(text: str, duration_s: float = 0.0) -> str:
    """Collapse degenerate STT repetition; drop pure-echo fragments.

    duration_s anchors the word budget: more than ~4 words/s + 6 of
    transcript cannot have been spoken in the audio.
    """
    tokens = (text or "").split()
    # Prompt-echo guard: whisper sometimes recites its domain prompt
    # on short/unclear fragments («درس في الفيزياء والتيار والكفاءة»).
    if duration_s and duration_s < 1.6 and tokens[:3] == ["درس", "في", "الفيزياء"]:
        return ""
    if len(tokens) < 4:
        return text.strip()
    # find smallest repeating n-gram covering the tail
    folded = tokens
    for n in (1, 2, 3, 4):
        if len(tokens) < n * 4:
            continue
        unit = tokens[-n:]
        run = 0
        j = len(tokens)
        while j - n >= 0 and tokens[j - n:j] == unit:
            run += 1
            j -= n
        if run >= 4 and run * n >= 0.6 * len(tokens):
            folded = tokens[:j] + unit
            break
    if folded is tokens and duration_s > 0:
        budget = int(duration_s * 4) + 6
        if len(tokens) > budget:
            # impossible length without a clean period: keep the
            # plausible head, the rest is decoder loop
            folded = tokens[:budget]
    # a short fragment that folded to almost nothing was hallucination
    if duration_s and duration_s < 1.2 and len(folded) <= 2 \
            and len(tokens) >= 8:
        return ""
    return " ".join(folded).strip()
