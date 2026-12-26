"""ذاكرة اللغتين المشتركة — Twin-Key Joint Bilingual Memory (TK-JBM).

Original algorithm designed for this system (Arabic continuous lesson
-> English/French virtual microphone, 4 GB RAM PC, fully offline),
2026-12-26, after measurement showed the <=1 s first-audio barrier
cannot be crossed by faster models alone on a weak CPU: Whisper STT
cost is nearly constant per call (~1.1 s tiny / ~1.7-2.1 s base on
the shared VM, almost independent of audio length, encoder-bound),
so end-of-sentence processing serially summed STT+MT+TTS-first
= ~3.2 s mean first-audio in fast mode. The only remaining lever is
*when* the work happens: move it inside the speaking time.

TK-JBM mechanism — store both languages together, once, jointly:
1. **One joint record per meaning**: Arabic skeleton key + Arabic
   text + target text + pre-synthesised target audio live in a
   single record. Target payloads are *interned*: many Arabic
   variants (STT spellings of the same phrase) point at one shared
   target text/audio payload instead of duplicating it.
2. **Twin keys**: every record is indexed from both sides — Arabic
   phonetic skeleton (EFTR, lesson_wave.skeleton) for source lookup
   and a target-token key for reverse/consistency lookup — plus a
   64-dim int8 *joint embedding* (hashed word/char n-grams of BOTH
   languages summed and quantised) for fuzzy retrieval by integer
   dot product. No float model, no extra RAM-hungry index.
3. **Front-coded storage**: sorted skeleton keys share prefixes
   (الخلية الشمسية / الخلية الشمسية تحول...), stored once as
   (shared_len, suffix) varint pairs; payload table separate.
   Serialised form is mmap-friendly; measured bytes/entry are far
   below naive per-language JSON (see stats()).
4. **Byte-budget LRU**: hard cap (default 32 MB) so a 4 GB PC never
   grows unbounded; glossary preload (651 pairs, text-only) is
   pinned, session audio evicts least-recently-used first.
5. **Stable-prefix commit (the latency half)**: while he is still
   speaking, a partial transcript's words far from the truncation
   point are already stable. commit_horizon() locks all but the
   last `margin` words (margin = truncation uncertainty), the head
   is translated + synthesised *during speech* and stored as a
   joint record. At sentence end the head audio is emitted
   immediately (first-audio ~0 after end) while final STT + tail
   MT/TTS run underneath the head's spoken duration. Lindley:
   audible gap = max(0, tail_ready - head_spoken_end); with head
   spoken ~3-4 s and tail service ~2.5 s on the VM, gap -> 0.
   First-audio-after-end = max(0, head_ready - speech_end), and
   head_ready < speech_end whenever partial service fits inside
   the remaining speaking time (queueing: rho_partial < 1).

Honest scope: ingredients (front-coding, interning, hashed
embeddings, prefix commit / local agreement in simultaneous
translation) are established ideas; the joint bilingual record
design, twin-key indexing, commit horizon and their combination
for this offline weak-PC system are designed and measured here.
No claim of world-first novelty.
"""
import hashlib
import math
import struct
import time
from collections import OrderedDict

from .lesson_wave import skeleton

EMB_DIM = 64
_MAGIC = b"TKJBM1\n"


def _ngrams(text):
    toks = (text or "").lower().split()
    grams = list(toks)
    grams += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
    grams += [t[i:i + 3] for t in toks for i in range(max(0, len(t) - 2))]
    return grams


def joint_embedding(arabic: str, target: str) -> bytes:
    """64-dim int8 embedding of BOTH languages together.

    Hashed n-grams of Arabic skeleton + target text are summed into
    one vector (the two languages share one representation, hence
    'joint'), L2-normalised and quantised to int8. Cosine similarity
    is then an integer dot product — microseconds on a weak CPU,
    64 bytes per record."""
    vec = [0.0] * EMB_DIM
    for gram in _ngrams(skeleton(arabic)) + _ngrams(target):
        h = hashlib.md5(gram.encode("utf-8")).digest()
        idx = h[0] % EMB_DIM
        vec[idx] += 1.0 if h[1] & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return bytes(struct.pack("64b", *[max(-127, min(127, int(127 * v / norm)))
                                      for v in vec]))


def _cosine_int8(a: bytes, b: bytes) -> float:
    va = struct.unpack("64b", a)
    vb = struct.unpack("64b", b)
    dot = sum(x * y for x, y in zip(va, vb))
    return dot / (127.0 * 127.0)


def commit_horizon(partial_arabic: str, margin_words: int = 2,
                   min_words: int = 3) -> str:
    """Stable head of a partial transcript.

    Words near the truncation point may still change when more audio
    arrives (measured: partials end mid-word, e.g. «الإلكترو»);
    words `margin_words` before the end are stable in practice.
    Returns the committable Arabic head, or '' if too short."""
    toks = (partial_arabic or "").strip().rstrip(".").split()
    if len(toks) - margin_words < min_words:
        return ""
    return " ".join(toks[:len(toks) - margin_words])


def common_prefix_words(a: str, b: str) -> str:
    """Longest common word prefix (local-agreement witness)."""
    out = []
    for x, y in zip((a or "").split(), (b or "").split()):
        if skeleton(x) != skeleton(y):
            break
        out.append(x)
    return " ".join(out)


class _Payload:
    __slots__ = ("target", "pcm", "rate", "refs")

    def __init__(self, target, pcm=b"", rate=0):
        self.target = target
        self.pcm = pcm or b""
        self.rate = rate
        self.refs = 0

    @property
    def nbytes(self):
        return len(self.target.encode("utf-8")) + len(self.pcm) + 16


class JointBilingualMemory:
    """Both languages stored together: one record per meaning,
    twin-key indexed, byte-budgeted for a 4 GB PC."""

    def __init__(self, max_bytes=32 * 1024 * 1024):
        self.max_bytes = max_bytes
        self._records = OrderedDict()   # skeleton_key -> record dict
        self._payloads = {}             # payload_id -> _Payload (interned)
        self._target_index = {}         # target token key -> skeleton_key
        self._bytes = 0
        self.hits = 0
        self.misses = 0
        self.fuzzy_hits = 0
        self.evictions = 0

    # ------------------------------------------------------------ insert
    def put(self, arabic, target, pcm=b"", rate=0, pinned=False):
        """Store an Arabic<->target pair (audio optional) jointly.
        Returns skeleton key. Same target payload is interned once."""
        if not arabic or not target:
            return None
        key = skeleton(arabic)
        if not key:
            return None
        old = self._records.pop(key, None)
        if old is not None:
            self._bytes -= len(key.encode("utf-8"))
            self._release(old)
        pid = hashlib.md5(
            (target + "|" + str(rate)).encode("utf-8")).hexdigest()[:16]
        payload = self._payloads.get(pid)
        if payload is None:
            payload = _Payload(target, pcm, rate)
            self._payloads[pid] = payload
            self._bytes += payload.nbytes
        elif pcm and not payload.pcm:
            payload.pcm, payload.rate = pcm, rate
            self._bytes += len(pcm)
        rec = {"arabic": arabic, "pid": pid, "pinned": pinned,
               "emb": joint_embedding(arabic, target),
               "used": time.time(), "count": 0}
        payload.refs += 1
        self._records[key] = rec
        self._records.move_to_end(key)
        self._bytes += len(key.encode("utf-8")) + \
            len(arabic.encode("utf-8")) + EMB_DIM + 32
        for tok in target.lower().split():
            self._target_index.setdefault(tok.strip(".,!?"), key)
        self._evict()
        return key

    def _release(self, rec):
        payload = self._payloads.get(rec["pid"])
        if payload is not None:
            payload.refs -= 1
            if payload.refs <= 0:
                self._bytes -= payload.nbytes
                del self._payloads[rec["pid"]]
        self._bytes -= len(rec["arabic"].encode("utf-8")) + EMB_DIM + 32

    def _evict(self):
        while self._bytes > self.max_bytes and self._records:
            for key, rec in list(self._records.items()):
                if not rec["pinned"]:
                    del self._records[key]
                    self._bytes -= len(key.encode("utf-8"))
                    self._release(rec)
                    self.evictions += 1
                    break
            else:
                break        # everything pinned; cap is best-effort

    # ------------------------------------------------------------ lookup
    def _view(self, key, rec):
        payload = self._payloads[rec["pid"]]
        return {"arabic": rec["arabic"], "target": payload.target,
                "pcm": payload.pcm, "rate": payload.rate, "key": key}

    def get(self, arabic):
        """Exact skeleton lookup (STT spelling variants collide)."""
        key = skeleton(arabic or "")
        rec = self._records.get(key)
        if rec is None:
            self.misses += 1
            return None
        rec["used"] = time.time()
        rec["count"] += 1
        self._records.move_to_end(key)
        self.hits += 1
        return self._view(key, rec)

    def get_fuzzy(self, arabic, threshold=0.86):
        """Fuzzy joint-embedding lookup for near-duplicate phrases.
        Exact first; embedding cosine + skeleton-length gate after.
        Threshold is high: a wrong reuse speaks wrong words, which
        costs more than the MT it saves."""
        hit = self.get(arabic)
        if hit:
            return hit
        key = skeleton(arabic or "")
        if len(key) < 8:
            return None
        probe = joint_embedding(arabic, "")
        best, best_score = None, 0.0
        for k, rec in self._records.items():
            if abs(len(k) - len(key)) > max(3, len(key) // 4):
                continue
            score = _cosine_int8(probe, rec["emb"])
            if score > best_score:
                best, best_score = (k, rec), score
        if best and best_score >= threshold:
            self.fuzzy_hits += 1
            self.hits += 1
            return self._view(*best)
        return None

    def get_by_target(self, target_word):
        """Twin key, reverse direction: target token -> joint record."""
        key = self._target_index.get((target_word or "").lower())
        rec = self._records.get(key) if key else None
        return self._view(key, rec) if rec else None

    def prefix_match(self, arabic_prefix):
        """Longest stored Arabic phrase that is a skeleton-prefix of
        the input (or vice versa): the committed-head witness."""
        key = skeleton(arabic_prefix or "")
        best = None
        for k, rec in self._records.items():
            if key.startswith(k) or k.startswith(key):
                if best is None or len(k) > len(best[0]):
                    best = (k, rec)
        return self._view(*best) if best else None

    # ------------------------------------------------------------ preload
    def preload_glossary(self, target_lang="en", terms=None):
        """Pin all glossary pairs (both languages, text-only).
        Returns count; bytes are in stats()."""
        if terms is None:
            from .glossary import load_glossaries
            terms = load_glossaries()
        n = 0
        for ar, entry in terms.items():
            tgt = entry.get(target_lang)
            if tgt:
                self.put(ar, tgt, pinned=True)
                n += 1
        return n

    # ------------------------------------------------------------ storage
    def serialize(self) -> bytes:
        """Front-coded binary form: sorted skeleton keys share
        prefixes; payloads stored once. mmap-friendly layout:
        header | payload table | front-coded key table."""
        out = bytearray(_MAGIC)
        payloads = list(self._payloads.items())
        out += struct.pack("<I", len(payloads))
        pid_index = {}
        for i, (pid, p) in enumerate(payloads):
            pid_index[pid] = i
            tb = p.target.encode("utf-8")
            out += struct.pack("<HI", len(tb), len(p.pcm))
            out += struct.pack("<I", p.rate)
            out += tb + p.pcm
        keys = sorted(self._records)
        out += struct.pack("<I", len(keys))
        prev = b""
        for key in keys:
            rec = self._records[key]
            kb = key.encode("utf-8")
            shared = 0
            for a, b in zip(prev, kb):
                if a != b:
                    break
                shared += 1
            suffix = kb[shared:]
            ab = rec["arabic"].encode("utf-8")
            out += struct.pack("<HHHI", shared, len(suffix), len(ab),
                               pid_index[rec["pid"]])
            out += suffix + ab   # embedding recomputed on load, not stored
            prev = kb
        return bytes(out)

    @classmethod
    def deserialize(cls, data: bytes, max_bytes=32 * 1024 * 1024):
        if not data.startswith(_MAGIC):
            raise ValueError("not a TK-JBM blob")
        mem = cls(max_bytes=max_bytes)
        off = len(_MAGIC)
        (n_pay,) = struct.unpack_from("<I", data, off); off += 4
        payloads = []
        for _ in range(n_pay):
            tlen, plen = struct.unpack_from("<HI", data, off); off += 6
            (rate,) = struct.unpack_from("<I", data, off); off += 4
            target = data[off:off + tlen].decode("utf-8"); off += tlen
            pcm = data[off:off + plen]; off += plen
            payloads.append((target, pcm, rate))
        (n_keys,) = struct.unpack_from("<I", data, off); off += 4
        prev = b""
        for _ in range(n_keys):
            shared, slen, alen, pidx = struct.unpack_from(
                "<HHHI", data, off); off += 10
            suffix = data[off:off + slen]; off += slen
            arabic = data[off:off + alen].decode("utf-8"); off += alen
            # embedding recomputed by put() below, not stored
            kb = prev[:shared] + suffix
            prev = kb
            target, pcm, rate = payloads[pidx]
            mem.put(arabic, target, pcm, rate)
        return mem

    def stats(self):
        blob = self.serialize()
        naive = sum(len(r["arabic"].encode("utf-8")) +
                    len(self._payloads[r["pid"]].target.encode("utf-8")) +
                    len(self._payloads[r["pid"]].pcm) + 64
                    for r in self._records.values())
        return {"entries": len(self._records),
                "payloads_interned": len(self._payloads),
                "ram_bytes_est": self._bytes,
                "serialized_bytes": len(blob),
                "naive_bytes_est": naive,
                "compression_ratio": round(len(blob) / naive, 3)
                if naive else None,
                "hits": self.hits, "misses": self.misses,
                "fuzzy_hits": self.fuzzy_hits,
                "evictions": self.evictions}


def _token_edit(a, b):
    """Levenshtein over skeleton tokens."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (x != y)))
        prev = cur
    return prev[len(b)]


def align_tail(head_arabic: str, final_arabic: str):
    """Tail of the final transcript after the committed head.

    Head (partial STT) and final (full STT) disagree on individual
    words, so a naive common-prefix tail re-speaks most of the
    sentence (measured: spoken 163 s vs 115 s baseline). Instead
    choose the split point k minimising skeleton-token edit
    distance between head and final[:k] (k near head length):
    positional alignment, never wholesale repetition.
    Returns (tail_text, agreement_ratio)."""
    head = [skeleton(t) for t in (head_arabic or "").split()]
    final = (final_arabic or "").split()
    if not head or not final:
        return final_arabic or "", 0.0
    best_k, best_d = min(len(head), len(final)), 10 ** 9
    for k in range(max(1, len(head) - 2),
                   min(len(final), len(head) + 3) + 1):
        d = _token_edit(head, [skeleton(t) for t in final[:k]])
        if d < best_d:
            best_k, best_d = k, d
    ratio = 1.0 - best_d / max(len(head), best_k)
    return " ".join(final[best_k:]), round(ratio, 3)
