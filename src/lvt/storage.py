"""OCJS — Orbit-Closed Joint Storage (2026-12-26, part 2).

Problem: a large multilingual model (NLLB-600M int8, 623 MB) carries a
256,206-token embedding shared (tied) by encoder, decoder and output
projection: 262 MB, 42% of the file, for 200 languages. Mustafa needs
Arabic -> English/French on a 4 GB RAM PC and, beyond that, AI on tiny
devices. The mathematics searched: quantisation (already int8),
low-rank SVD, tensor decomposition, sparse coding, product
quantisation, weight sharing, distillation caches. The measured winner
for this runtime is exact subspace storage:

  A token is kept iff it lies in the ORBIT of our languages:
    (a) script closure — every alphabetic character is Arabic, or in
        the English/French/Greek-science alphabet; a token outside
        this orbit can never be produced by tokenising ar/en/fr text
        and never needs to be generated;
    (b) rank horizon — original vocabulary index < K (vocabulary is
        frequency ordered), OR Arabic-script (all kept: source side),
        OR length <= 2 (subword atoms);
    (c) corpus closure — every token the SentencePiece tokeniser emits
        for our glossaries (651 terms x ar/en/fr) is kept;
    (d) special closure — <s> <pad> </s> <unk> <mask> and the three
        language tokens arb_Arab / eng_Latn / fra_Latn.

  Kept embedding rows (and their per-row int8 scales) are copied
  EXACTLY: on the kept subspace the pruned model is bit-identical to
  the large model — no approximation error at all, unlike SVD/PQ
  which perturb every weight. The decoder softmax shrinks from
  O(256206*d) to O(V'*d) per generated token, so storage AND latency
  fall together. Input tokens outside the orbit (rare words) are
  handled by decomposition fallback: greedy longest-match splitting
  into kept subword atoms (closure is guaranteed because every single
  character of the alphabet is kept), so nothing becomes <unk>.

Honest novelty: vocabulary pruning, tied embeddings and subword
fallback are established ingredients; the orbit-closure selection
(script + rank + corpus + special) with exact-row joint storage and
decomposition fallback, designed and measured for this system, is our
composition. No world-first claim.
"""
import json
import struct
import unicodedata
from pathlib import Path

# English + French + Greek science alphabet (physics symbols matter).
ALPHABET = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "àâäçéèêëîïôöùûüÿæœÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸÆŒñÑßøåØÅ"
    "αβγδεζηθικλμνξπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΠΡΣΤΥΦΧΨΩµ")
SPECIALS = ("<s>", "<pad>", "</s>", "<unk>", "<mask>",
            "arb_Arab", "eng_Latn", "fra_Latn")
EMBEDDING = "decoder/embeddings/weight"
EMBEDDING_SCALE = "decoder/embeddings/weight_scale"


def _is_arabic(ch):
    return unicodedata.name(ch, "").startswith("ARABIC")


def in_orbit(token):
    """Script closure: token can arise from / be needed for ar/en/fr."""
    return all((not ch.isalpha()) or _is_arabic(ch) or ch in ALPHABET
               for ch in token)


def has_arabic(token):
    return any(_is_arabic(ch) for ch in token)


def select_tokens(vocab, rank_horizon=140000, corpus_tokens=()):
    """Indices kept by orbit closure (a)-(d). Order preserved."""
    corpus = set(corpus_tokens)
    keep = []
    for i, tok in enumerate(vocab):
        if tok in SPECIALS or tok in corpus:
            keep.append(i)
        elif in_orbit(tok) and (i < rank_horizon or has_arabic(tok)
                                or len(tok) <= 2):
            keep.append(i)
    return keep


def decompose(token, kept_set):
    """Greedy longest-match split of an out-of-orbit token into kept
    subword atoms. The leading '▁' word marker stays on the first
    piece. Returns [token] if already kept, [] if impossible."""
    if token in kept_set:
        return [token]
    prefix = ""
    body = token
    if body.startswith("▁"):
        prefix, body = "▁", body[1:]
    pieces, i = [], 0
    while i < len(body):
        for j in range(len(body), i, -1):
            cand = (prefix if not pieces else "") + body[i:j]
            if cand in kept_set:
                pieces.append(cand)
                i = j
                break
        else:
            # single character with/without marker, else give up
            cand = (prefix if not pieces else "") + body[i]
            if cand in kept_set:
                pieces.append(cand)
                i += 1
            elif body[i] in kept_set:
                pieces.append(body[i])
                i += 1
            else:
                return []
    return pieces


# ------------------------------------------------------------ CT2 binary
class Variable:
    __slots__ = ("name", "dims", "dtype", "data")

    def __init__(self, name, dims, dtype, data):
        self.name, self.dims, self.dtype, self.data = name, dims, dtype, data


def read_ct2(path):
    """Parse a CTranslate2 model.bin (format v6): header, variables
    (name, rank, dims, dtype code, byte count, raw bytes), aliases."""
    data = Path(path).read_bytes()
    off = 0

    def rd(fmt):
        nonlocal off
        v = struct.unpack_from(fmt, data, off)
        off += struct.calcsize(fmt)
        return v[0]

    version = rd("<I")
    n = rd("<H")
    spec = data[off:off + n - 1].decode()
    off += n
    revision = rd("<I")
    variables = []
    for _ in range(rd("<I")):
        n = rd("<H")
        name = data[off:off + n - 1].decode()
        off += n
        rank = rd("<B")
        dims = [rd("<I") for _ in range(rank)]
        dtype = rd("<B")
        byte_count = rd("<I")
        variables.append(Variable(name, dims, dtype,
                                  data[off:off + byte_count]))
        off += byte_count
    aliases = []
    if off < len(data):
        for _ in range(rd("<I")):
            pair = []
            for _ in range(2):
                n = rd("<H")
                pair.append(data[off:off + n - 1].decode())
                off += n
            aliases.append(tuple(pair))
    return {"version": version, "spec": spec, "revision": revision,
            "variables": variables, "aliases": aliases}


def write_ct2(model, path):
    out = bytearray()
    out += struct.pack("<I", model["version"])
    spec = model["spec"].encode() + b"\x00"
    out += struct.pack("<H", len(spec)) + spec
    out += struct.pack("<I", model["revision"])
    out += struct.pack("<I", len(model["variables"]))
    for v in model["variables"]:
        name = v.name.encode() + b"\x00"
        out += struct.pack("<H", len(name)) + name
        out += struct.pack("<B", len(v.dims))
        for d in v.dims:
            out += struct.pack("<I", d)
        out += struct.pack("<B", v.dtype)
        out += struct.pack("<I", len(v.data)) + v.data
    out += struct.pack("<I", len(model["aliases"]))
    for a, b in model["aliases"]:
        for s in (a, b):
            enc = s.encode() + b"\x00"
            out += struct.pack("<H", len(enc)) + enc
    Path(path).write_bytes(bytes(out))
    return len(out)


def prune_embedding(model, keep_indices):
    """Exact-row joint storage: keep only selected embedding rows and
    their scales. Every other variable is copied bit-identically."""
    keep = list(keep_indices)
    for v in model["variables"]:
        if v.name == EMBEDDING:
            rows, dim = v.dims
            assert len(v.data) == rows * dim  # int8, 1 byte per weight
            v.data = b"".join(v.data[i * dim:(i + 1) * dim] for i in keep)
            v.dims = [len(keep), dim]
        elif v.name == EMBEDDING_SCALE:
            assert len(v.data) == v.dims[0] * 4  # float32 per row
            v.data = b"".join(v.data[i * 4:(i + 1) * 4] for i in keep)
            v.dims = [len(keep)]
    return model


def glossary_corpus_tokens(models_dir, glossaries_dir):
    """Corpus closure: tokens SPM emits for every glossary term."""
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(
        model_file=str(Path(models_dir) / "nllb-600m-int8"
                       / "sentencepiece.bpe.model"))
    tokens = set()
    for path in sorted(Path(glossaries_dir).glob("*.json")):
        terms = json.loads(path.read_text(encoding="utf-8"))["terms"]
        for ar, targets in terms.items():
            for text in [ar, targets.get("en", ""), targets.get("fr", "")]:
                tokens.update(sp.encode(text, out_type=str))
    return tokens
