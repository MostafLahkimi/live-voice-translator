"""QMS — Quantum-inspired Matrix-product Storage (2026-12-26, part 3).

Mustafa's idea: think the quantum-mechanics way — build an algorithm
that makes quantum-style computation possible on ordinary computers.
The honest classical shadow of quantum mechanics is the tensor
network: a quantum state of many qubits is stored exactly as a matrix
product state (MPS) when its entanglement is limited, with bond
dimension chi capping the entanglement entropy at S <= log2(chi).
The same mathematics applied to a weight matrix W:

  tensorise   W (m x n) -> tensor with paired row/column factors
              (m1,n1),(m2,n2),...  (bit-interleaving of indices)
  TT-SVD      successive SVDs of unfoldings = Schmidt decompositions
              across cuts; keeping chi Schmidt values per cut is
              exactly truncating entanglement to chi.
  store       the MPS cores, int8-quantised per core. Storage
              O(d * phys * chi^2) instead of O(m*n).
  reconstruct contract the cores back to a dense matrix on install,
              requantise int8 with the original per-row scales, and
              hand CTranslate2 an ordinary model.bin.

Physics limits, plainly: this is classical simulation of a tensor
network, NOT a quantum computer and NOT a quantum speedup. Exact
classical simulation cost grows exponentially in entanglement
(chi ~ 2^S); the method only wins when the weight matrix, viewed
across index-bit cuts, has low entanglement — an empirical property
we measure (Schmidt spectra / entanglement entropy per cut), never
assume. If the spectrum is flat (high entanglement), chi must grow
and compression vanishes; that negative result is reported as-is.

Ingredients (MPS/TT-SVD, randomised SVD, int8 quantisation) are
established mathematics; the composition for this system — paired
bit-interleaved tensorisation of transformer body matrices,
entanglement-entropy-guided bond dimension, int8 cores with exact
per-row rescale on reconstruction — is designed and measured here.
No world-first claim, no quantum-speedup claim.
"""
import numpy as np


def factorise(dim, max_factor=8):
    """Split dim into small factors (index bits grouped)."""
    factors = []
    d = dim
    f = 2
    while d > 1:
        while d % f == 0 and f <= max_factor:
            factors.append(f)
            d //= f
        f += 1
        if f > max_factor and d > 1:
            factors.append(d)
            break
    # merge tiny factors pairwise to keep core count moderate
    merged = []
    for x in factors:
        if merged and merged[-1] * x <= max_factor:
            merged[-1] *= x
        else:
            merged.append(x)
    return merged


def tensorise(W, row_factors, col_factors):
    """W (m,n) -> tensor axes (m1,n1,m2,n2,...)."""
    d = max(len(row_factors), len(col_factors))
    rf = row_factors + [1] * (d - len(row_factors))
    cf = col_factors + [1] * (d - len(col_factors))
    T = W.reshape(rf + cf)
    perm = []
    for i in range(d):
        perm += [i, d + i]
    T = T.transpose(perm)
    return T.reshape([a * b for a, b in zip(rf, cf)]), rf, cf


def detensorise(T, rf, cf, shape):
    d = len(rf)
    T = T.reshape([x for pair in zip(rf, cf) for x in pair])
    perm = list(range(0, 2 * d, 2)) + list(range(1, 2 * d, 2))
    return T.transpose(perm).reshape(shape)


def _rsvd(A, k, rng, power=1):
    """Randomised truncated SVD: U,S,Vt with k components."""
    k = min(k, min(A.shape))
    omega = rng.standard_normal((A.shape[1], k + 8)).astype(A.dtype)
    Y = A @ omega
    for _ in range(power):
        Y = A @ (A.T @ Y)
    Q, _ = np.linalg.qr(Y)
    B = Q.T @ A
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub[:, :k]), S[:k], Vt[:k]


def entanglement_entropy(singular_values):
    """Von Neumann entropy (bits) of the Schmidt spectrum."""
    p = np.asarray(singular_values, dtype=np.float64) ** 2
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p / total
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def tt_decompose(W, chi, seed=0):
    """MPS/TT decomposition of matrix W with bond dimension <= chi.

    Returns (cores, row_factors, col_factors, entropies). Cores are
    float32 arrays (r_left, phys, r_right)."""
    rng = np.random.default_rng(seed)
    rf, cf = factorise(W.shape[0]), factorise(W.shape[1])
    T, rf, cf = tensorise(W.astype(np.float32), rf, cf)
    d = T.ndim
    cores, entropies = [], []
    rest, r = T, 1
    for i in range(d - 1):
        phys = T.shape[i]
        A = rest.reshape(r * phys, -1)
        k = min(chi, min(A.shape))
        U, S, Vt = _rsvd(A, k, rng)
        entropies.append(entanglement_entropy(S))
        cores.append(U.reshape(r, phys, k))
        rest = (S[:, None] * Vt)
        r = k
    cores.append(rest.reshape(r, T.shape[-1], 1))
    return cores, rf, cf, entropies


def tt_reconstruct(cores, rf, cf, shape):
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=([out.ndim - 1], [0]))
    return detensorise(out[0, ..., 0], rf, cf, shape)


def quantise_cores(cores):
    """Per-core symmetric int8. Returns (int8 cores, scales)."""
    q, scales = [], []
    for c in cores:
        scale = float(np.abs(c).max()) / 127.0 or 1.0
        q.append(np.clip(np.round(c / scale), -127, 127).astype(np.int8))
        scales.append(scale)
    return q, scales


def dequantise_cores(q, scales):
    return [c.astype(np.float32) * s for c, s in zip(q, scales)]


def cores_bytes(cores):
    """Stored size if cores are int8 (1 byte/param) + float32 scales."""
    return sum(c.size for c in cores) + 4 * len(cores)


def compress_matrix(W, chi, seed=0):
    """Full QMS round trip measurement for one matrix.

    Returns dict(size_bytes, rel_err, rel_err_float_cores, entropies,
    reconstructed float32 matrix)."""
    cores, rf, cf, entropies = tt_decompose(W, chi, seed=seed)
    rec_f = tt_reconstruct(cores, rf, cf, W.shape)
    q, scales = quantise_cores(cores)
    rec = tt_reconstruct(dequantise_cores(q, scales), rf, cf, W.shape)
    norm = np.linalg.norm(W) or 1.0
    return {
        "size_bytes": cores_bytes(cores),
        "rel_err": float(np.linalg.norm(W - rec) / norm),
        "rel_err_float_cores": float(np.linalg.norm(W - rec_f) / norm),
        "entropies": entropies,
        "reconstructed": rec,
        "cores": q, "scales": scales, "rf": rf, "cf": cf,
    }


# ------------------------------------------------- entanglement-guided
# fallback: when Schmidt spectra are flat (maximal entanglement),
# MPS truncation is destructive; the information floor is then the
# Shannon entropy of the codes, and the only honest storage win is
# sub-byte requantisation (fewer bits/weight, measured quality cost)
# plus bit-packing. QMS selects per matrix by measured rel. error.

def entropy_bits(codes):
    """Shannon entropy (bits/symbol) of an integer code array."""
    _, counts = np.unique(codes, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def requantise_rows(W, bits):
    """Per-row symmetric requantisation to `bits` bits.
    Returns (codes int16 in [-q,q], row scales float32, rel_err)."""
    q = 2 ** (bits - 1) - 1
    scale = (np.abs(W).max(axis=1, keepdims=True) / q).astype(np.float32)
    scale[scale == 0] = 1.0
    codes = np.clip(np.round(W / scale), -q, q).astype(np.int16)
    rec = codes.astype(np.float32) * scale
    rel = float(np.linalg.norm(W - rec) / (np.linalg.norm(W) or 1.0))
    return codes, scale[:, 0], rel


def pack_bits(codes, bits):
    """Pack signed codes in [-q,q] at `bits` bits each (LSB first)."""
    q = 2 ** (bits - 1) - 1
    vals = (codes.astype(np.uint64).ravel() + q)
    # expand to bit matrix in chunks, then packbits (little-endian)
    out = bytearray()
    chunk = 1 << 20
    for i in range(0, len(vals), chunk):
        v = vals[i:i + chunk]
        bitmat = ((v[:, None] >> np.arange(bits, dtype=np.uint64))
                  & 1).astype(np.uint8)
        out += np.packbits(bitmat.ravel(), bitorder="little").tobytes()
    return bytes(out)


def unpack_bits(data, bits, count):
    q = 2 ** (bits - 1) - 1
    bitmat = np.unpackbits(np.frombuffer(data, dtype=np.uint8),
                           bitorder="little")[:count * bits]
    bitmat = bitmat.reshape(count, bits).astype(np.uint64)
    vals = (bitmat << np.arange(bits, dtype=np.uint64)).sum(axis=1)
    return vals.astype(np.int64) - q
