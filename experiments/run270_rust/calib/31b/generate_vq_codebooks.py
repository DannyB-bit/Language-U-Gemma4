#!/usr/bin/env python3
"""Generate deterministic Gaussian antipodal Lattice-VQ codebooks for Language-U V17.

Produces byte-identical `f32` lookup tables for:
  - `VQ8_HALF_LUT`: `(128, 8)` antipodal 8D centroids (`256` codewords @ 1.0625 bpw)
  - `VQ4_HALF_LUT`: `(128, 4)` antipodal 4D centroids (`256` codewords @ 2.0625 bpw)
  - `VQ16_HALF_LUT`: `(128, 16)` antipodal 16D centroids (`256` codewords @ 0.5625 bpw)

Emits:
  - `calib/31b/vq_codebooks.py`
  - `src/vq_codebooks.rs`
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import numpy as np


def fit_antipodal_vq(rng: np.random.Generator, n_train: int, dim: int, n_half: int = 128, iters: int = 60) -> np.ndarray:
    """Fit `n_half` antipodal centroids (`2*n_half` signed codewords) on i.i.d. N(0, I_d)."""
    X = rng.standard_normal((n_train, dim), dtype=np.float64)
    # Antipodal normalization: flip first non-zero coordinate positive to break symmetry on init
    idx0 = rng.choice(n_train, size=n_half, replace=False)
    C = X[idx0].copy()
    flip = np.where(C[:, 0] < 0.0, -1.0, 1.0)[:, None]
    C *= flip

    n_idx = np.arange(n_train)
    for it in range(iters):
        dots = X @ C.T  # [N, n_half]
        c_n2 = np.sum(C * C, axis=1, keepdims=True).T  # [1, n_half]
        scores = 2.0 * np.abs(dots) - c_n2
        best = np.argmax(scores, axis=1)
        best_dots = dots[n_idx, best]
        sgn = np.where(best_dots >= 0.0, 1.0, -1.0)[:, None]
        Xs = X * sgn
        counts = np.bincount(best, minlength=n_half)
        for k in range(n_half):
            if counts[k] > 0:
                C[k] = Xs[best == k].mean(axis=0)
            else:
                r = rng.integers(0, n_train)
                C[k] = X[r] * (1.0 if X[r, 0] >= 0.0 else -1.0)
        # Canonicalize ordering on last iter: descending L2 norm for stable indexing
        if it == iters - 1:
            order = np.argsort(-np.linalg.norm(C, axis=1))
            C = C[order]
    return C.astype(np.float32)


def eval_sqnr(rng: np.random.Generator, C_f32: np.ndarray, n_test: int = 100_000) -> Tuple[float, float]:
    C = C_f32.astype(np.float64)
    dim = C.shape[1]
    X = rng.standard_normal((n_test, dim), dtype=np.float64)
    dots = X @ C.T
    c_n2 = np.sum(C * C, axis=1, keepdims=True).T
    scores = 2.0 * np.abs(dots) - c_n2
    best = np.argmax(scores, axis=1)
    sgn = np.where(dots[np.arange(n_test), best] >= 0.0, 1.0, -1.0)[:, None]
    X_hat = C[best] * sgn
    mse = float(np.mean((X - X_hat) ** 2))
    sig = float(np.mean(X ** 2))
    sqnr = 10.0 * math.log10(sig / max(mse, 1e-12))
    cos = float(np.sum(X * X_hat) / (np.linalg.norm(X) * np.linalg.norm(X_hat)))
    return sqnr, cos


def format_f32(v: float) -> str:
    # Exact roundtrip decimal representation of IEEE-754 float32
    f = np.float32(v)
    return repr(float(f))


def main() -> int:
    rng = np.random.default_rng(20260401)
    vq8 = fit_antipodal_vq(rng, n_train=131_072, dim=8, n_half=128, iters=60)
    vq4 = fit_antipodal_vq(rng, n_train=131_072, dim=4, n_half=128, iters=60)
    vq16 = fit_antipodal_vq(rng, n_train=131_072, dim=16, n_half=128, iters=60)

    test_rng = np.random.default_rng(999111)
    sqnr8, cos8 = eval_sqnr(test_rng, vq8)
    sqnr4, cos4 = eval_sqnr(test_rng, vq4)
    sqnr16, cos16 = eval_sqnr(test_rng, vq16)
    print(f"VQ8_HALF_LUT (128, 8): SQNR={sqnr8:.3f} dB, cos={cos8:.5f}")
    print(f"VQ4_HALF_LUT (128, 4): SQNR={sqnr4:.3f} dB, cos={cos4:.5f}")
    print(f"VQ16_HALF_LUT (128, 16): SQNR={sqnr16:.3f} dB, cos={cos16:.5f}")
    assert sqnr8 >= 4.85, f"VQ8 SQNR too low: {sqnr8}"
    assert sqnr4 >= 10.00, f"VQ4 SQNR too low: {sqnr4}"
    assert sqnr16 >= 2.20, f"VQ16 SQNR too low: {sqnr16}"

    raw_bytes = vq8.astype("<f4").tobytes() + vq4.astype("<f4").tobytes() + vq16.astype("<f4").tobytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"VQ_CODEBOOKS_SHA256={sha}")

    this_dir = Path(__file__).resolve().parent
    py_path = this_dir / "vq_codebooks.py"
    rs_path = this_dir.parents[1] / "src" / "vq_codebooks.rs"

    # Write Python module
    lines_py = [
        '"""Deterministic universal Gaussian Lattice-VQ codebooks for Language-U V17."""',
        "from __future__ import annotations",
        "",
        "import hashlib",
        "import numpy as np",
        "",
        f'VQ_CODEBOOKS_SHA256 = "{sha}"',
        "",
        "VQ8_HALF_LUT = np.array([",
    ]
    for row in vq8:
        vals = ", ".join(format_f32(float(x)) for x in row)
        lines_py.append(f"    [{vals}],")
    lines_py.append("], dtype=np.float32)")
    lines_py.append("")
    lines_py.append("VQ4_HALF_LUT = np.array([")
    for row in vq4:
        vals = ", ".join(format_f32(float(x)) for x in row)
        lines_py.append(f"    [{vals}],")
    lines_py.append("], dtype=np.float32)")
    lines_py.append("")
    lines_py.append("VQ16_HALF_LUT = np.array([")
    for row in vq16:
        vals = ", ".join(format_f32(float(x)) for x in row)
        lines_py.append(f"    [{vals}],")
    lines_py.append("], dtype=np.float32)")
    lines_py.append("")
    lines_py.append("def verify_codebooks_sha256() -> str:")
    lines_py.append('    raw = VQ8_HALF_LUT.astype("<f4").tobytes() + VQ4_HALF_LUT.astype("<f4").tobytes() + VQ16_HALF_LUT.astype("<f4").tobytes()')
    lines_py.append("    got = hashlib.sha256(raw).hexdigest()")
    lines_py.append('    assert got == VQ_CODEBOOKS_SHA256, f"VQ codebook SHA mismatch: {got} != {VQ_CODEBOOKS_SHA256}"')
    lines_py.append("    return got")
    lines_py.append("")
    py_path.write_text("\n".join(lines_py), encoding="utf-8")

    # Write Rust module
    lines_rs = [
        "//! Deterministic universal Gaussian Lattice-VQ codebooks for Language-U V17.",
        "//!",
        "//! Byte-identical to `calib/31b/vq_codebooks.py` (131,072 i.i.d. N(0,1), seed 20260401).",
        "",
        f'pub const VQ_CODEBOOKS_SHA256: &str = "{sha}";',
        "",
        "pub const VQ8_HALF_LUT: [[f32; 8]; 128] = [",
    ]
    for row in vq8:
        vals = ", ".join(f"{format_f32(float(x))}f32" for x in row)
        lines_rs.append(f"    [{vals}],")
    lines_rs.append("];")
    lines_rs.append("")
    lines_rs.append("pub const VQ4_HALF_LUT: [[f32; 4]; 128] = [")
    for row in vq4:
        vals = ", ".join(f"{format_f32(float(x))}f32" for x in row)
        lines_rs.append(f"    [{vals}],")
    lines_rs.append("];")
    lines_rs.append("")
    lines_rs.append("pub const VQ16_HALF_LUT: [[f32; 16]; 128] = [")
    for row in vq16:
        vals = ", ".join(f"{format_f32(float(x))}f32" for x in row)
        lines_rs.append(f"    [{vals}],")
    lines_rs.append("];")
    lines_rs.append("")
    rs_path.write_text("\n".join(lines_rs), encoding="utf-8")
    print(f"Wrote {py_path} and {rs_path}")
    return 0


if __name__ == "__main__":
    from typing import Tuple
    raise SystemExit(main())
