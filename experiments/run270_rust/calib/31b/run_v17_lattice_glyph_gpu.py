#!/usr/bin/env python3
"""Language-U V17.3: Semantic Lattice Glyph-Core Brain (60 Intact Layers + 27L Hybrid Vision + Tied Embed).

Direct low-bit multi-dimensional Lattice-VQ Cholesky Block-GPTQ + Wiener & STE-LR QAT across all 60 layers:
  - All 60 Attention layers (`self_attn.*`): VQ4_256 (`mode_i=8 | COLBLOCK`, 10.10 dB, LR 8..12).
  - Cliff/Boundary MLPs (`{0, 1} | 48..59`) + Cliff `down_proj`s (`{9, 34, 38, 40, 43..47}`): VQ4_256 (LR 12..16).
  - Remaining middle MLPs: VQ8_256 (`mode_i=7 | COLBLOCK`, LR 12) or VQ16_256 (`mode_i=9`, LR 20).
  - Per-layer closed-form Wiener post-norm & `layer_scalar` calibration + Final-Norm Wiener alignment.
  - Stage 1.5 Activation-FWHT + STE INT8 Low-Rank + Trust-Region Scale & Norm E2E Logit-KL Healing.
  - Tied `embed_tokens` (`3b_gauss`, bsize=256) + 27L Hybrid `4b_lloyd+SVD12 / Q8` Vision + `norm.post_cell60` C8DB.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None  # type: ignore[assignment]

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_assistant_t16c as pa  # noqa: E402
import pack_t16c_v3 as p3  # noqa: E402
import run_v9_0_sparse_spinquant_qat_gpu as v90  # noqa: E402
import run_v14_earlyexit_eagle3_gpu as v14  # noqa: E402
import run_v15_coherent_core16_gpu as v15  # noqa: E402
import run_v16_glyph_core_gpu as v16  # noqa: E402
import spatial_district_converter as sdc  # noqa: E402
import train_c8d_pattern_bank as c8d  # noqa: E402
import vision_v17_hybrid as v17v  # noqa: E402
import vq_codebooks as vqc  # noqa: E402

V17_REVISION = "v17_5_lattice_glyph_full60_bos_sink_fast_stage2_vis27_ee"
V17_BLOCK_SIZE = 256
V17_NULL_LAYERS: Tuple[int, ...] = ()
V17_NULL_SET = frozenset(V17_NULL_LAYERS)
V17_BOUNDARY_LAYERS: Tuple[int, ...] = (0, 58, 59)
V17_VQ4_MLP_LAYERS = frozenset({0, 1} | set(range(48, 60)))
V17_VQ4_DOWN_LAYERS = frozenset({9, 34, 38, 40, 43, 44, 45, 46, 47})
V17_CORE17_LAYERS: Tuple[int, ...] = (
    5, 11, 20, 24, 26, 27, 28, 29, 32, 33, 36, 41, 43, 46, 48, 49, 55,
)
V17_CORE17_SET = frozenset(V17_CORE17_LAYERS)
V17_INTACT_LAYERS: Tuple[int, ...] = tuple(i for i in range(60) if i not in V17_NULL_SET)


def build_tern5_lut_np() -> np.ndarray:
    """Exact 243x5 LUT matching `t16c.rs::build_tern5_lut` (`(c // 3^k) % 3 - 1`)."""
    lut = np.zeros((243, 5), dtype=np.int8)
    for c in range(243):
        v = c
        for k in range(5):
            lut[c, k] = (v % 3) - 1
            v //= 3
    return lut


TERN5_LUT_NP = build_tern5_lut_np()


def get_v17_proj_spec(
    layer_idx: int,
    pname: str,
    bsize: int = V17_BLOCK_SIZE,
    noncore_mlp_mode: str = "vq8",
) -> Tuple[int, int, int, bool]:
    """Return `(mode_i, block_size, lr_rank, is_colblock)` for V17 intact layer `layer_idx`."""
    if layer_idx in V17_NULL_SET:
        raise ValueError(f"Layer {layer_idx} is a V17 null-bypass layer")
    is_attn = pname.startswith("self_attn.")
    if is_attn:
        return (8, bsize, 12 if layer_idx >= 58 else 8, True)
    if layer_idx in V17_VQ4_MLP_LAYERS or (pname == "mlp.down_proj" and layer_idx in V17_VQ4_DOWN_LAYERS):
        return (8, bsize, 16 if layer_idx >= 58 else 12, True)
    if noncore_mlp_mode == "vq16":
        return (9, bsize, 20, True)
    return (7, bsize, 12, True)


def compute_v17_byte_budget(
    n_layers: int = 60,
    d_mod: int = 5376,
    ff: int = 21504,
    vocab_sz: int = 262144,
    noncore_mlp_mode: str = "vq16",
) -> Dict[str, Any]:
    """Exact `.t16c` byte accounting across 56 intact LM layers, tied 3b_gauss embed, and 27L Vision."""
    nh = 32
    bsize = V17_BLOCK_SIZE

    def _mb(do: int, di: int, mode_i: int, lrr: int, bs: int = bsize) -> int:
        nb, asym = p3.MODE_TO_T16C[mode_i]
        pb = p3.expected_tile16_bytes(do, di, bs, nb, asym)
        inv = di * 4
        lr = (do * 4 + lrr * 4 + do * lrr + lrr * di) if lrr > 0 else 0
        return pb + inv + lr + 128

    lm_bytes = 0
    for l_idx in range(n_layers):
        if l_idx in V17_NULL_SET:
            continue
        is_f = (l_idx + 1) % 6 == 0
        nkv, hd = (4, 512) if is_f else (16, 256)
        qd, kvd = nh * hd, nkv * hd
        projs: List[Tuple[str, int, int]] = [
            ("self_attn.q_proj", qd, d_mod),
            ("self_attn.k_proj", kvd, d_mod),
            ("self_attn.o_proj", d_mod, qd),
            ("mlp.gate_proj", ff, d_mod),
            ("mlp.up_proj", ff, d_mod),
            ("mlp.down_proj", d_mod, ff),
        ]
        if not is_f:
            projs.append(("self_attn.v_proj", kvd, d_mod))
        for pn, do, di in projs:
            mi, bs_p, rk, _ = get_v17_proj_spec(l_idx, pn, bsize=bsize, noncore_mlp_mode=noncore_mlp_mode)
            lm_bytes += _mb(do, di, mi, rk, bs_p)

    def _vis_mb(do: int, di: int, nb: int, lrr: int) -> int:
        pb = p3.expected_tile16_bytes(do, di, 64, nb, False)
        lr = (do * 4 + lrr * 4 + do * lrr + lrr * di) if lrr > 0 else 0
        return pb + lr + 128

    embed_bytes = p3.expected_tile16_bytes(vocab_sz, d_mod, bsize, 3 | p3.T16C_GAUSS_BIT, False) + 128
    vis_fixed = _vis_mb(1152, 768, 8, 0) + 2 * _vis_mb(10240, 1152, 8, 0) + _vis_mb(d_mod, 1152, 8, 0)
    vis_q8_l = 4 * _vis_mb(1152, 1152, 8, 0) + 2 * _vis_mb(4304, 1152, 8, 0) + _vis_mb(1152, 4352, 8, 0)
    vis_4b_l = 4 * _vis_mb(1152, 1152, 4, 12) + 2 * _vis_mb(4304, 1152, 4, 12) + _vis_mb(1152, 4352, 4, 12)
    vis_bytes = vis_fixed + 7 * vis_q8_l + 20 * vis_4b_l
    vis_max_bytes = vis_fixed + 27 * vis_q8_l
    text_bytes = lm_bytes + embed_bytes
    total_bytes = text_bytes + vis_bytes
    total_max_bytes = text_bytes + vis_max_bytes
    return {
        "intact_layers": len(V17_INTACT_LAYERS),
        "null_layers": len(V17_NULL_LAYERS),
        "lm_bytes": lm_bytes,
        "embed_bytes": embed_bytes,
        "text_only_bytes": text_bytes,
        "text_only_gib": round(text_bytes / (1024**3), 4),
        "text_gib": round(text_bytes / (1024**3), 4),
        "vision_bytes": vis_bytes,
        "vision_gib": round(vis_bytes / (1024**3), 4),
        "vision_max_q8_bytes": vis_max_bytes,
        "vision_max_q8_gib": round(vis_max_bytes / (1024**3), 4),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 4),
        "total_max_q8_bytes": total_max_bytes,
        "total_max_q8_gib": round(total_max_bytes / (1024**3), 4),
    }


@torch.no_grad()
def _build_cholesky_u_blocks(h_blks_rot: Optional[torch.Tensor], n_blks: int, bsize: int, device: torch.device) -> torch.Tensor:
    """Compute upper-triangular Cholesky `U` of `H_rot^{-1}` (`U^T U = H_rot^{-1}`) per block."""
    eye_b = torch.eye(bsize, device=device, dtype=torch.float32)
    u_blk = eye_b.unsqueeze(0).expand(n_blks, bsize, bsize).clone()
    if h_blks_rot is None:
        return u_blk
    hr = h_blks_rot.to(device=device, dtype=torch.float32)
    hr = 0.5 * (hr + hr.mT)
    diag_m = hr.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp(min=1e-6)
    for b in range(n_blks):
        if not torch.isfinite(hr[b]).all() or float(diag_m[b].item()) <= 1e-8:
            continue
        l_mat = None
        for df in (0.02, 0.05, 0.15, 0.50, 1.50):
            try:
                l_mat = torch.linalg.cholesky(hr[b] + (df * diag_m[b]) * eye_b)
                break
            except RuntimeError:
                l_mat = None
        if l_mat is None:
            continue
        hi = torch.cholesky_inverse(l_mat)
        hi = 0.5 * (hi + hi.T)
        try:
            u_blk[b] = torch.linalg.cholesky(hi, upper=True)
        except RuntimeError:
            pass
    return u_blk


def _pack_fp16_scales_le(sc_f32: np.ndarray, n_tiles: int, n_blks: int) -> np.ndarray:
    """Pack `[d_out, n_blks]` float32 scales into `[n_tiles, n_blks, 32]` LE fp16 headers."""
    do = sc_f32.shape[0]
    sc_pad = np.zeros((n_tiles * 16, n_blks), dtype=np.float16)
    sc_pad[:do] = sc_f32.astype(np.float16)
    return np.frombuffer(
        np.ascontiguousarray(sc_pad.reshape(n_tiles, 16, n_blks).transpose(0, 2, 1)).astype("<f2").tobytes(),
        dtype=np.uint8,
    ).reshape(n_tiles, n_blks, 32)


def pack_vq_payload(codes_u8: np.ndarray, sc_f32: np.ndarray, do: int, di: int, bsize: int, mode_i: int, is_cb: bool) -> bytes:
    """Pack VQ8_256 (`mode_i=7`), VQ4_256 (`mode_i=8`), or VQ16_256 (`mode_i=9`) codes & scales matching `t16c.rs`."""
    nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
    vq_dim = 8 if mode_i == 7 else (4 if mode_i == 8 else 16)
    n_groups = bsize // vq_dim
    n_tiles = (do + 15) // 16
    n_blks = di // bsize
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    arr = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
    arr[:, :, :32] = _pack_fp16_scales_le(sc_f32, n_tiles, n_blks)
    c_pad = np.zeros((n_tiles * 16, n_blks, n_groups), dtype=np.uint8)
    c_pad[:do] = codes_u8.reshape(do, n_blks, n_groups)
    # t16c.rs: dst[off + 32 + r * n_groups .. off + 32 + (r + 1) * n_groups]
    arr[:, :, 32:] = np.ascontiguousarray(c_pad.reshape(n_tiles, 16, n_blks, n_groups).transpose(0, 2, 1, 3)).reshape(
        n_tiles, n_blks, 16 * n_groups
    )
    raw_b = arr.tobytes()
    return sdc.transpose_colblock_bytes(raw_b, do, di, bsize, nb_m, asym_m, to_colblock=True) if is_cb else raw_b


def pack_tern5_payload(trits_i8: np.ndarray, sc_f32: np.ndarray, do: int, di: int, bsize: int, is_cb: bool) -> bytes:
    """Pack 5-trit (`mode_i=1`, `eff_bits=5`) quintets & scales matching `t16c.rs::TERN5_LUT` byte-for-byte."""
    nb_m, asym_m = p3.MODE_TO_T16C[1]
    quintets = (bsize + 4) // 5
    n_tiles = (do + 15) // 16
    n_blks = di // bsize
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    arr = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
    arr[:, :, :32] = _pack_fp16_scales_le(sc_f32, n_tiles, n_blks)

    d_pad = np.ones((n_tiles * 16, n_blks, quintets * 5), dtype=np.uint8)  # 1 -> trit 0
    d_pad[:do, :, :bsize] = (trits_i8.reshape(do, n_blks, bsize).astype(np.int16) + 1).astype(np.uint8)
    pow3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16).reshape(1, 1, 1, 1, 5)
    codes = (d_pad.reshape(n_tiles, 16, n_blks, quintets, 5).astype(np.uint16) * pow3).sum(axis=-1).astype(np.uint8)
    # t16c.rs: dst[off + 32 + g * 16 + r]
    arr[:, :, 32:] = np.ascontiguousarray(codes.transpose(0, 2, 3, 1)).reshape(n_tiles, n_blks, quintets * 16)
    raw_b = arr.tobytes()
    return sdc.transpose_colblock_bytes(raw_b, do, di, bsize, nb_m, asym_m, to_colblock=True) if is_cb else raw_b


def update_v17_pbytes_scales(prec: Dict[str, Any], sc_f32: np.ndarray) -> None:
    """Losslessly update FP16 block scales inside `prec['pbytes']` (and `_gpu_cache`) while preserving VQ/5-trit codes."""
    do, di, bsize, mode_i = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
    nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
    n_tiles, n_blks = (do + 15) // 16, di // bsize
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    is_cb = bool(prec["is_cb"])
    pb_raw = sdc.transpose_colblock_bytes(prec["pbytes"], do, di, bsize, nb_m, asym_m, to_colblock=False) if is_cb else prec["pbytes"]
    arr = np.frombuffer(pb_raw, dtype=np.uint8).copy().reshape(n_tiles, n_blks, tblk_b)
    arr[:, :, :32] = _pack_fp16_scales_le(sc_f32, n_tiles, n_blks)
    raw_b = arr.tobytes()
    prec["pbytes"] = sdc.transpose_colblock_bytes(raw_b, do, di, bsize, nb_m, asym_m, to_colblock=True) if is_cb else raw_b
    if "_gpu_cache" in prec:
        old_sc, codes_t, inv_t, lr_t = prec["_gpu_cache"]
        new_sc = torch.from_numpy(sc_f32.astype(np.float16)).to(device=old_sc.device)
        prec["_gpu_cache"] = (new_sc, codes_t, inv_t, lr_t)


def _sym_i8_ste(m: torch.Tensor) -> torch.Tensor:
    """Row-wise symmetric INT8 Straight-Through Estimator matching `.t16c` `Int8LowRank` decode."""
    s = (m.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    q = torch.clamp(torch.round(m / s), -127, 127) * s
    return (q - m).detach() + m


def update_v17_proj_lr(prec: Dict[str, Any], u_f32: torch.Tensor, v_f32: torch.Tensor) -> None:
    """Quantize trained `(u_f32 [do, r], v_f32 [r, di])` into `prec['lr_tuple']` and refresh `_gpu_cache`."""
    su = (u_f32.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    sv = (v_f32.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    ui8 = torch.clamp(torch.round(u_f32 / su.unsqueeze(1)), -127, 127).to(torch.int8)
    vi8 = torch.clamp(torch.round(v_f32 / sv.unsqueeze(1)), -127, 127).to(torch.int8)
    prec["lr_tuple"] = (
        su.detach().cpu().numpy().astype("<f4"),
        sv.detach().cpu().numpy().astype("<f4"),
        ui8.detach().cpu().numpy().astype(np.int8),
        vi8.detach().cpu().numpy().astype(np.int8),
    )
    if "_gpu_cache" in prec:
        sc_t, codes_t, inv_t, _ = prec["_gpu_cache"]
        dev = sc_t.device
        prec["_gpu_cache"] = (sc_t, codes_t, inv_t, (su.detach().to(dev), sv.detach().to(dev), ui8.detach().to(dev), vi8.detach().to(dev)))


_LUT16_CACHE: Dict[str, torch.Tensor] = {}


@torch.no_grad()
def prepare_v17_gpu_cache(q_layers: List[Dict[str, Any]], device: torch.device) -> float:
    """Pre-transpose compact V17 `uint8` codes, `fp16` scales, `inv_s`, and `int8` LR onto `device` (~3.5 GiB)."""
    total_b = 0
    for lyr in q_layers:
        for prec in lyr["projs"].values():
            if "_gpu_cache" in prec:
                continue
            do, di, bsize, mode_i = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
            nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
            n_tiles, n_blks = (do + 15) // 16, di // bsize
            tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
            pb_raw = sdc.transpose_colblock_bytes(prec["pbytes"], do, di, bsize, nb_m, asym_m, to_colblock=False) if prec["is_cb"] else prec["pbytes"]
            arr = np.frombuffer(pb_raw, dtype=np.uint8).reshape(n_tiles, n_blks, tblk_b)
            sc_f16 = np.frombuffer(np.ascontiguousarray(arr[:, :, :32]).tobytes(), dtype="<f2").reshape(n_tiles, n_blks, 16)
            sc_t = torch.from_numpy(np.ascontiguousarray(sc_f16.transpose(0, 2, 1)).reshape(n_tiles * 16, n_blks)[:do].copy()).to(device)
            if mode_i in (7, 8, 9):
                n_groups = bsize // (8 if mode_i == 7 else (4 if mode_i == 8 else 16))
                codes_np = np.ascontiguousarray(arr[:, :, 32:].reshape(n_tiles, n_blks, 16, n_groups).transpose(0, 2, 1, 3)).reshape(n_tiles * 16, n_blks, n_groups)[:do]
            elif mode_i == 1:
                quintets = (bsize + 4) // 5
                codes_np = np.ascontiguousarray(arr[:, :, 32:].reshape(n_tiles, n_blks, quintets, 16).transpose(0, 3, 1, 2)).reshape(n_tiles * 16, n_blks, quintets)[:do]
            else:
                raise ValueError(f"Unsupported V17 mode_i={mode_i}")
            codes_t = torch.from_numpy(codes_np.copy()).to(device=device, dtype=torch.uint8)
            inv_t = torch.from_numpy(np.ascontiguousarray(prec["inv_s"], dtype=np.float32)).to(device) if prec.get("inv_s") is not None else None
            lr_t = None
            if prec.get("lr_tuple") is not None:
                su, sv, ui8, vi8 = prec["lr_tuple"]
                lr_t = (
                    torch.from_numpy(np.ascontiguousarray(su, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(sv, dtype=np.float32)).to(device),
                    torch.from_numpy(np.ascontiguousarray(ui8)).to(device=device, dtype=torch.int8),
                    torch.from_numpy(np.ascontiguousarray(vi8)).to(device=device, dtype=torch.int8),
                )
            prec["_gpu_cache"] = (sc_t, codes_t, inv_t, lr_t)
            total_b += sc_t.numel() * 2 + codes_t.numel() + (inv_t.numel() * 4 if inv_t is not None else 0)
            if lr_t is not None:
                total_b += lr_t[0].numel() * 4 + lr_t[1].numel() * 4 + lr_t[2].numel() + lr_t[3].numel()
    return total_b / (1024**3)


def clear_v17_gpu_cache(q_layers: List[Dict[str, Any]]) -> None:
    """Release pre-uploaded GPU decode tensors and empty CUDA cache."""
    for lyr in q_layers:
        for prec in lyr["projs"].values():
            prec.pop("_gpu_cache", None)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def unpack_v17_proj_weight(
    prec: Dict[str, Any],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    device: torch.device,
    lut16_gpu: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reconstruct exact `[d_out, d_in]` FP32 weight directly from packed `.t16c` bytes + inv_s + INT8 LR."""
    do, di, bsize, mode_i = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
    cached = prec.get("_gpu_cache")
    if cached is not None and cached[0].device == device:
        sc_t, codes_u8, inv_t, lr_t = cached
        n_blks = di // bsize
        codes_t = codes_u8.long()
        if mode_i in (7, 8, 9):
            if mode_i == 7:
                lut = lut8_gpu
            elif mode_i == 8:
                lut = lut4_gpu
            elif lut16_gpu is not None:
                lut = lut16_gpu
            else:
                dk = str(device)
                if dk not in _LUT16_CACHE:
                    _LUT16_CACHE[dk] = torch.from_numpy(vqc.VQ16_HALF_LUT).to(device=device, dtype=torch.float32)
                lut = _LUT16_CACHE[dk]
            sgn = torch.where((codes_t & 0x80) != 0, -1.0, 1.0).unsqueeze(-1)
            units = (sgn * lut[codes_t & 0x7F]).reshape(do, n_blks, bsize)
        elif mode_i == 1:
            units = tern5_gpu[codes_t].reshape(do, n_blks, -1)[:, :, :bsize].float()
        else:
            raise ValueError(f"Unsupported V17 mode_i={mode_i}")
        w = ((units * sc_t.float().unsqueeze(-1)).reshape(-1, bsize) @ h_gpu).reshape(do, di)
        if inv_t is not None:
            w = w * inv_t.unsqueeze(0)
        if lr_t is not None:
            su_t, sv_t, ui8_t, vi8_t = lr_t
            w = w + (ui8_t.float() * su_t.unsqueeze(1)) @ (vi8_t.float() * sv_t.unsqueeze(1))
        return w
    is_cb = bool(prec["is_cb"])
    nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
    n_tiles, n_blks = (do + 15) // 16, di // bsize
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    pb_raw = prec["pbytes"]
    if is_cb:
        pb_raw = sdc.transpose_colblock_bytes(pb_raw, do, di, bsize, nb_m, asym_m, to_colblock=False)
    arr = np.frombuffer(pb_raw, dtype=np.uint8).reshape(n_tiles, n_blks, tblk_b)

    sc_f16 = np.frombuffer(np.ascontiguousarray(arr[:, :, :32]).tobytes(), dtype="<f2").reshape(n_tiles, n_blks, 16)
    sc = torch.from_numpy(np.ascontiguousarray(sc_f16.transpose(0, 2, 1)).reshape(n_tiles * 16, n_blks)[:do].astype(np.float32)).to(device)

    if mode_i in (7, 8, 9):
        vq_dim = 8 if mode_i == 7 else (4 if mode_i == 8 else 16)
        n_groups = bsize // vq_dim
        if mode_i == 7:
            lut = lut8_gpu
        elif mode_i == 8:
            lut = lut4_gpu
        else:
            if lut16_gpu is not None:
                lut = lut16_gpu
            else:
                dk = str(device)
                if dk not in _LUT16_CACHE:
                    _LUT16_CACHE[dk] = torch.from_numpy(vqc.VQ16_HALF_LUT).to(device=device, dtype=torch.float32)
                lut = _LUT16_CACHE[dk]
        codes_np = np.ascontiguousarray(arr[:, :, 32:].reshape(n_tiles, n_blks, 16, n_groups).transpose(0, 2, 1, 3)).reshape(
            n_tiles * 16, n_blks, n_groups
        )[:do]
        codes_t = torch.from_numpy(codes_np).to(device=device, dtype=torch.long)
        idx_h = codes_t & 0x7F
        sgn = torch.where((codes_t & 0x80) != 0, -1.0, 1.0).unsqueeze(-1)
        units = (sgn * lut[idx_h]).reshape(do, n_blks, bsize)
    elif mode_i == 1:
        quintets = (bsize + 4) // 5
        codes_np = np.ascontiguousarray(arr[:, :, 32:].reshape(n_tiles, n_blks, quintets, 16).transpose(0, 3, 1, 2)).reshape(
            n_tiles * 16, n_blks, quintets
        )[:do]
        codes_t = torch.from_numpy(codes_np).to(device=device, dtype=torch.long)
        units = tern5_gpu[codes_t].reshape(do, n_blks, quintets * 5)[:, :, :bsize].float()
    else:
        raise ValueError(f"Unsupported V17 mode_i={mode_i}")

    w_rot = units * sc.unsqueeze(-1)
    w = (w_rot.reshape(-1, bsize) @ h_gpu).reshape(do, di)
    if prec.get("inv_s") is not None:
        inv_t = torch.from_numpy(np.ascontiguousarray(prec["inv_s"], dtype=np.float32)).to(device)
        w = w * inv_t.unsqueeze(0)
    if prec.get("lr_tuple") is not None:
        su, sv, ui8, vi8 = prec["lr_tuple"]
        u_f = torch.from_numpy(np.ascontiguousarray(ui8)).to(device, dtype=torch.float32) * torch.from_numpy(np.ascontiguousarray(su)).to(device, dtype=torch.float32).unsqueeze(1)
        v_f = torch.from_numpy(np.ascontiguousarray(vi8)).to(device, dtype=torch.float32) * torch.from_numpy(np.ascontiguousarray(sv)).to(device, dtype=torch.float32).unsqueeze(1)
        w = w + (u_f @ v_f)
    return w


def _h_to_blks_rot(
    h_in: Optional[torch.Tensor],
    inv_s: Optional[torch.Tensor],
    h_gpu: torch.Tensor,
    bsize: int,
) -> Optional[torch.Tensor]:
    """Convert either full `[di, di]` or block-diagonal `[n_blks, bsize, bsize]` Hessian to rotated blocks."""
    if h_in is None:
        return None
    if h_in.ndim == 2:
        return v90._h_full_to_blks_rot(h_in, inv_s, h_gpu, bsize)
    assert h_in.ndim == 3 and h_in.shape[1] == bsize and h_in.shape[2] == bsize, f"Bad 3D H shape {tuple(h_in.shape)}"
    hb = h_in.to(device=h_gpu.device, dtype=torch.float32)
    if inv_s is not None:
        is_b = inv_s.to(device=h_gpu.device, dtype=torch.float32).reshape(hb.shape[0], bsize)
        hb = hb * is_b.unsqueeze(2) * is_b.unsqueeze(1)
    h_rot = torch.einsum("ij,bjk,kl->bil", h_gpu.float(), hb, h_gpu.float())
    return 0.5 * (h_rot + h_rot.mT)


@torch.no_grad()
def _fit_v17_semantic_lr_int8(
    w_target: torch.Tensor,
    w_base: torch.Tensor,
    xv: torch.Tensor,
    lr_rank: int,
) -> Tuple[Optional[tuple], Optional[torch.Tensor]]:
    """Activation-weighted ridge + SVD-INT8 low-rank residual (`y_after < 0.995 * y_base`)."""
    do, di = int(w_target.shape[0]), int(w_target.shape[1])
    r = min(int(lr_rank), do, di)
    if r <= 0:
        return None, None
    res = w_target.float() - w_base.float()
    err_base = float(res.norm().item())
    if err_base <= 1e-9:
        return None, None

    def _quant_lr(a_m: torch.Tensor, b_m: torch.Tensor) -> Tuple[tuple, torch.Tensor]:
        su = (a_m.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        sv = (b_m.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
        ui8 = torch.clamp(torch.round(a_m / su.unsqueeze(1)), -127, 127).to(torch.int8)
        vi8 = torch.clamp(torch.round(b_m / sv.unsqueeze(1)), -127, 127).to(torch.int8)
        lr_t = (su.cpu().numpy().astype("<f4"), sv.cpu().numpy().astype("<f4"), ui8.cpu().numpy().astype(np.int8), vi8.cpu().numpy().astype(np.int8))
        lr_d = (ui8.float() * su.unsqueeze(1)) @ (vi8.float() * sv.unsqueeze(1))
        return lr_t, lr_d

    x_f = xv[: min(2048, int(xv.shape[0]))].float()
    y_err = x_f @ res.T
    y_base = float(y_err.norm().item())
    if x_f.shape[0] <= do:
        _, evs = torch.linalg.eigh(y_err @ y_err.T)
        u_f = y_err.T @ evs[:, -r:].flip(1).contiguous()
        u_f = u_f / u_f.norm(dim=0, keepdim=True).clamp(min=1e-6)
    else:
        _, evs = torch.linalg.eigh(y_err.T @ y_err)
        u_f = evs[:, -r:].flip(1).contiguous()
    use_dual = x_f.shape[0] < di
    gram = (x_f @ x_f.T) if use_dual else (x_f.T @ x_f)
    reg = max(0.05 * float(gram.diagonal().mean().item()), 1e-4)
    gram.diagonal().add_(reg)
    rhs = (y_err @ u_f) if use_dual else (x_f.T @ (y_err @ u_f))
    sol = torch.linalg.solve(gram, rhs)
    v_f = (x_f.T @ sol if use_dual else sol).T.contiguous()
    lr_t, lr_d = _quant_lr(u_f, v_f)
    if float((y_err - (x_f @ lr_d.T)).norm().item()) < 0.995 * y_base and float(lr_d.norm().item()) <= 0.75 * err_base:
        return lr_t, lr_d

    u_s, s_s, v_s = torch.svd_lowrank(res, q=min(r + 6, min(do, di)), niter=3)
    sr = torch.sqrt(s_s[:r].clamp(min=0.0))
    lr_ts, lr_ds = _quant_lr(u_s[:, :r] * sr.unsqueeze(0), (v_s[:, :r] * sr.unsqueeze(0)).T)
    if float((res - lr_ds).norm().item()) < 0.999 * err_base and float((y_err - (x_f @ lr_ds.T)).norm().item()) <= y_base * 1.005:
        return lr_ts, lr_ds
    return None, None


def _compute_smoothquant_scales(w_f32: torch.Tensor, x_rms_vec: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gentle AWQ/FWHT scaling (`sq in [0.67, 1.5]`) preserving Hadamard incoherence & OOD GeGLU stability."""
    xr = x_rms_vec.to(device=w_f32.device, dtype=torch.float32).clamp(min=1e-5)
    med = xr.median().clamp(min=1e-5)
    sq = (xr / med).pow(0.20).clamp(0.67, 1.50)
    return sq, 1.0 / sq


@torch.no_grad()
def quantize_vq_gptq_gpu(
    w_f32: torch.Tensor,
    x_rms_vec: torch.Tensor,
    mode_i: int,
    h_mat_hess: Optional[torch.Tensor],
    h_gpu: torch.Tensor,
    bsize: int = V17_BLOCK_SIZE,
    lr_rank: int = 0,
    x_eval: Optional[torch.Tensor] = None,
    is_cb: bool = True,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Native PyTorch Cholesky Block-GPTQ quantizer for VQ8_256 (`mode_i=7`), VQ4_256 (`mode_i=8`), VQ16_256 (`mode_i=9`)."""
    assert mode_i in (7, 8, 9), f"Expected mode_i in (7, 8, 9), got {mode_i}"
    dev = w_f32.device
    do, di = int(w_f32.shape[0]), int(w_f32.shape[1])
    n_blks = di // bsize
    vq_dim = 8 if mode_i == 7 else (4 if mode_i == 8 else 16)
    n_groups = bsize // vq_dim
    lut_np = vqc.VQ8_HALF_LUT if mode_i == 7 else (vqc.VQ4_HALF_LUT if mode_i == 8 else vqc.VQ16_HALF_LUT)
    lut = torch.from_numpy(lut_np).to(device=dev, dtype=torch.float32)
    lut_n2 = (lut * lut).sum(dim=1).view(1, 1, 128)

    sq, inv_s = _compute_smoothquant_scales(w_f32, x_rms_vec)
    w_rot = ((w_f32.float() * sq.unsqueeze(0)).reshape(-1, bsize) @ h_gpu.float()).reshape(do, n_blks, bsize)
    h_blks_rot = _h_to_blks_rot(h_mat_hess, inv_s, h_gpu, bsize)
    u_blk = _build_cholesky_u_blocks(h_blks_rot, n_blks, bsize, dev)

    sc = w_rot.std(dim=-1, unbiased=False).clamp(min=1e-6)  # [do, n_blks]
    w_cur = w_rot.clone()
    codes = torch.empty((do, n_blks, n_groups), device=dev, dtype=torch.uint8)
    units_rot = torch.empty((do, n_blks, bsize), device=dev, dtype=torch.float32)

    for g in range(n_groups):
        g0, g1 = g * vq_dim, (g + 1) * vq_dim
        wg = w_cur[:, :, g0:g1]
        z = wg / sc.unsqueeze(-1)
        dots = torch.einsum("dbv,kv->dbk", z, lut)
        idx = (2.0 * dots.abs() - lut_n2).argmax(dim=-1)
        b_dot = dots.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
        neg = b_dot < 0.0
        codes[:, :, g] = idx.to(torch.uint8) | (neg.to(torch.uint8) << 7)
        sgn = torch.where(neg, -1.0, 1.0).unsqueeze(-1)
        ug = sgn * lut[idx]
        units_rot[:, :, g0:g1] = ug
        qg = ug * sc.unsqueeze(-1)
        if g1 < bsize:
            gain = torch.linalg.solve_triangular(u_blk[:, g0:g1, g0:g1], u_blk[:, g0:g1, g1:], upper=True)
            w_cur[:, :, g1:] -= torch.einsum("dbv,bvr->dbr", wg - qg, gain)

    # Closed-form LS scale refinement + ALS INT8 low-rank + Block-Ridge headers
    u_2d = units_rot.reshape(do, di)
    suu = (units_rot * units_rot).sum(dim=-1).clamp(min=1e-8)
    sc = ((w_rot * units_rot).sum(dim=-1) / suu).clamp(min=1e-6).half().float()

    lr_tuple = None
    w_lr_d = None
    if lr_rank > 0 and x_eval is not None:
        w_b0 = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
        lr_tuple, w_lr_d = _fit_v17_semantic_lr_int8(w_f32, w_b0, x_eval.to(dev), lr_rank)
    if x_eval is not None:
        vx = x_eval[: min(1024, x_eval.shape[0])].to(dev)
        sc, _, _, _, _ = v90.solve_block_ridge_headers(
            w_f32, u_2d, sc, None, h_blks_rot, inv_s, h_gpu, w_lr=w_lr_d, val_x=vx, val_y_target=F.linear(vx.float(), w_f32.float())
        )
    sc = sc.half().float()
    w_eff = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
    if w_lr_d is not None:
        w_eff = w_eff + w_lr_d

    pb = pack_vq_payload(codes.cpu().numpy(), sc.cpu().numpy(), do, di, bsize, mode_i, is_cb=is_cb)
    rec = {
        "do": do, "di": di, "bsize": bsize, "mode_i": mode_i, "is_cb": is_cb,
        "pbytes": pb, "inv_s": inv_s.cpu().numpy().astype("<f4"), "lr_tuple": lr_tuple,
    }
    return rec, w_eff


@torch.no_grad()
def quantize_tern5_gptq_gpu(
    w_f32: torch.Tensor,
    x_rms_vec: torch.Tensor,
    h_mat_hess: Optional[torch.Tensor],
    h_gpu: torch.Tensor,
    bsize: int = V17_BLOCK_SIZE,
    lr_rank: int = 0,
    x_eval: Optional[torch.Tensor] = None,
    is_cb: bool = True,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Native PyTorch Cholesky Block-GPTQ quantizer for 5-trit (`mode_i=1`, `{-1, 0, +1}`)."""
    dev = w_f32.device
    do, di = int(w_f32.shape[0]), int(w_f32.shape[1])
    n_blks = di // bsize
    sq, inv_s = _compute_smoothquant_scales(w_f32, x_rms_vec)
    w_rot = ((w_f32.float() * sq.unsqueeze(0)).reshape(-1, bsize) @ h_gpu.float()).reshape(do, n_blks, bsize)
    h_blks_rot = _h_to_blks_rot(h_mat_hess, inv_s, h_gpu, bsize)
    u_blk = _build_cholesky_u_blocks(h_blks_rot, n_blks, bsize, dev)

    # Iterative Lloyd-Max optimal symmetric ternary scale initialization
    sc = (w_rot.abs().mean(dim=-1) * 1.25).clamp(min=1e-6)
    for _ in range(4):
        mask = w_rot.abs() > (0.5 * sc.unsqueeze(-1))
        cnt = mask.sum(dim=-1)
        sc_new = (w_rot.abs() * mask).sum(dim=-1) / cnt.clamp(min=1)
        sc = torch.where(cnt > 0, sc_new, sc).clamp(min=1e-6)

    w_cur = w_rot.clone()
    trits = torch.empty((do, n_blks, bsize), device=dev, dtype=torch.int8)
    for c in range(bsize):
        wc = w_cur[:, :, c]
        tr = torch.where(wc > 0.5 * sc, 1, torch.where(wc < -0.5 * sc, -1, 0)).to(torch.int8)
        trits[:, :, c] = tr
        qc = tr.float() * sc
        if c + 1 < bsize:
            inv_d = 1.0 / u_blk[:, c, c].clamp(min=1e-12)
            gain = u_blk[:, c, c + 1 :] * inv_d.unsqueeze(-1)  # [n_blks, rem]
            w_cur[:, :, c + 1 :] -= (wc - qc).unsqueeze(-1) * gain.unsqueeze(0)

    units_rot = trits.float()
    u_2d = units_rot.reshape(do, di)
    suu = (units_rot * units_rot).sum(dim=-1).clamp(min=1e-8)
    sc = ((w_rot * units_rot).sum(dim=-1) / suu).clamp(min=1e-6).half().float()

    lr_tuple = None
    w_lr_d = None
    if lr_rank > 0 and x_eval is not None:
        w_b0 = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
        lr_tuple, w_lr_d = _fit_v17_semantic_lr_int8(w_f32, w_b0, x_eval.to(dev), lr_rank)
    if x_eval is not None:
        vx = x_eval[: min(1024, x_eval.shape[0])].to(dev)
        sc, _, _, _, _ = v90.solve_block_ridge_headers(
            w_f32, u_2d, sc, None, h_blks_rot, inv_s, h_gpu, w_lr=w_lr_d, val_x=vx, val_y_target=F.linear(vx.float(), w_f32.float())
        )
    sc = sc.half().float()
    w_eff = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
    if w_lr_d is not None:
        w_eff = w_eff + w_lr_d

    pb = pack_tern5_payload(trits.cpu().numpy(), sc.cpu().numpy(), do, di, bsize, is_cb=is_cb)
    rec = {
        "do": do, "di": di, "bsize": bsize, "mode_i": 1, "is_cb": is_cb,
        "pbytes": pb, "inv_s": inv_s.cpu().numpy().astype("<f4"), "lr_tuple": lr_tuple,
    }
    return rec, w_eff


def _load_safetensors_key_map(snap_dir: Path) -> Dict[str, Path]:
    """Build `{tensor_name: safetensors_path}` index without loading tensor data."""
    idx_file = snap_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        wm = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        return {k: snap_dir / v for k, v in wm.items()}
    key_map: Dict[str, Path] = {}
    for sf in sorted(snap_dir.glob("*.safetensors")):
        with p3.SafetensorsReader(sf) as rdr:
            for k in rdr.hdr.keys():
                if k != "__metadata__":
                    key_map[k] = sf
    return key_map


def _read_vision_tensor_f32(key_map: Dict[str, Path], key: str, readers: Dict[Path, Any]) -> torch.Tensor:
    """Read raw or W4A16-packed tensor from cached HF safetensors as contiguous float32."""
    from safetensors import safe_open

    def _get_f(sf_p: Path):
        if sf_p not in readers:
            readers[sf_p] = safe_open(str(sf_p), framework="pt", device="cpu")
        return readers[sf_p]

    if key in key_map:
        return _get_f(key_map[key]).get_tensor(key).float().contiguous()
    if key.endswith(".weight"):
        stem = key[: -len(".weight")]
        pk, sk = stem + ".weight_packed", stem + ".weight_scale"
        if pk in key_map and sk in key_map:
            wp = _get_f(key_map[pk]).get_tensor(pk)
            ws = _get_f(key_map[sk]).get_tensor(sk)
            mod = v14.W4A16PackedLinear(wp, ws, compute_dtype=torch.float32)
            return mod.dequant_weight().float().contiguous()
    raise KeyError(f"Vision tensor not found in safetensors: {key}")


def _pack_3b_gauss_matrix(
    w_f32: torch.Tensor,
    bsize: int,
    h_gpu: torch.Tensor,
    lib_fq: Any,
    device: torch.device,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Pack `[d_out, d_in]` float32 matrix as `3b_gauss` (`mode_i=6`, FWHT) and return `(pbytes, w_recon_f32)`."""
    do, di = int(w_f32.shape[0]), int(w_f32.shape[1])
    assert di % bsize == 0, f"d_in={di} must be divisible by bsize={bsize}"
    w_dev = w_f32.to(device=device, dtype=torch.float32)
    w_rot = (w_dev.reshape(-1, bsize) @ h_gpu).reshape(do, di)
    if lib_fq is not None:
        pb = v90._c_quant_and_pack_t16c(lib_fq, w_rot, bsize, 6)
        u, sc_t, _ = v90.unpack_tile16_headers_and_units(pb, do, di, bsize, 6, h_gpu)
    else:
        pb, sc_t_cpu, _ = v15._pack_u8_bitplanes_cpu(w_rot.cpu(), bsize, 6)
        sc_t = sc_t_cpu.to(device=device, dtype=torch.float32)
        bt, lts = v15.make_unpack_tables(device, torch.float32)
        u = v15.unpack_planes_to_units(v15.extract_planes_u8(pb, do, di, bsize, 6).to(device), do, bsize, bt, lts[6], 3)
    w_rec = v90.reconstruct_from_headers(u.reshape(do, di), sc_t, None, None, h_gpu)
    return np.ascontiguousarray(pb, dtype=np.uint8), w_rec.cpu()


@torch.no_grad()
def quantize_3b_gauss_gptq_gpu(
    w_f32: torch.Tensor,
    x_rms_vec: torch.Tensor,
    h_mat_hess: Optional[torch.Tensor],
    h_gpu: torch.Tensor,
    bsize: int = 64,
    lr_rank: int = 0,
    x_eval: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], torch.Tensor]:
    """Cholesky Block-GPTQ + SmoothQuant `inv_s` + INT8 ALS low-rank for `3b_gauss` (`mode_i=6`)."""
    dev = h_gpu.device
    w_dev = w_f32.to(device=dev, dtype=torch.float32)
    do, di = int(w_dev.shape[0]), int(w_dev.shape[1])
    assert di % bsize == 0, f"d_in={di} must be divisible by bsize={bsize}"
    n_blks = di // bsize
    n_tiles = (do + 15) // 16
    lv = torch.tensor([-7.430, -5.430, -3.270, -1.270, 1.270, 3.270, 5.430, 7.430], device=dev, dtype=torch.float32)

    sq, inv_s = _compute_smoothquant_scales(w_dev, x_rms_vec)
    w_rot = ((w_dev * sq.unsqueeze(0)).reshape(-1, bsize) @ h_gpu.float()).reshape(do, n_blks, bsize)
    h_blks_rot = _h_to_blks_rot(h_mat_hess, inv_s, h_gpu, bsize)
    u_blk = _build_cholesky_u_blocks(h_blks_rot, n_blks, bsize, dev)

    sc = (0.275 * torch.sqrt((w_rot * w_rot).mean(dim=-1).clamp(min=1e-12))).clamp(min=1e-6)
    for _ in range(4):
        qi0 = (w_rot.unsqueeze(-1) - sc.unsqueeze(-1).unsqueeze(-1) * lv.view(1, 1, 1, 8)).abs().argmin(dim=-1)
        qv0 = lv[qi0]
        sc = ((w_rot * qv0).sum(dim=-1) / (qv0 * qv0).sum(dim=-1).clamp(min=1e-8)).clamp(min=1e-6)
    sc = sc.half().float()

    w_cur = w_rot.clone()
    qi = torch.empty((do, n_blks, bsize), device=dev, dtype=torch.int32)
    units_rot = torch.empty((do, n_blks, bsize), device=dev, dtype=torch.float32)
    for c in range(bsize):
        wc = w_cur[:, :, c]
        idx = (wc.unsqueeze(-1) - sc.unsqueeze(-1) * lv.view(1, 1, 8)).abs().argmin(dim=-1)
        qi[:, :, c] = idx.to(torch.int32)
        uc = lv[idx]
        units_rot[:, :, c] = uc
        qc = uc * sc
        if c + 1 < bsize:
            inv_d = 1.0 / u_blk[:, c, c].clamp(min=1e-12)
            gain = u_blk[:, c, c + 1 :] * inv_d.unsqueeze(-1)
            w_cur[:, :, c + 1 :] -= (wc - qc).unsqueeze(-1) * gain.unsqueeze(0)

    u_2d = units_rot.reshape(do, di)
    suu = (units_rot * units_rot).sum(dim=-1).clamp(min=1e-8)
    sc = ((w_rot * units_rot).sum(dim=-1) / suu).clamp(min=1e-6).half().float()

    lr_tuple = None
    w_lr_d = None
    if lr_rank > 0 and x_eval is not None:
        w_b0 = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
        lr_tuple, w_lr_d = v90._fit_als_lr_int8(w_dev, w_b0, x_eval.to(dev, dtype=torch.float32), lr_rank)
    if x_eval is not None:
        vx = x_eval[: min(1024, x_eval.shape[0])].to(dev, dtype=torch.float32)
        sc, _, _, _, _ = v90.solve_block_ridge_headers(
            w_dev, u_2d, sc, None, h_blks_rot, inv_s, h_gpu, w_lr=w_lr_d, val_x=vx, val_y_target=F.linear(vx, w_dev)
        )
    sc = sc.half().float()
    w_eff = v90.reconstruct_from_headers(u_2d, sc, None, inv_s, h_gpu)
    if w_lr_d is not None:
        w_eff = w_eff + w_lr_d

    nb_m, asym_m = p3.MODE_TO_T16C[6]
    bpr = bsize // 8
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    arr = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
    arr[:, :, :32] = _pack_fp16_scales_le(sc.cpu().numpy(), n_tiles, n_blks)
    qi_pad = np.zeros((n_tiles * 16, n_blks, bsize), dtype=np.uint8)
    qi_pad[:do] = qi.cpu().numpy().astype(np.uint8)
    q_blk = qi_pad.reshape(n_tiles, 16, n_blks, bpr, 8).transpose(0, 2, 3, 1, 4)
    pow2 = (1 << np.arange(7, -1, -1, dtype=np.uint8)).reshape(1, 1, 1, 1, 8)
    for p in range(3):
        packed = (((q_blk >> p) & 1).astype(np.uint8) * pow2).sum(axis=-1).astype(np.uint8)
        s0 = 32 + p * bpr * 16
        arr[:, :, s0 : s0 + bpr * 16] = packed.reshape(n_tiles, n_blks, bpr * 16)
    pb = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint8)
    return pb, inv_s.cpu().numpy().astype("<f4"), lr_tuple, w_eff.cpu()


@torch.no_grad()
def pack_vision_tower_3b_gauss(
    teacher_id: str,
    lib_fq: Any,
    device: torch.device,
) -> Tuple[List[Tuple[str, np.ndarray]], List[Dict[str, Any]], Dict[str, Any]]:
    """Pack 27L Gemma 4 Vision Tower + `embed_vision` via adaptive `4b_lloyd+SVD12 / Q8` (`vis_cos >= 0.975`)."""
    del lib_fq
    return v17v.pack_vision_tower_hybrid(teacher_id, device, _load_safetensors_key_map, _read_vision_tensor_f32)






@torch.no_grad()
def pack_embed_3b_gauss(
    embed_w_cpu: torch.Tensor,
    bsize: int,
    h_gpu: torch.Tensor,
    lib_fq: Any,
    device: torch.device,
    chunk_rows: int = 16384,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Stream-pack `embed_tokens` (`[vocab, d_mod]`) as `3b_gauss` (`mode_i=6`) and return `(emb_pb, emb_eff_cpu_f16)`."""
    vocab_sz, d_mod = int(embed_w_cpu.shape[0]), int(embed_w_cpu.shape[1])
    bt, lts = (None, None) if lib_fq is not None else v15.make_unpack_tables(device, torch.float32)
    pb_chunks: List[np.ndarray] = []
    emb_eff_cpu = torch.empty((vocab_sz, d_mod), dtype=torch.float16, device="cpu")
    for r0 in range(0, vocab_sz, chunk_rows):
        r1 = min(r0 + chunk_rows, vocab_sz)
        wc = embed_w_cpu[r0:r1].to(device=device, dtype=torch.float32)
        w_rot = (wc.reshape(-1, bsize) @ h_gpu).reshape(r1 - r0, d_mod)
        if lib_fq is not None:
            pb_c = v90._c_quant_and_pack_t16c(lib_fq, w_rot, bsize, 6)
            u_c, sc_t, _ = v90.unpack_tile16_headers_and_units(pb_c, r1 - r0, d_mod, bsize, 6, h_gpu)
        else:
            pb_c, sc_c, _ = v15._pack_u8_bitplanes_cpu(w_rot.cpu(), bsize, 6)
            sc_t = sc_c.to(device=device, dtype=torch.float32)
            u_c = v15.unpack_planes_to_units(v15.extract_planes_u8(pb_c, r1 - r0, d_mod, bsize, 6).to(device), r1 - r0, bsize, bt, lts[6], 3)
        pb_chunks.append(np.ascontiguousarray(pb_c, dtype=np.uint8))
        w_rec = v90.reconstruct_from_headers(u_c.reshape(r1 - r0, d_mod), sc_t, None, None, h_gpu)
        emb_eff_cpu[r0:r1].copy_(w_rec.to(torch.float16).cpu())
        del wc, w_rot, sc_t, u_c, w_rec
    emb_pb = np.concatenate(pb_chunks, axis=0)
    return emb_pb, emb_eff_cpu


def compute_mlp_geglu_perm(act_energies_seq: np.ndarray, bsize: int = V17_BLOCK_SIZE) -> np.ndarray:
    """Compute exact GeGLU neuron permutation `pi_l` aligned to `bsize` tiles via `sdc.cluster_spatial_districts`."""
    ff = int(act_energies_seq.shape[1])
    n_blks = ff // bsize
    if n_blks < 2 or act_energies_seq.shape[0] < 2:
        return np.arange(ff, dtype=np.int64)
    n_dist = min(8, max(1, n_blks - 1))
    shared_f = 0.25 if n_blks >= 12 else 0.0
    perm, _, _ = sdc.cluster_spatial_districts(act_energies_seq, n_districts=n_dist, shared_frac=shared_f, block_size=bsize, n_iters=15)
    return np.asarray(perm, dtype=np.int64)


@torch.no_grad()
def forward_v17_q_layer(
    x: torch.Tensor,
    lyr: Dict[str, Any],
    *,
    cfg: Dict[str, Any],
    cs_r: torch.Tensor,
    sn_r: torch.Tensor,
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    kv_cache: Optional[Dict[str, torch.Tensor]] = None,
    pos_offset: int = 0,
) -> torch.Tensor:
    """On-the-fly GPU decode and exact forward of one V17 quantized layer (supports prefill + KV-cached decode)."""
    dev = x.device
    if lyr.get("is_null", False):
        return x.float() * lyr["layer_scalar"].to(dev)
    bsz, slen, _ = x.shape
    is_f = bool(lyr["is_full"])
    nh = int(cfg["nh"])
    nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
    hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
    rot_d = int(round(hd * (cfg["part_g"] if is_f else cfg["part_l"])))
    rep = nh // nkv
    eps = float(cfg["eps"])
    win = int(cfg["window"])
    projs = lyr["projs"]

    def _lin(inp: torch.Tensor, key: str) -> torch.Tensor:
        prec = projs[key]
        cached = prec.get("_gpu_cache")
        if cached is None or cached[0].device != dev:
            w = unpack_v17_proj_weight(prec, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, dev)
            y = F.linear(inp.float(), w)
            del w
            return y
        do, di, bsize, mode_i = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
        sc_t, codes_u8, inv_t, lr_t = cached
        ct = codes_u8.long()
        if mode_i in (7, 8, 9):
            if mode_i == 7:
                lut = lut8_gpu
            elif mode_i == 8:
                lut = lut4_gpu
            else:
                dk = str(dev)
                if dk not in _LUT16_CACHE:
                    _LUT16_CACHE[dk] = torch.from_numpy(vqc.VQ16_HALF_LUT).to(device=dev, dtype=torch.float32)
                lut = _LUT16_CACHE[dk]
            units = (torch.where((ct & 0x80) != 0, -1.0, 1.0).unsqueeze(-1) * lut[ct & 0x7F]).reshape(do, di // bsize, bsize)
        else:
            units = tern5_gpu[ct].reshape(do, di // bsize, -1)[:, :, :bsize].float()
        u_sc = (units * sc_t.float().unsqueeze(-1)).reshape(do, di)
        inp_f = inp.float()
        x_s = (inp_f * inv_t) if inv_t is not None else inp_f
        y = F.linear((x_s.reshape(-1, bsize) @ h_gpu.T).reshape_as(inp_f), u_sc)
        if lr_t is not None:
            su_t, sv_t, ui8_t, vi8_t = lr_t
            y = y + F.linear(F.linear(inp_f, vi8_t.float() * sv_t.unsqueeze(1)), ui8_t.float() * su_t.unsqueeze(1))
        return y

    g_in = lyr["g_in"].to(dev)
    xn = v15.rmsn_fn(x.float(), g_in, eps)
    q_lin = _lin(xn, "self_attn.q_proj")
    k_lin = _lin(xn, "self_attn.k_proj")
    q = v15.apply_rope_tensor(v15.rmsn_fn(q_lin.view(bsz, slen, nh, hd), lyr["g_qn"].to(dev), eps), cs_r[pos_offset : pos_offset + slen], sn_r[pos_offset : pos_offset + slen], rot_d, hd).transpose(1, 2)
    k = v15.apply_rope_tensor(v15.rmsn_fn(k_lin.view(bsz, slen, nkv, hd), lyr["g_kn"].to(dev), eps), cs_r[pos_offset : pos_offset + slen], sn_r[pos_offset : pos_offset + slen], rot_d, hd).transpose(1, 2)
    if is_f and cfg["k_eq_v"]:
        v = v15.rmsn_fn(k_lin.view(bsz, slen, nkv, hd), None, eps).transpose(1, 2)
    else:
        v_lin = _lin(xn, "self_attn.v_proj")
        v = v15.rmsn_fn(v_lin.view(bsz, slen, nkv, hd), None, eps).transpose(1, 2)

    if kv_cache is not None:
        if "k" in kv_cache:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)

    k_rep = k.repeat_interleave(rep, dim=1)
    v_rep = v.repeat_interleave(rep, dim=1)
    if slen == 1:
        if (not is_f) and k_rep.shape[2] > win:
            k_rep = k_rep[:, :, -win:, :]
            v_rep = v_rep[:, :, -win:, :]
        ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False, scale=1.0)
    elif (not is_f) and (k_rep.shape[2] > win or pos_offset > 0):
        q_pos = torch.arange(pos_offset, pos_offset + slen, device=dev)[:, None]
        k_start = pos_offset + slen - k_rep.shape[2]
        k_pos = torch.arange(k_start, pos_offset + slen, device=dev)[None, :]
        mask = (q_pos >= k_pos) & ((q_pos - k_pos) < win)
        ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask, scale=1.0)
    else:
        ctx = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=1.0)

    if kv_cache is not None:
        if (not is_f) and k.shape[2] > win:
            kv_cache["k"] = k[:, :, -win:, :].contiguous()
            kv_cache["v"] = v[:, :, -win:, :].contiguous()
        else:
            kv_cache["k"] = k
            kv_cache["v"] = v

    o_lin = _lin(ctx.transpose(1, 2).contiguous().view(bsz, slen, nh * hd), "self_attn.o_proj")
    xm = x.float() + v15.rmsn_fn(o_lin, lyr["g_pa"].to(dev), eps)
    xf = v15.rmsn_fn(xm, lyr["g_pf"].to(dev), eps)
    act = F.gelu(_lin(xf, "mlp.gate_proj"), approximate="tanh") * _lin(xf, "mlp.up_proj")
    d_lin = _lin(act, "mlp.down_proj")
    return (xm + v15.rmsn_fn(d_lin, lyr["g_pff"].to(dev), eps)) * lyr["layer_scalar"].to(dev)


@torch.no_grad()
def evaluate_v17_val(
    q_layers: List[Dict[str, Any]],
    emb_eff_gpu: torch.Tensor,
    fn_w_gpu: torch.Tensor,
    val_data: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    post60_adp: Optional[nn.Module] = None,
    batch_size: int = 4,
) -> Dict[str, float]:
    """Evaluate exact val_nll, val_ppl, and val_top1_agree on the held-out validation split."""
    dev = emb_eff_gpu.device
    iv = val_data["input_ids"]
    t1_all = val_data["top1"]
    n_val, sv = int(iv.shape[0]), int(iv.shape[1])
    vocab_sz = int(cfg["vocab_size"])
    cs_s, sn_s = v15.make_rope_tables(sv, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = v15.make_rope_tables(sv, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    ce_sum = 0.0
    kl_sum = 0.0
    kl_batches = 0
    tok_cnt = 0
    ag_hits = 0
    has_tk = ("topk_idx" in val_data) and ("topk_prob" in val_data)
    for b0 in range(0, n_val, batch_size):
        b1 = min(b0 + batch_size, n_val)
        xb = iv[b0:b1].to(dev, dtype=torch.long)
        t1 = t1_all[b0:b1].to(dev, dtype=torch.long)
        h = (F.embedding(xb, emb_eff_gpu) * cfg["escale"]).float()
        for lyr in q_layers:
            cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
            h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu)
        hn = v15.rmsn_fn(h, fn_w_gpu, cfg["eps"])
        if post60_adp is not None:
            dh, _ = post60_adp(hn)
            hn = hn + dh.float()
        lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
        ag_hits += int((lgs.argmax(dim=-1) == t1).sum().item())
        ce_sum += float(F.cross_entropy(lgs[:, :-1].reshape(-1, vocab_sz), xb[:, 1:].reshape(-1), reduction="sum").item())
        tok_cnt += int((b1 - b0) * (sv - 1))
        if has_tk:
            tk_i = val_data["topk_idx"][b0:b1].to(dev, dtype=torch.long)
            tk_p = val_data["topk_prob"][b0:b1].to(dev, dtype=torch.float32)
            kl_sum += float(v15.compute_topk_kl_with_tail(lgs, tk_i, tk_p, softcap=None, temp=1.0).item()) * (b1 - b0)
            kl_batches += (b1 - b0)
    nll = ce_sum / max(1, tok_cnt)
    out_m = {
        "val_nll": round(nll, 4),
        "val_ppl": round(math.exp(min(20.0, nll)), 3),
        "val_top1_agree": round(ag_hits / max(1, n_val * sv), 4),
    }
    if kl_batches > 0:
        out_m["val_kl"] = round(kl_sum / kl_batches, 4)
    return out_m


def _forward_v17_qat_layer(
    x: torch.Tensor,
    lyr: Dict[str, Any],
    *,
    cfg: Dict[str, Any],
    cs_r: torch.Tensor,
    sn_r: torch.Tensor,
    h_dt: torch.Tensor,
    luts_dt: Dict[int, torch.Tensor],
    dt: torch.dtype,
) -> torch.Tensor:
    """Differentiable FP16-STE block-scale + FP32-norm forward of one V17 layer (Tensor Core BF16/FP32)."""
    qn = lyr["_qat_norms"]
    if lyr.get("is_null", False):
        return x.float() * qn["layer_scalar"]
    bsz, slen, _ = x.shape
    is_f = bool(lyr["is_full"])
    nh = int(cfg["nh"])
    nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
    hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
    rot_d = int(round(hd * (cfg["part_g"] if is_f else cfg["part_l"])))
    rep = nh // nkv
    eps = float(cfg["eps"])
    win = int(cfg["window"])
    projs = lyr["projs"]

    def _lin_q(inp: torch.Tensor, key: str) -> torch.Tensor:
        prec = projs[key]
        do, di, bsize, mode_i = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
        n_blks = di // bsize
        sc_t, codes_u8, inv_t, _ = prec["_gpu_cache"]
        with torch.no_grad():
            if mode_i in (7, 8, 9):
                ct_i = (codes_u8 & 0x7F).to(torch.int32)
                sgn = torch.where((codes_u8 & 0x80) != 0, -1.0, 1.0).to(dt).unsqueeze(-1)
                units = (sgn * luts_dt[mode_i][ct_i]).reshape(do, n_blks, bsize)
            else:
                units = luts_dt[1][codes_u8.to(torch.int32)].reshape(do, n_blks, -1)[:, :, :bsize]
            u_sc = (units * sc_t.to(dt).unsqueeze(-1)).reshape(do, di)
            del units
        inp_dt = inp.to(dt)
        x_s = (inp_dt * inv_t.to(dt)) if inv_t is not None else inp_dt
        x_rot = (x_s.reshape(-1, bsize) @ h_dt.T).reshape_as(inp_dt)
        y = F.linear(x_rot, u_sc).float()
        del u_sc
        if "_qat_u" in prec:
            u_q = _sym_i8_ste(prec["_qat_u"]).to(dt)
            v_q = _sym_i8_ste(prec["_qat_v"]).to(dt)
            y = y + F.linear(F.linear(inp_dt, v_q), u_q).float()
        return y

    xn = v15.rmsn_fn(x.float(), qn["g_in"], eps)
    q_lin = _lin_q(xn, "self_attn.q_proj")
    k_lin = _lin_q(xn, "self_attn.k_proj")
    q = v15.apply_rope_tensor(v15.rmsn_fn(q_lin.view(bsz, slen, nh, hd), qn["g_qn"], eps), cs_r[:slen], sn_r[:slen], rot_d, hd).transpose(1, 2).to(dt)
    k = v15.apply_rope_tensor(v15.rmsn_fn(k_lin.view(bsz, slen, nkv, hd), qn["g_kn"], eps), cs_r[:slen], sn_r[:slen], rot_d, hd).transpose(1, 2).to(dt)
    v_src = k_lin if (is_f and cfg["k_eq_v"]) else _lin_q(xn, "self_attn.v_proj")
    v = v15.rmsn_fn(v_src.view(bsz, slen, nkv, hd), None, eps).transpose(1, 2).to(dt)
    sw_mask = None
    if (not is_f) and slen > win:
        qp = torch.arange(slen, device=x.device)[:, None]
        kp = torch.arange(slen, device=x.device)[None, :]
        sw_mask = (qp >= kp) & ((qp - kp) < win)
    ctx = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=sw_mask, is_causal=(sw_mask is None), scale=1.0)
    o_lin = _lin_q(ctx.transpose(1, 2).contiguous().view(bsz, slen, nh * hd), "self_attn.o_proj")
    xm = x.float() + v15.rmsn_fn(o_lin, qn["g_pa"], eps)
    xf = v15.rmsn_fn(xm, qn["g_pf"], eps)
    act = F.gelu(_lin_q(xf, "mlp.gate_proj"), approximate="tanh") * _lin_q(xf, "mlp.up_proj")
    return (xm + v15.rmsn_fn(_lin_q(act, "mlp.down_proj"), qn["g_pff"], eps)) * qn["layer_scalar"]


def train_stage1_5_e2e_scale_norm_qat(
    q_layers: List[Dict[str, Any]],
    emb_eff_gpu: torch.Tensor,
    fn_w_gpu: torch.Tensor,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    qat_steps: int = 120,
    lr: float = 6e-4,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Stage 1.5 E2E Logit-KL (T=1.0) + L29/L59 Cosine healing of STE-INT8 Low-Rank adapters, RMSNorms & layer_scalars."""
    if qat_steps <= 0:
        return fn_w_gpu, {"skipped": True}
    dev = emb_eff_gpu.device
    prepare_v17_gpu_cache(q_layers, dev)
    base_ev = evaluate_v17_val(q_layers, emb_eff_gpu, fn_w_gpu, val_data, cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu)
    print(f"[V17 Stage 1.5 Pre-QAT Val] {base_ev}", flush=True)

    dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    h_dt = h_gpu.to(device=dev, dtype=dt)
    lut16_dt = torch.from_numpy(vqc.VQ16_HALF_LUT).to(device=dev, dtype=dt)
    luts_dt = {1: tern5_gpu.to(dt), 7: lut8_gpu.to(dt), 8: lut4_gpu.to(dt), 9: lut16_dt}

    fn_p = nn.Parameter(fn_w_gpu.detach().float().clone())
    norm_params: List[torch.Tensor] = [fn_p]
    lr_params: List[torch.Tensor] = []
    orig_norms: List[Dict[str, torch.Tensor]] = []
    orig_lrs: List[Dict[str, Optional[tuple]]] = []
    for lyr in q_layers:
        nks = ("layer_scalar",) if lyr.get("is_null", False) else ("g_in", "g_pa", "g_pf", "g_pff", "g_qn", "g_kn", "layer_scalar")
        orig_norms.append({k: lyr[k].detach().cpu().clone() for k in nks})
        orig_lrs.append({pk: pr.get("lr_tuple") for pk, pr in lyr["projs"].items()})
        lyr["_qat_norms"] = {k: nn.Parameter(lyr[k].detach().to(dev, dtype=torch.float32).clone()) for k in nks}
        norm_params.extend(lyr["_qat_norms"].values())
        for pr in lyr["projs"].values():
            _, _, _, lr_t = pr["_gpu_cache"]
            if lr_t is not None:
                su_t, sv_t, ui8_t, vi8_t = lr_t
                pr["_qat_u"] = nn.Parameter((ui8_t.float() * su_t.unsqueeze(1)).detach().clone())
                pr["_qat_v"] = nn.Parameter((vi8_t.float() * sv_t.unsqueeze(1)).detach().clone())
                lr_params.extend([pr["_qat_u"], pr["_qat_v"]])
    all_params = norm_params + lr_params

    def _push_params_to_eval() -> torch.Tensor:
        with torch.no_grad():
            for lyr in q_layers:
                for k, p in lyr["_qat_norms"].items():
                    lyr[k] = p.detach().cpu()
                for pr in lyr["projs"].values():
                    sc_t, ct, it, lt = pr["_gpu_cache"]
                    if "_qat_u" in pr:
                        uf, vf = pr["_qat_u"].detach(), pr["_qat_v"].detach()
                        su = (uf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
                        sv = (vf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
                        lt = (su, sv, torch.clamp(torch.round(uf / su[:, None]), -127, 127).to(torch.int8), torch.clamp(torch.round(vf / sv[:, None]), -127, 127).to(torch.int8))
                    pr["_gpu_cache"] = (sc_t, ct, it, lt)
            return fn_p.detach().clone()

    opt = torch.optim.AdamW(
        [
            {"params": lr_params, "lr": lr, "weight_decay": 1e-2},
            {"params": norm_params, "lr": lr * 0.4, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, qat_steps), eta_min=lr * 0.1)
    n_tr, sv = int(train_data["input_ids"].shape[0]), int(train_data["input_ids"].shape[1])
    vocab_sz = int(cfg["vocab_size"])
    cs_s, sn_s = v15.make_rope_tables(sv, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = v15.make_rope_tables(sv, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)
    vram_gb = (torch.cuda.get_device_properties(dev).total_memory / (1024**3)) if dev.type == "cuda" else 0.0
    mbs = min(2 if vram_gb >= 34.0 else 1, n_tr)
    g_acc = 2
    best_ev = dict(base_ev)
    best_score = float(base_ev.get("val_kl", base_ev["val_nll"])) + 0.25 * float(base_ev["val_nll"])
    best_snap: Optional[Tuple[torch.Tensor, List[Dict[str, torch.Tensor]], List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]]]] = None
    eval_every = max(1, qat_steps // 6)
    t0 = time.time()

    for step in range(1, qat_steps + 1):
        opt.zero_grad()
        kl_s = ce_s = cs_loss_s = 0.0
        for _ in range(g_acc):
            idx = torch.randint(0, n_tr, (mbs,))
            xb = train_data["input_ids"][idx].to(dev, dtype=torch.long)
            tk_i = train_data["topk_idx"][idx].to(dev, dtype=torch.long)
            tk_p = train_data["topk_prob"][idx].to(dev, dtype=torch.float32)
            h = (F.embedding(xb, emb_eff_gpu) * cfg["escale"]).float().detach().requires_grad_(True)
            h29_q = h
            for lyr in q_layers:
                cr, sr = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                h = grad_ckpt(_forward_v17_qat_layer, h, lyr, cfg=cfg, cs_r=cr, sn_r=sr, h_dt=h_dt, luts_dt=luts_dt, dt=dt, use_reentrant=False)
                if int(lyr["layer_idx"]) == 29:
                    h29_q = h
            hn = v15.rmsn_fn(h, fn_p, cfg["eps"])
            lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            kl = v15.compute_topk_kl_with_tail(lgs, tk_i, tk_p, softcap=None, temp=1.0)
            ce = F.cross_entropy(lgs[:, :-1].reshape(-1, vocab_sz), xb[:, 1:].reshape(-1)) if sv > 1 else kl * 0.0
            c_loss = kl * 0.0
            if "h_29" in train_data and "h_59" in train_data:
                t29 = train_data["h_29"][idx].to(dev, dtype=torch.float32)
                t59 = train_data["h_59"][idx].to(dev, dtype=torch.float32)
                c_loss = (2.0 - F.cosine_similarity(h29_q, t29, dim=-1).mean() - F.cosine_similarity(h, t59, dim=-1).mean())
            ((kl + 0.10 * ce + 0.50 * c_loss) / float(g_acc)).backward()
            del lgs
            kl_s += float(kl.item()) / g_acc
            ce_s += float(ce.item()) / g_acc
            cs_loss_s += float(c_loss.item()) / g_acc
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % eval_every == 0 or step == qat_steps:
            print(f"[V17 Stage 1.5 QAT] step={step}/{qat_steps} kl={kl_s:.4f} ce={ce_s:.4f} cos_pen={cs_loss_s:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if step % eval_every == 0 or step == qat_steps:
            fn_cand = _push_params_to_eval()
            ev = evaluate_v17_val(q_layers, emb_eff_gpu, fn_cand, val_data, cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu)
            print(f"[V17 Stage 1.5 Val @ {step}] {ev}", flush=True)
            cand_score = float(ev.get("val_kl", ev["val_nll"])) + 0.25 * float(ev["val_nll"])
            if cand_score < best_score and ev["val_nll"] <= base_ev["val_nll"]:
                best_score = cand_score
                best_ev = dict(ev)
                best_snap = (
                    fn_cand.detach().cpu().clone(),
                    [{k: p.detach().cpu().clone() for k, p in lyr["_qat_norms"].items()} for lyr in q_layers],
                    [{pk: (pr["_qat_u"].detach().cpu().clone(), pr["_qat_v"].detach().cpu().clone()) for pk, pr in lyr["projs"].items() if "_qat_u" in pr} for lyr in q_layers],
                )

    for lyr in q_layers:
        lyr.pop("_qat_norms", None)
        for pr in lyr["projs"].values():
            pr.pop("_qat_u", None)
            pr.pop("_qat_v", None)
    accepted = best_snap is not None
    if accepted and best_snap is not None:
        fn_best_cpu, norms_best, lrs_best = best_snap
        for lyr, nd, ld in zip(q_layers, norms_best, lrs_best):
            for k, v in nd.items():
                lyr[k] = v
            for pk, (u_cpu, v_cpu) in ld.items():
                update_v17_proj_lr(lyr["projs"][pk], u_cpu.to(dev), v_cpu.to(dev))
        fn_out = fn_best_cpu.to(device=dev, dtype=torch.float32)
    else:
        for lyr, nd, ld in zip(q_layers, orig_norms, orig_lrs):
            for k, v in nd.items():
                lyr[k] = v
            for pk, pr in lyr["projs"].items():
                pr["lr_tuple"] = ld[pk]
                sc_t, ct, it, _ = pr["_gpu_cache"]
                lt0 = None
                if ld[pk] is not None:
                    su0, sv0, u0, v0 = ld[pk]
                    lt0 = (torch.from_numpy(su0).to(dev), torch.from_numpy(sv0).to(dev), torch.from_numpy(u0).to(dev), torch.from_numpy(v0).to(dev))
                pr["_gpu_cache"] = (sc_t, ct, it, lt0)
        fn_out = fn_w_gpu
    print(f"[V17 Stage 1.5 Gate] base={base_ev} best={best_ev} accepted={accepted}", flush=True)
    return fn_out, {"base": base_ev, "best": best_ev, "accepted": accepted, "steps": qat_steps, "elapsed_s": round(time.time() - t0, 1)}


def _has_loop_degeneracy(txt: str) -> bool:
    """Detect greedy single-token, character, or bigram collapse without prompt-specific rules."""
    s = txt.strip()
    if not s or "//////" in s or "<|channel><|channel>" in s:
        return True
    for ch_run in ("00000000", "........", "--------", "========", "________"):
        if ch_run in s:
            return True
    words = s.split()
    if len(words) >= 4:
        run = 1
        for i in range(1, len(words)):
            if words[i].lower() == words[i - 1].lower():
                run += 1
                if run >= 4:
                    return True
            else:
                run = 1
        for i in range(len(words) - 5):
            bg = (words[i].lower(), words[i + 1].lower())
            if (words[i + 2].lower(), words[i + 3].lower()) == bg and (words[i + 4].lower(), words[i + 5].lower()) == bg:
                return True
    return False


def _encode_gemma4_chat_ids(tokenizer: Any, prompt: str) -> Tuple[List[int], set]:
    """Encode Gemma 4 chat prompt guaranteeing `<bos>` (id=2) attention sink at pos 0 and `<turn|>` (106) stop."""
    ids = [int(x) for x in tokenizer.encode(v15.format_gemma4_chat_prompt(prompt), add_special_tokens=True)]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        bos_id = 2
    if (not ids) or ids[0] != int(bos_id):
        ids = [int(bos_id)] + ids
    stop_ids = {int(getattr(tokenizer, "eos_token_id", None) or 1), 1}
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids("<turn|>")
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(int(tid))
    else:
        stop_ids.add(106)
    return ids, stop_ids


@torch.no_grad()
def greedy_generate_v17_kv(
    q_layers: List[Dict[str, Any]],
    emb_eff_gpu: torch.Tensor,
    fn_w_gpu: torch.Tensor,
    cfg: Dict[str, Any],
    tokenizer: Any,
    prompts: Sequence[str],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    max_new_tokens: int = 24,
    post60_adp: Optional[nn.Module] = None,
) -> List[Dict[str, Any]]:
    """Fast KV-cached greedy generation through all 60 quantized V17 layers."""
    dev = emb_eff_gpu.device
    max_ctx = 512
    cs_s, sn_s = v15.make_rope_tables(max_ctx, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = v15.make_rope_tables(max_ctx, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    out_rows: List[Dict[str, Any]] = []
    for p in prompts:
        ids, stop_ids = _encode_gemma4_chat_ids(tokenizer, p)
        caches = [{} for _ in q_layers]
        inp_p = torch.tensor([ids], device=dev, dtype=torch.long)
        h = (F.embedding(inp_p, emb_eff_gpu) * cfg["escale"]).float()
        for li, lyr in enumerate(q_layers):
            cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
            h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu, kv_cache=caches[li], pos_offset=0)
        cur_pos = len(ids)
        gen_ids: List[int] = []
        for _ in range(max_new_tokens):
            hn = v15.rmsn_fn(h[:, -1:, :], fn_w_gpu, cfg["eps"])
            if post60_adp is not None:
                dh, _ = post60_adp(hn)
                hn = hn + dh.float()
            lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            nxt = int(lgs.argmax(dim=-1).item())
            gen_ids.append(nxt)
            if nxt in stop_ids or cur_pos + 1 >= max_ctx:
                break
            tok_t = torch.tensor([[nxt]], device=dev, dtype=torch.long)
            h = (F.embedding(tok_t, emb_eff_gpu) * cfg["escale"]).float()
            for li, lyr in enumerate(q_layers):
                cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu, kv_cache=caches[li], pos_offset=cur_pos)
            cur_pos += 1
        out_rows.append({"prompt": p, "output": tokenizer.decode(gen_ids, skip_special_tokens=False), "tokens": len(gen_ids)})
    return out_rows


@torch.no_grad()
def greedy_generate_v17_split_reality(
    q_layers: List[Dict[str, Any]],
    emb_eff_gpu: torch.Tensor,
    fn_w_gpu: torch.Tensor,
    cfg: Dict[str, Any],
    tokenizer: Any,
    prompts: Sequence[str],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    *,
    max_new_tokens: int = 32,
    split_margin: float = 1.5,
    split_entropy_min: float = 0.35,
    merge_cos_thresh: float = 0.94,
    split_max_steps: int = 5,
    post60_adp: Optional[nn.Module] = None,
) -> List[Dict[str, Any]]:
    """Exact GPU mirror of `split_reality.rs` (Bifurcated K=2 + L29 ResonanceMerge + Action Collapse)."""
    dev = emb_eff_gpu.device
    eos_id = getattr(tokenizer, "eos_token_id", None) or 1
    max_ctx = 512
    cs_s, sn_s = v15.make_rope_tables(max_ctx, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = v15.make_rope_tables(max_ctx, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    def _step_one(tok_id: int, pos: int, caches: List[Dict[str, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        tok_t = torch.tensor([[tok_id]], device=dev, dtype=torch.long)
        h = (F.embedding(tok_t, emb_eff_gpu) * cfg["escale"]).float()
        h29 = h
        for li, lyr in enumerate(q_layers):
            cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
            h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu, kv_cache=caches[li], pos_offset=pos)
            if int(lyr["layer_idx"]) == 29 or li == len(q_layers) // 2:
                h29 = h[:, -1, :].clone()
        hn = v15.rmsn_fn(h[:, -1:, :], fn_w_gpu, cfg["eps"])
        if post60_adp is not None:
            dh, _ = post60_adp(hn)
            hn = hn + dh.float()
        lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])[0, 0]
        return lgs, h29[0]

    def _geom(lgs: torch.Tensor) -> Tuple[int, int, float, float, float, float]:
        topv, topi = torch.topk(lgs, k=2)
        lsm = F.log_softmax(lgs, dim=-1)
        probs = lsm.exp()
        ent = float(-(probs * lsm).sum().clamp(min=0.0).item())
        return int(topi[0].item()), int(topi[1].item()), float((topv[0] - topv[1]).item()), float(lsm[topi[0]].item()), float(lsm[topi[1]].item()), ent

    def _branch_score(toks: List[int], lps: List[float], ents: List[float], margs: List[float]) -> float:
        n = max(1, len(toks))
        rep = 0
        if len(toks) >= 3:
            for i in range(1, len(toks)):
                if toks[i] == toks[i - 1] or (i >= 2 and toks[i] == toks[i - 2]):
                    rep += 1
        rep_r = rep / float(max(1, len(toks) - 1)) if len(toks) >= 3 else 0.0
        return (sum(lps) / n) - 0.45 * (sum(ents) / n) + 0.12 * (sum(min(m, 6.0) for m in margs) / n) - 1.75 * rep_r

    out_rows: List[Dict[str, Any]] = []
    for p in prompts:
        ids, stop_ids = _encode_gemma4_chat_ids(tokenizer, p)
        caches = [{} for _ in q_layers]
        inp_p = torch.tensor([ids], device=dev, dtype=torch.long)
        h = (F.embedding(inp_p, emb_eff_gpu) * cfg["escale"]).float()
        for li, lyr in enumerate(q_layers):
            cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
            h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu, kv_cache=caches[li], pos_offset=0)
        hn = v15.rmsn_fn(h[:, -1:, :], fn_w_gpu, cfg["eps"])
        if post60_adp is not None:
            dh, _ = post60_adp(hn)
            hn = hn + dh.float()
        lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])[0, 0]
        cur_pos = len(ids)
        gen_ids: List[int] = []
        split_done = False
        split_info: Optional[Dict[str, Any]] = None

        while len(gen_ids) < max_new_tokens and cur_pos + 1 < max_ctx:
            t1, t2, margin, lp1, lp2, ent = _geom(lgs)
            if (not split_done) and margin < split_margin and ent >= split_entropy_min and (t1 not in stop_ids):
                split_done = True
                c_plus = [{k: v.clone() for k, v in c.items()} for c in caches]
                c_minus = [{k: v.clone() for k, v in c.items()} for c in caches]
                tp, lp_p, ep_p, mp_p = [t1], [lp1], [ent], [margin]
                tm, lp_m, ep_m, mp_m = [t2], [lp2], [ent], [0.0]
                streak, last_cos, reason = 0, 0.0, "BudgetCap"
                pos_s = cur_pos
                lg_p, lg_m = lgs, lgs
                for _st in range(1, split_max_steps):
                    lg_p, h29_p = _step_one(tp[-1], pos_s, c_plus)
                    lg_m, h29_m = _step_one(tm[-1], pos_s, c_minus)
                    pos_s += 1
                    nt_p, _, nm_p, nlp_p, _, ne_p = _geom(lg_p)
                    nt_m, _, nm_m, nlp_m, _, ne_m = _geom(lg_m)
                    tp.append(nt_p); lp_p.append(nlp_p); ep_p.append(ne_p); mp_p.append(nm_p)
                    tm.append(nt_m); lp_m.append(nlp_m); ep_m.append(ne_m); mp_m.append(nm_m)
                    last_cos = float(F.cosine_similarity(h29_p.unsqueeze(0), h29_m.unsqueeze(0), dim=-1).item())
                    streak = streak + 1 if last_cos >= merge_cos_thresh else 0
                    if streak >= 2:
                        reason = "ResonanceMerge"
                        break
                    if nt_p in stop_ids and nt_m in stop_ids:
                        reason = "EndOfThought"
                        break
                sp = _branch_score(tp, lp_p, ep_p, mp_p)
                sm = _branch_score(tm, lp_m, ep_m, mp_m)
                win_minus = sm > sp
                win_toks = tm if win_minus else tp
                caches = c_minus if win_minus else c_plus
                lgs = lg_m if win_minus else lg_p
                split_info = {
                    "fork_pos": cur_pos, "winner": "Counterfactual" if win_minus else "Constructive",
                    "reason": reason, "overturned": win_minus, "steps": len(win_toks),
                    "s_plus": round(sp, 4), "s_minus": round(sm, 4), "l29_cos": round(last_cos, 4),
                    "r_plus": tokenizer.decode(tp, skip_special_tokens=False),
                    "r_minus": tokenizer.decode(tm, skip_special_tokens=False),
                }
                for wt in win_toks[: max_new_tokens - len(gen_ids)]:
                    gen_ids.append(wt)
                    if wt in stop_ids:
                        break
                cur_pos = pos_s
                if gen_ids[-1] in stop_ids or len(gen_ids) >= max_new_tokens:
                    break
                lgs, _ = _step_one(gen_ids[-1], cur_pos, caches)
                cur_pos += 1
                continue

            gen_ids.append(t1)
            if t1 in stop_ids or len(gen_ids) >= max_new_tokens:
                break
            lgs, _ = _step_one(t1, cur_pos, caches)
            cur_pos += 1

        out_rows.append({
            "prompt": p, "output": tokenizer.decode(gen_ids, skip_special_tokens=False),
            "tokens": len(gen_ids), "split_reality": split_info,
        })
    return out_rows


def pack_v17_t16c(
    q_layers: List[Dict[str, Any]],
    final_norm_w: torch.Tensor,
    emb_pb: np.ndarray,
    cfg: Dict[str, Any],
    out_path: Path,
    *,
    vis_norms: Sequence[Tuple[str, np.ndarray]] = (),
    vis_mats: Sequence[Dict[str, Any]] = (),
    ee_norm_path: Optional[Path] = None,
    bsize: int = V17_BLOCK_SIZE,
) -> Tuple[int, int, int]:
    """Stream-export V17 `.t16c` (LM norms + Vision norms + EE norm + Embed + 56L LM + Vision mats) and verify."""
    norms: List[Tuple[str, np.ndarray]] = [("model.language_model.norm.weight", final_norm_w.detach().float().cpu().numpy().astype("<f4"))]
    for lyr in q_layers:
        pfx = f"model.language_model.layers.{lyr['layer_idx']}"
        if lyr.get("is_null", False):
            norms.append((f"{pfx}.layer_scalar", lyr["layer_scalar"].detach().float().cpu().numpy().astype("<f4").reshape((1,))))
            continue
        norms.extend([
            (f"{pfx}.input_layernorm.weight", lyr["g_in"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.post_attention_layernorm.weight", lyr["g_pa"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.pre_feedforward_layernorm.weight", lyr["g_pf"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.post_feedforward_layernorm.weight", lyr["g_pff"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.self_attn.q_norm.weight", lyr["g_qn"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.self_attn.k_norm.weight", lyr["g_kn"].detach().float().cpu().numpy().astype("<f4")),
            (f"{pfx}.layer_scalar", lyr["layer_scalar"].detach().float().cpu().numpy().astype("<f4").reshape((1,))),
        ])
    norms.extend(vis_norms)
    if ee_norm_path is not None and ee_norm_path.is_file():
        from safetensors.torch import load_file as load_sf
        ee_sd = load_sf(str(ee_norm_path))
        for k_ee, v_ee in ee_sd.items():
            out_k = "model.language_model.early_exit_l29_norm.weight" if k_ee == "norm.weight" else k_ee
            norms.append((out_k, v_ee.float().cpu().numpy().astype("<f4")))

    n_lm_mats = 1 + sum(len(lyr["projs"]) for lyr in q_layers)
    n_total_mats = n_lm_mats + len(vis_mats)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".t16c.tmp")
    with open(tmp_path, "wb") as fp:
        fp.write(struct.pack("<4s5I", p3.T16C_MAGIC, p3.T16C_VERSION, p3.ARCH_FLAGS, len(norms), n_total_mats, 0))
        pos = 24
        for nk, arr in norms:
            nb = nk.encode("utf-8")
            a_f32 = np.ascontiguousarray(arr, dtype="<f4").ravel()
            fp.write(struct.pack("<H", len(nb)))
            fp.write(nb)
            fp.write(struct.pack("<I", int(a_f32.size)))
            fp.write(a_f32.tobytes())
            pos += 2 + len(nb) + 4 + int(a_f32.size) * 4

        emb_nb, emb_asym = p3.MODE_TO_T16C[6]
        pos = p3._write_mat_record(
            fp, pos, "model.language_model.embed_tokens.weight",
            int(cfg["vocab_size"]), int(cfg["d_mod"]), bsize,
            emb_nb, emb_asym, True, emb_pb, None, None,
        )
        for lyr in q_layers:
            pfx = f"model.language_model.layers.{lyr['layer_idx']}"
            for pname, prec in lyr["projs"].items():
                nb_base, asym = p3.MODE_TO_T16C[int(prec["mode_i"])]
                nb_out = nb_base | (p3.T16C_COLBLOCK_BIT if prec.get("is_cb", False) else 0)
                pos = p3._write_mat_record(
                    fp, pos, f"{pfx}.{pname}.weight",
                    int(prec["do"]), int(prec["di"]), int(prec["bsize"]),
                    nb_out, asym, True, prec["pbytes"], prec.get("inv_s"), prec.get("lr_tuple"),
                )
        for vm in vis_mats:
            if "n_bits" in vm:
                nb_base, asym = int(vm["n_bits"]), bool(vm.get("is_asym", False))
            else:
                nb_base, asym = p3.MODE_TO_T16C[int(vm["mode_i"])]
            nb_out = nb_base | (p3.T16C_COLBLOCK_BIT if vm.get("is_cb", False) else 0)
            pos = p3._write_mat_record(
                fp, pos, str(vm["name"]),
                int(vm["do"]), int(vm["di"]), int(vm["bsize"]),
                nb_out, asym, bool(vm.get("has_fwht", True)), vm["pbytes"], vm.get("inv_s"), vm.get("lr_tuple"),
            )
        fp.flush()
    os.replace(tmp_path, out_path)
    ver = sdc.verify_t16c_file(out_path)
    return int(ver["n_norms"]), int(ver["n_mats"]), int(ver["bytes"])


def _extract_cfg_from_json(cfg_path: Path) -> Dict[str, Any]:
    """Parse Gemma 4 `config.json` directly into V17 `cfg` without loading 18+ GiB teacher weights."""
    root = json.loads(cfg_path.read_text(encoding="utf-8"))
    tc = root.get("text_config", root) or {}
    lt = list(tc["layer_types"])
    n_layers = int(tc.get("num_hidden_layers") or len(lt))
    rp = tc.get("rope_parameters") or {}
    rp_f, rp_s = rp.get("full_attention") or {}, rp.get("sliding_attention") or {}
    d_mod = int(tc["hidden_size"])
    hd_s = int(tc.get("head_dim") or 256)
    hd_f = int(tc.get("global_head_dim") or 512)
    sc_val = tc.get("final_logit_softcapping", 30.0)
    return {
        "d_mod": d_mod, "n_layers": n_layers, "ff": int(tc["intermediate_size"]),
        "nh": int(tc.get("num_attention_heads") or 32), "nkv_s": int(tc.get("num_key_value_heads") or 16),
        "nkv_f": int(tc.get("num_global_key_value_heads") or 4), "hd_s": hd_s, "hd_f": hd_f,
        "window": int(tc.get("sliding_window") or 1024), "eps": float(tc.get("rms_norm_eps") or 1e-6),
        "theta_g": float(rp_f.get("rope_theta", 1000000.0)), "part_g": float(rp_f.get("partial_rotary_factor", 0.25 if hd_f > hd_s else 1.0)),
        "theta_l": float(rp_s.get("rope_theta", 10000.0)), "part_l": float(rp_s.get("partial_rotary_factor", 1.0)),
        "k_eq_v": bool(tc.get("attention_k_eq_v", True)), "softcap": float(sc_val) if sc_val is not None else 30.0,
        "vocab_size": int(tc.get("vocab_size") or 262144), "escale": math.sqrt(float(d_mod)), "layer_types": lt,
    }


@torch.no_grad()
def load_v17_t16c_checkpoint(
    t16c_path: Path, cfg: Dict[str, Any], h_gpu: torch.Tensor, device: torch.device,
) -> Tuple[List[Dict[str, Any]], torch.Tensor, np.ndarray, torch.Tensor, List[Tuple[str, np.ndarray]], List[Dict[str, Any]]]:
    """Load an existing V17 `.t16c` checkpoint (LM layers + embed + 27L vision) for fast Stage 1.5/2 resume."""
    t16c_to_mode = {v: k for k, v in p3.MODE_TO_T16C.items()}
    norms_map: Dict[str, np.ndarray] = {}
    vis_norms: List[Tuple[str, np.ndarray]] = []
    vis_mats: List[Dict[str, Any]] = []
    layer_projs: Dict[int, Dict[str, Dict[str, Any]]] = {}
    emb_pb: Optional[np.ndarray] = None
    emb_meta: Optional[Tuple[int, int, int]] = None
    with open(t16c_path, "rb") as fp:
        magic, ver, _, n_norms, n_mats, reserved = struct.unpack("<4s5I", fp.read(24))
        assert magic == p3.T16C_MAGIC and ver == p3.T16C_VERSION and reserved == 0, f"Invalid T16C header: {t16c_path}"
        for _ in range(n_norms):
            klen = struct.unpack("<H", fp.read(2))[0]
            nk = fp.read(klen).decode("utf-8")
            cnt = struct.unpack("<I", fp.read(4))[0]
            arr = np.frombuffer(fp.read(cnt * 4), dtype="<f4").copy()
            norms_map[nk] = arr
            if not nk.startswith("model.language_model."):
                vis_norms.append((nk, arr))
        for _ in range(n_mats):
            nlen, d_out, d_in, bsize, n_bits, is_asym_u8, has_fwht_u8, inv_k, rk_u16, pb_len, lr_len = struct.unpack("<HIIHBBBBHQQ", fp.read(34))
            name = fp.read(nlen).decode("utf-8")
            pad = (64 - (fp.tell() % 64)) % 64
            if pad:
                fp.seek(pad, 1)
            pb_raw = fp.read(pb_len)
            inv_s = np.frombuffer(fp.read(d_in * 4), dtype="<f4").copy() if inv_k == 1 else (np.frombuffer(fp.read(d_in * 2), dtype="<f2").astype("<f4") if inv_k == 2 else None)
            lr_tuple = None
            if rk_u16 > 0:
                su = np.frombuffer(fp.read(d_out * 4), dtype="<f4").copy()
                sv = np.frombuffer(fp.read(rk_u16 * 4), dtype="<f4").copy()
                ui8 = np.frombuffer(fp.read(d_out * rk_u16), dtype=np.int8).reshape(d_out, rk_u16).copy()
                vi8 = np.frombuffer(fp.read(rk_u16 * d_in), dtype=np.int8).reshape(rk_u16, d_in).copy()
                lr_tuple = (su, sv, ui8, vi8)
            is_cb = bool(n_bits & p3.T16C_COLBLOCK_BIT)
            nb_base = int(n_bits & (~p3.T16C_COLBLOCK_BIT))
            if name == "model.language_model.embed_tokens.weight":
                emb_pb = np.frombuffer(pb_raw, dtype=np.uint8).copy()
                emb_meta = (d_out, d_in, bsize)
            elif name.startswith("model.language_model.layers.") and name.endswith(".weight"):
                rest = name[len("model.language_model.layers.") : -len(".weight")]
                li_s, pname = rest.split(".", 1)
                layer_projs.setdefault(int(li_s), {})[pname] = {
                    "do": d_out, "di": d_in, "bsize": bsize, "mode_i": t16c_to_mode[(nb_base, is_asym_u8 == 1)],
                    "is_cb": is_cb, "pbytes": pb_raw, "inv_s": inv_s, "lr_tuple": lr_tuple,
                }
            else:
                vis_mats.append({
                    "name": name, "do": d_out, "di": d_in, "bsize": bsize, "n_bits": nb_base,
                    "is_asym": bool(is_asym_u8), "is_cb": is_cb, "has_fwht": bool(has_fwht_u8),
                    "pbytes": pb_raw, "inv_s": inv_s, "lr_tuple": lr_tuple,
                })
    assert emb_pb is not None and emb_meta is not None and "model.language_model.norm.weight" in norms_map
    final_norm_cpu = torch.from_numpy(norms_map["model.language_model.norm.weight"]).float()
    vocab_sz, d_mod, emb_bs = emb_meta
    n_tiles, n_blks, tblk_b = (vocab_sz + 15) // 16, d_mod // emb_bs, p3.tile16_blk_bytes(emb_bs, 3 | 0x80, False)
    emb_arr = emb_pb.reshape(n_tiles, n_blks, tblk_b)
    emb_eff_cpu = torch.empty((vocab_sz, d_mod), dtype=torch.bfloat16)
    for t0 in range(0, n_tiles, 1024):
        t1 = min(t0 + 1024, n_tiles)
        r0, rows = t0 * 16, min(t1 * 16, vocab_sz) - t0 * 16
        u_e, sc_e, _ = v90.unpack_tile16_headers_and_units(np.ascontiguousarray(emb_arr[t0:t1]).ravel(), rows, d_mod, emb_bs, 6, h_gpu)
        emb_eff_cpu[r0 : r0 + rows].copy_(v90.reconstruct_from_headers(u_e.reshape(rows, d_mod), sc_e, None, None, h_gpu).to(torch.bfloat16).cpu())
    q_layers: List[Dict[str, Any]] = []
    for li in range(int(cfg["n_layers"])):
        pfx = f"model.language_model.layers.{li}"
        is_f = cfg["layer_types"][li] == "full_attention"
        pr = layer_projs.get(li, {})
        ls_t = torch.from_numpy(norms_map.get(f"{pfx}.layer_scalar", np.ones((1,), dtype="<f4"))).float().reshape((1,))
        if not pr:
            q_layers.append({"layer_idx": li, "is_full": is_f, "is_null": True, "layer_scalar": ls_t, "projs": {}})
        else:
            q_layers.append({
                "layer_idx": li, "is_full": is_f, "layer_scalar": ls_t, "projs": pr,
                "g_in": torch.from_numpy(norms_map[f"{pfx}.input_layernorm.weight"]).float(),
                "g_pa": torch.from_numpy(norms_map[f"{pfx}.post_attention_layernorm.weight"]).float(),
                "g_pf": torch.from_numpy(norms_map[f"{pfx}.pre_feedforward_layernorm.weight"]).float(),
                "g_pff": torch.from_numpy(norms_map[f"{pfx}.post_feedforward_layernorm.weight"]).float(),
                "g_qn": torch.from_numpy(norms_map[f"{pfx}.self_attn.q_norm.weight"]).float(),
                "g_kn": torch.from_numpy(norms_map[f"{pfx}.self_attn.k_norm.weight"]).float(),
            })
    return q_layers, final_norm_cpu, emb_pb, emb_eff_cpu, vis_norms, vis_mats


def _dequant_hf_linear_f32(lin: nn.Module, device: torch.device) -> torch.Tensor:
    if hasattr(lin, "dequant_weight"):
        return lin.dequant_weight().to(device=device, dtype=torch.float32)
    return lin.weight.detach().to(device=device, dtype=torch.float32)


class _BlockHessAccum:
    """Memory-frugal `[n_blks, bsize, bsize]` block-diagonal Hessian + RMS + eval sample collector."""

    def __init__(self, di: int, bsize: int, device: torch.device, max_eval: int = 1024) -> None:
        self.di = int(di)
        self.bsize = int(bsize)
        self.n_blks = self.di // self.bsize
        self.h_blks = torch.zeros((self.n_blks, self.bsize, self.bsize), device=device, dtype=torch.float64)
        self.sq_sum = torch.zeros((self.di,), device=device, dtype=torch.float64)
        self.n_tok = 0
        self.max_eval = int(max_eval)
        self.eval_chunks: List[torch.Tensor] = []
        self.eval_cnt = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        xf = x.reshape(-1, self.di).float()
        self.n_tok += int(xf.shape[0])
        self.sq_sum += (xf * xf).sum(dim=0, dtype=torch.float64)
        xb = xf.reshape(-1, self.n_blks, self.bsize)
        self.h_blks += torch.einsum("tbi,tbj->bij", xb, xb).to(torch.float64)
        if self.eval_cnt < self.max_eval:
            stride = max(1, xf.shape[0] // 32)
            sub = xf[::stride][: max(1, self.max_eval - self.eval_cnt)].cpu().to(torch.float16)
            self.eval_chunks.append(sub)
            self.eval_cnt += int(sub.shape[0])

    def finalize(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        denom = float(max(1, self.n_tok))
        h_f32 = (self.h_blks / denom).float()
        x_rms = torch.sqrt((self.sq_sum / denom).clamp(min=1e-8)).float()
        x_eval = torch.cat(self.eval_chunks, dim=0) if self.eval_chunks else torch.zeros((1, self.di), dtype=torch.float16)
        return h_f32, x_rms, x_eval


@torch.no_grad()
def _collect_v17_stage0_cache(
    model: nn.Module,
    input_ids: torch.Tensor,
    layers: nn.ModuleList,
    softcap: Optional[float],
    *,
    topk: int = 64,
    batch_size: int = 2,
    device: torch.device = torch.device("cuda"),
    already_softcapped: bool = False,
) -> Dict[str, torch.Tensor]:
    """Capture 60L teacher `h_29`, `h_59`, `topk_idx`, `topk_prob`, and `top1` in low-VRAM micro-batches."""
    captured: Dict[int, torch.Tensor] = {}

    def _mk(idx: int):
        def _hk(_m, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[idx] = hs.detach().to(torch.bfloat16).cpu()
        return _hk

    h29_hk = layers[29].register_forward_hook(_mk(29))
    h59_hk = layers[len(layers) - 1].register_forward_hook(_mk(59))
    h29_l, h59_l, ti_l, tp_l, t1_l = [], [], [], [], []
    try:
        for b0 in range(0, int(input_ids.shape[0]), batch_size):
            b1 = min(b0 + batch_size, int(input_ids.shape[0]))
            xb = input_ids[b0:b1].to(device, dtype=torch.long)
            out = model(input_ids=xb, use_cache=False)
            lgs = out.logits.detach().float()
            del out
            if not already_softcapped:
                lgs = v15.apply_softcap(lgs, softcap)
            probs = F.softmax(lgs, dim=-1)
            tv, ti = torch.topk(probs, k=topk, dim=-1)
            tv = tv / tv.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            h29_l.append(captured[29])
            h59_l.append(captured[59])
            ti_l.append(ti.cpu().to(torch.int32))
            tp_l.append(tv.cpu().to(torch.float16))
            t1_l.append(ti[..., 0].cpu().to(torch.int32))
            captured.clear()
    finally:
        h29_hk.remove()
        h59_hk.remove()
    return {
        "input_ids": input_ids.cpu().to(torch.int32),
        "h_29": torch.cat(h29_l, dim=0),
        "h_59": torch.cat(h59_l, dim=0),
        "topk_idx": torch.cat(ti_l, dim=0),
        "topk_prob": torch.cat(tp_l, dim=0),
        "top1": torch.cat(t1_l, dim=0),
    }


@torch.no_grad()
def _replay_v17_hidden(
    q_layers: List[Dict[str, Any]],
    emb_eff_gpu: torch.Tensor,
    input_ids: torch.Tensor,
    cfg: Dict[str, Any],
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    batch_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Replay all 56 quantized V17 layers and return `(h_29_bf16_cpu, h_59_bf16_cpu)`."""
    dev = emb_eff_gpu.device
    n_seq, sv = int(input_ids.shape[0]), int(input_ids.shape[1])
    cs_s, sn_s = v15.make_rope_tables(sv, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = v15.make_rope_tables(sv, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)
    h29_out = torch.empty((n_seq, sv, int(cfg["d_mod"])), dtype=torch.bfloat16, device="cpu")
    h59_out = torch.empty((n_seq, sv, int(cfg["d_mod"])), dtype=torch.bfloat16, device="cpu")
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xb = input_ids[b0:b1].to(dev, dtype=torch.long)
        h = (F.embedding(xb, emb_eff_gpu) * cfg["escale"]).float()
        for lyr in q_layers:
            cs_r, sn_r = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
            h = forward_v17_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, h_gpu=h_gpu, lut8_gpu=lut8_gpu, lut4_gpu=lut4_gpu, tern5_gpu=tern5_gpu)
            if int(lyr["layer_idx"]) == 29:
                h29_out[b0:b1].copy_(h.to(torch.bfloat16).cpu())
        h59_out[b0:b1].copy_(h.to(torch.bfloat16).cpu())
    return h29_out, h59_out


def _train_accept_only_post60_c8db(
    h59_tr: torch.Tensor,
    h59_va: torch.Tensor,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    emb_eff_gpu: torch.Tensor,
    fn_w_gpu: torch.Tensor,
    cfg: Dict[str, Any],
    steps: int,
    device: torch.device,
) -> Tuple[Optional[v16.V16GlyphGapAdapter], Dict[str, Any]]:
    """Train `post_cell60` C8DB adapter on quantized `h_59`; accept ONLY if `val_nll` strictly improves."""
    d_mod = int(cfg["d_mod"])
    vocab_sz = int(cfg["vocab_size"])

    @torch.no_grad()
    def _eval_h59(adp: Optional[nn.Module]) -> Dict[str, float]:
        ce_s = 0.0
        tc = 0
        ag = 0
        iv = val_data["input_ids"]
        t1 = val_data["top1"]
        for b0 in range(0, int(iv.shape[0]), 4):
            b1 = min(b0 + 4, int(iv.shape[0]))
            hb = h59_va[b0:b1].to(device, dtype=torch.float32)
            hn = v15.rmsn_fn(hb, fn_w_gpu, cfg["eps"])
            if adp is not None:
                dh, _ = adp(hn)
                hn = hn + dh.float()
            lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            ag += int((lgs.argmax(dim=-1) == t1[b0:b1].to(device)).sum().item())
            ce_s += float(F.cross_entropy(lgs[:, :-1].reshape(-1, vocab_sz), iv[b0:b1, 1:].to(device, dtype=torch.long).reshape(-1), reduction="sum").item())
            tc += int((b1 - b0) * (iv.shape[1] - 1))
        nll = ce_s / max(1, tc)
        return {"val_nll": round(nll, 4), "val_ppl": round(math.exp(min(20.0, nll)), 3), "val_top1_agree": round(ag / max(1, int(iv.numel())), 4)}

    base_ev = _eval_h59(None)
    adp = v16.V16GlyphGapAdapter(d_mod, rank=96, n_experts=16, top_k=2, c8_name="model.language_model.norm.post_cell60").to(device)
    with torch.no_grad():
        hn_km = v15.rmsn_fn(h59_tr[: min(32, h59_tr.shape[0])].to(device, dtype=torch.float32), fn_w_gpu, cfg["eps"])
    adp.init_spherical_kmeans(hn_km.reshape(-1, d_mod)[::4])
    opt = torch.optim.AdamW(adp.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=8e-5)

    n_tr = int(h59_tr.shape[0])
    for step in range(1, steps + 1):
        opt.zero_grad()
        idx = torch.randint(0, n_tr, (4,))
        hb = h59_tr[idx].to(device, dtype=torch.float32)
        tk_i = train_data["topk_idx"][idx].to(device, dtype=torch.long)
        tk_p = train_data["topk_prob"][idx].to(device, dtype=torch.float32)
        t1_b = train_data["top1"][idx].to(device, dtype=torch.long)
        hn0 = v15.rmsn_fn(hb, fn_w_gpu, cfg["eps"])
        dh, lb = adp(hn0)
        hn = hn0 + dh.float()
        lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
        kl = v15.compute_topk_kl_with_tail(lgs, tk_i, tk_p, softcap=None, temp=1.0)
        ce = F.cross_entropy(lgs.reshape(-1, vocab_sz), t1_b.reshape(-1))
        loss = kl + 0.10 * ce + 0.01 * lb
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adp.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % max(1, steps // 4) == 0 or step == steps:
            print(f"[V17 post_cell60] step={step}/{steps} kl={kl.item():.4f} ce={ce.item():.4f}", flush=True)

    adp.eval()
    post_ev = _eval_h59(adp)
    accepted = post_ev["val_nll"] < base_ev["val_nll"]
    print(f"[V17 post_cell60 Gate] base={base_ev} post={post_ev} accepted={accepted}", flush=True)
    return (adp if accepted else None), {"base": base_ev, "post": post_ev, "accepted": accepted}


def _quantize_v17_layer_sequential(
    li: int,
    hf_layer: nn.Module,
    X_cur: torch.Tensor,
    cfg: Dict[str, Any],
    cs_r: torch.Tensor,
    sn_r: torch.Tensor,
    h_gpu: torch.Tensor,
    lut8_gpu: torch.Tensor,
    lut4_gpu: torch.Tensor,
    tern5_gpu: torch.Tensor,
    device: torch.device,
    bsize: int = V17_BLOCK_SIZE,
    batch_size: int = 4,
    noncore_mlp_mode: str = "vq16",
) -> Tuple[Dict[str, Any], torch.Tensor, Dict[str, Any]]:
    """Error-compensated sequential Cholesky Block-GPTQ for one intact V17 layer (`VQ16`/`VQ8`/`VQ4`/`5-trit`)."""
    t0 = time.time()
    is_f = cfg["layer_types"][li] == "full_attention"
    nh = int(cfg["nh"])
    nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
    hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
    rot_d = int(round(hd * (cfg["part_g"] if is_f else cfg["part_l"])))
    rep = nh // nkv
    eps = float(cfg["eps"])
    win = int(cfg["window"])
    n_seq, sv, d_mod = int(X_cur.shape[0]), int(X_cur.shape[1]), int(X_cur.shape[2])
    ff = int(cfg["ff"])

    g_in = hf_layer.input_layernorm.weight.detach().float().cpu()
    g_pa = hf_layer.post_attention_layernorm.weight.detach().float().cpu()
    g_pf = hf_layer.pre_feedforward_layernorm.weight.detach().float().cpu()
    g_pff = hf_layer.post_feedforward_layernorm.weight.detach().float().cpu()
    g_qn = hf_layer.self_attn.q_norm.weight.detach().float().cpu()
    g_kn = hf_layer.self_attn.k_norm.weight.detach().float().cpu()
    ls_t = getattr(hf_layer, "layer_scalar", None)
    layer_scalar = ls_t.detach().float().cpu().reshape((1,)) if ls_t is not None else torch.ones((1,), dtype=torch.float32)

    g_in_d, g_pa_d, g_pf_d, g_pff_d = g_in.to(device), g_pa.to(device), g_pf.to(device), g_pff.to(device)
    g_qn_d, g_kn_d, ls_d = g_qn.to(device), g_kn.to(device), layer_scalar.to(device)

    def _q_one(pname: str, w_f32: torch.Tensor, h_blks: torch.Tensor, x_rms: torch.Tensor, x_eval: torch.Tensor) -> Tuple[Dict[str, Any], torch.Tensor]:
        mode_i, bs_p, lr_rk, is_cb = get_v17_proj_spec(li, pname, bsize=bsize, noncore_mlp_mode=noncore_mlp_mode)
        if mode_i in (7, 8, 9):
            return quantize_vq_gptq_gpu(w_f32, x_rms, mode_i, h_blks, h_gpu, bsize=bs_p, lr_rank=lr_rk, x_eval=x_eval, is_cb=is_cb)
        return quantize_tern5_gptq_gpu(w_f32, x_rms, h_blks, h_gpu, bsize=bs_p, lr_rank=lr_rk, x_eval=x_eval, is_cb=is_cb)

    projs: Dict[str, Dict[str, Any]] = {}
    # 1) Attention Q/K/V Hessian accumulation from quantized X_cur
    acc_att = _BlockHessAccum(d_mod, bsize, device)
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xn = v15.rmsn_fn(X_cur[b0:b1].to(device, dtype=torch.float32), g_in_d, eps)
        acc_att.update(xn)
    h_att, rms_att, xe_att = acc_att.finalize()
    del acc_att

    n_w = min(24, n_seq)
    st_w = max(1, sv // 64)
    wq_raw = _dequant_hf_linear_f32(hf_layer.self_attn.q_proj, device)
    wk_raw = _dequant_hf_linear_f32(hf_layer.self_attn.k_proj, device)
    wv_raw = None if (is_f and cfg["k_eq_v"]) else _dequant_hf_linear_f32(hf_layer.self_attn.v_proj, device)
    sw_mask = None
    if not is_f and sv > win:
        qp = torch.arange(sv, device=device)[:, None]
        kp = torch.arange(sv, device=device)[None, :]
        sw_mask = (qp >= kp) & ((qp - kp) < win)
    ctx_t_sub: List[torch.Tensor] = []
    for b0 in range(0, n_w, batch_size):
        b1 = min(b0 + batch_size, n_w)
        xn = v15.rmsn_fn(X_cur[b0:b1].to(device, dtype=torch.float32), g_in_d, eps)
        ql_t, kl_t = F.linear(xn, wq_raw), F.linear(xn, wk_raw)
        qt = v15.apply_rope_tensor(v15.rmsn_fn(ql_t.view(b1 - b0, sv, nh, hd), g_qn_d, eps), cs_r[:sv], sn_r[:sv], rot_d, hd).transpose(1, 2)
        kt = v15.apply_rope_tensor(v15.rmsn_fn(kl_t.view(b1 - b0, sv, nkv, hd), g_kn_d, eps), cs_r[:sv], sn_r[:sv], rot_d, hd).transpose(1, 2)
        vt = v15.rmsn_fn((kl_t if wv_raw is None else F.linear(xn, wv_raw)).view(b1 - b0, sv, nkv, hd), None, eps).transpose(1, 2)
        ct = F.scaled_dot_product_attention(qt, kt.repeat_interleave(rep, 1), vt.repeat_interleave(rep, 1), attn_mask=sw_mask, is_causal=(sw_mask is None), scale=1.0)
        ctx_t_sub.append(ct.transpose(1, 2).contiguous().view(b1 - b0, sv, nh * hd)[:, ::st_w, :].reshape(-1, nh * hd).cpu().half())

    rec_q, wq_eff = _q_one("self_attn.q_proj", wq_raw, h_att, rms_att, xe_att)
    del wq_raw
    projs["self_attn.q_proj"] = rec_q
    rec_k, wk_eff = _q_one("self_attn.k_proj", wk_raw, h_att, rms_att, xe_att)
    del wk_raw
    projs["self_attn.k_proj"] = rec_k
    wv_eff = None
    if wv_raw is not None:
        rec_v, wv_eff = _q_one("self_attn.v_proj", wv_raw, h_att, rms_att, xe_att)
        del wv_raw
        projs["self_attn.v_proj"] = rec_v
    del h_att, rms_att, xe_att

    # 2) Compute quantized attention context -> O_proj Hessian, quantization & Wiener g_pa
    q_dim = nh * hd
    acc_o = _BlockHessAccum(q_dim, bsize, device)
    ctx_cpu = torch.empty((n_seq, sv, q_dim), dtype=torch.float16, device="cpu")
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xn = v15.rmsn_fn(X_cur[b0:b1].to(device, dtype=torch.float32), g_in_d, eps)
        q_l = F.linear(xn, wq_eff)
        k_l = F.linear(xn, wk_eff)
        q = v15.apply_rope_tensor(v15.rmsn_fn(q_l.view(b1 - b0, sv, nh, hd), g_qn_d, eps), cs_r[:sv], sn_r[:sv], rot_d, hd).transpose(1, 2)
        k = v15.apply_rope_tensor(v15.rmsn_fn(k_l.view(b1 - b0, sv, nkv, hd), g_kn_d, eps), cs_r[:sv], sn_r[:sv], rot_d, hd).transpose(1, 2)
        if is_f and cfg["k_eq_v"]:
            v = v15.rmsn_fn(k_l.view(b1 - b0, sv, nkv, hd), None, eps).transpose(1, 2)
        else:
            v = v15.rmsn_fn(F.linear(xn, wv_eff).view(b1 - b0, sv, nkv, hd), None, eps).transpose(1, 2)
        if sw_mask is not None:
            ctx = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=sw_mask, scale=1.0)
        else:
            ctx = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0)
        ctx_f = ctx.transpose(1, 2).contiguous().view(b1 - b0, sv, q_dim)
        acc_o.update(ctx_f)
        ctx_cpu[b0:b1].copy_(ctx_f.to(torch.float16).cpu())
    del wq_eff, wk_eff, wv_eff
    h_o, rms_o, xe_o = acc_o.finalize()
    del acc_o
    wo_raw = _dequant_hf_linear_f32(hf_layer.self_attn.o_proj, device)
    dy_pa_t = v15.rmsn_fn(F.linear(torch.cat(ctx_t_sub, 0).to(device, dtype=torch.float32), wo_raw), g_pa_d, eps)
    del ctx_t_sub
    rec_o, wo_eff = _q_one("self_attn.o_proj", wo_raw, h_o, rms_o, xe_o)
    del wo_raw, h_o, rms_o, xe_o
    projs["self_attn.o_proj"] = rec_o
    ctx_s_w = ctx_cpu[:n_w, ::st_w, :].reshape(-1, q_dim).to(device, dtype=torch.float32)
    z_pa_s = v15.rmsn_fn(F.linear(ctx_s_w, wo_eff), None, eps)
    ntr_w = max(1, (3 * z_pa_s.shape[0]) // 4)
    if z_pa_s.shape[0] >= 8:
        g_pa_d, _, _ = v90.solve_wiener_post_norm(z_pa_s[:ntr_w], dy_pa_t[:ntr_w], z_pa_s[ntr_w:], dy_pa_t[ntr_w:], g_pa_d)
        g_pa = g_pa_d.detach().cpu()
    del ctx_s_w, z_pa_s, dy_pa_t

    # 3) Compute post-attention residual xm, MLP input xf, and exact GeGLU energy for pi_l clustering
    xm_cpu = torch.empty_like(X_cur)
    acc_mlp = _BlockHessAccum(d_mod, bsize, device)
    wg_raw = _dequant_hf_linear_f32(hf_layer.mlp.gate_proj, device)
    wu_raw = _dequant_hf_linear_f32(hf_layer.mlp.up_proj, device)
    act_seq_energy = np.zeros((n_seq, ff), dtype=np.float32)
    act_t_sub: List[torch.Tensor] = []
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xb = X_cur[b0:b1].to(device, dtype=torch.float32)
        o_out = F.linear(ctx_cpu[b0:b1].to(device, dtype=torch.float32), wo_eff)
        xm = xb + v15.rmsn_fn(o_out, g_pa_d, eps)
        xm_cpu[b0:b1].copy_(xm.to(torch.float16).cpu())
        xf = v15.rmsn_fn(xm, g_pf_d, eps)
        acc_mlp.update(xf)
        act_t = F.gelu(F.linear(xf, wg_raw), approximate="tanh") * F.linear(xf, wu_raw)
        act_seq_energy[b0:b1] = act_t.pow(2).mean(dim=1).cpu().numpy()
        if b0 < n_w:
            act_t_sub.append(act_t[: min(b1, n_w) - b0, ::st_w, :].reshape(-1, ff).cpu().half())
    del wo_eff, ctx_cpu
    h_mlp, rms_mlp, xe_mlp = acc_mlp.finalize()
    del acc_mlp

    pi_l = compute_mlp_geglu_perm(act_seq_energy, bsize=bsize)
    pi_t = torch.from_numpy(pi_l).to(device=device, dtype=torch.long)
    wg_perm = wg_raw.index_select(0, pi_t)
    wu_perm = wu_raw.index_select(0, pi_t)
    del wg_raw, wu_raw

    rec_g, wg_eff = _q_one("mlp.gate_proj", wg_perm, h_mlp, rms_mlp, xe_mlp)
    projs["mlp.gate_proj"] = rec_g
    h2h_bench: Optional[Dict[str, Any]] = None
    if li == 1:
        vx_b = xe_mlp[: min(512, xe_mlp.shape[0])].to(device, dtype=torch.float32)
        y_ref_b = F.linear(vx_b, wg_perm)
        y_n2 = float((y_ref_b * y_ref_b).mean().item())
        w_1b_b = wg_perm.sign() * wg_perm.abs().mean(dim=-1, keepdim=True)
        y_1b = F.linear(vx_b, w_1b_b)
        _, w_vq8_b = quantize_vq_gptq_gpu(wg_perm, rms_mlp, 7, h_mlp, h_gpu, bsize=bsize, lr_rank=16, x_eval=xe_mlp)
        y_vq8 = F.linear(vx_b, w_vq8_b)
        _, w_vq16_b = quantize_vq_gptq_gpu(wg_perm, rms_mlp, 9, h_mlp, h_gpu, bsize=bsize, lr_rank=24, x_eval=xe_mlp)
        y_vq16 = F.linear(vx_b, w_vq16_b)
        def _fm(yh: torch.Tensor) -> Dict[str, float]:
            mse = float((y_ref_b - yh).pow(2).mean().item())
            return {
                "rel_mse": round(mse / max(y_n2, 1e-12), 5),
                "func_sqnr_db": round(10.0 * math.log10(max(y_n2, 1e-12) / max(mse, 1e-12)), 2),
                "out_cos": round(float(F.cosine_similarity(y_ref_b, yh, dim=-1).mean().item()), 5),
            }
        h2h_bench = {"scalar_1bit_1.00bpw": _fm(y_1b), "vq8_gptq_lr16_1.09bpw": _fm(y_vq8), "vq16_gptq_lr24_0.61bpw": _fm(y_vq16)}
        print(f"[V17 L01 Semantic Head-to-Head (mlp.gate_proj)] {json.dumps(h2h_bench)}", flush=True)
        del vx_b, y_ref_b, w_1b_b, y_1b, w_vq8_b, y_vq8, w_vq16_b, y_vq16
    del wg_perm
    rec_u, wu_eff = _q_one("mlp.up_proj", wu_perm, h_mlp, rms_mlp, xe_mlp)
    projs["mlp.up_proj"] = rec_u
    del wu_perm, h_mlp, rms_mlp, xe_mlp

    # 4) Quantized GeGLU activations -> Down_proj Hessian, quantization & propagated X_nxt
    acc_dn = _BlockHessAccum(ff, bsize, device)
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xf = v15.rmsn_fn(xm_cpu[b0:b1].to(device, dtype=torch.float32), g_pf_d, eps)
        act_q = F.gelu(F.linear(xf, wg_eff), approximate="tanh") * F.linear(xf, wu_eff)
        acc_dn.update(act_q)
    h_dn, rms_dn, xe_dn = acc_dn.finalize()
    del acc_dn
    wd_raw = _dequant_hf_linear_f32(hf_layer.mlp.down_proj, device)
    xm_w = xm_cpu[:n_w, ::st_w, :].reshape(-1, d_mod).to(device, dtype=torch.float32)
    dy_pff_t = v15.rmsn_fn(F.linear(torch.cat(act_t_sub, 0).to(device, dtype=torch.float32), wd_raw), g_pff_d, eps)
    y_lyr_t = (xm_w + dy_pff_t) * ls_d
    wd_perm = wd_raw.index_select(1, pi_t)
    del wd_raw, act_t_sub
    rec_d, wd_eff = _q_one("mlp.down_proj", wd_perm, h_dn, rms_dn, xe_dn)
    projs["mlp.down_proj"] = rec_d
    del wd_perm, h_dn, rms_dn, xe_dn
    xf_w = v15.rmsn_fn(xm_w, g_pf_d, eps)
    d_s_w = F.linear(F.gelu(F.linear(xf_w, wg_eff), approximate="tanh") * F.linear(xf_w, wu_eff), wd_eff)
    z_pff_s = v15.rmsn_fn(d_s_w, None, eps)
    if z_pff_s.shape[0] >= 8:
        ntr_m = max(1, (3 * z_pff_s.shape[0]) // 4)
        g_pff_d, _, _ = v90.solve_wiener_post_norm(z_pff_s[:ntr_m], dy_pff_t[:ntr_m], z_pff_s[ntr_m:], dy_pff_t[ntr_m:], g_pff_d)
        pred_pre = xm_w + v15.rmsn_fn(d_s_w, g_pff_d, eps)
        ls_new, _, _ = v90.solve_wiener_layer_scalar(pred_pre[:ntr_m], y_lyr_t[:ntr_m], pred_pre[ntr_m:], y_lyr_t[ntr_m:], float(ls_d.item()))
        ls_d = torch.tensor([ls_new], device=device, dtype=torch.float32)
        g_pff = g_pff_d.detach().cpu()
        layer_scalar = ls_d.detach().cpu()
    del xm_w, dy_pff_t, y_lyr_t, xf_w, d_s_w, z_pff_s

    X_nxt = torch.empty_like(X_cur)
    for b0 in range(0, n_seq, batch_size):
        b1 = min(b0 + batch_size, n_seq)
        xm = xm_cpu[b0:b1].to(device, dtype=torch.float32)
        xf = v15.rmsn_fn(xm, g_pf_d, eps)
        act_q = F.gelu(F.linear(xf, wg_eff), approximate="tanh") * F.linear(xf, wu_eff)
        d_out = F.linear(act_q, wd_eff)
        X_nxt[b0:b1].copy_(((xm + v15.rmsn_fn(d_out, g_pff_d, eps)) * ls_d).to(torch.float16).cpu())
    del wg_eff, wu_eff, wd_eff, xm_cpu, pi_t
    torch.cuda.empty_cache()

    lyr_rec = {
        "layer_idx": li, "is_full": is_f,
        "g_in": g_in, "g_pa": g_pa, "g_pf": g_pf, "g_pff": g_pff,
        "g_qn": g_qn, "g_kn": g_kn, "layer_scalar": layer_scalar,
        "projs": projs,
    }
    stats = {"layer": li, "elapsed_s": round(time.time() - t0, 2), "modes": {k: v["mode_i"] for k, v in projs.items()}}
    if h2h_bench is not None:
        stats["layer1_semantic_head_to_head"] = h2h_bench
    return lyr_rec, X_nxt, stats


def run_v17_pipeline(args: argparse.Namespace) -> int:
    t0_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    teacher_id, backend = v14.select_runtime_profile(args.teacher_model, args.backend, vram_gb)
    mem_kb = int([l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemTotal:")][0])
    sys_ram_gb = mem_kb / (1024**2)
    budget = compute_v17_byte_budget(noncore_mlp_mode=args.noncore_mlp_mode)
    print(
        f"[V17] GPU={gpu_name} ({vram_gb:.2f} GiB) | RAM={sys_ram_gb:.1f} GiB | "
        f"Intact={len(V17_INTACT_LAYERS)}L Null={V17_NULL_LAYERS} | NonCoreMLP={args.noncore_mlp_mode} | "
        f"Budget={budget['text_gib']:.4f} GiB text / {budget['total_gib']:.4f} GiB full",
        flush=True,
    )

    t16c_p = out_dir / "gemma4_31b_v17_lattice_glyph.t16c"
    cache_p = out_dir / "v17_stage0_cache.pt"
    drive_cache_p = (drive_dir / "v17_stage0_cache.pt") if drive_dir is not None else None
    load_cache_p = cache_p if cache_p.exists() else (drive_cache_p if (drive_cache_p is not None and drive_cache_p.is_file()) else None)
    resume_arg = str(getattr(args, "resume_t16c", "auto") or "none").strip()
    resume_src: Optional[Path] = None
    if resume_arg.lower() == "auto":
        if t16c_p.is_file():
            resume_src = t16c_p
        elif drive_dir is not None and (drive_dir / t16c_p.name).is_file():
            resume_src = drive_dir / t16c_p.name
    elif resume_arg.lower() != "none":
        resume_src = Path(resume_arg)

    h_gpu = torch.from_numpy(pa.make_sylvester_hadamard(V17_BLOCK_SIZE)).to(device=device, dtype=torch.float32)
    lut8_gpu = torch.from_numpy(vqc.VQ8_HALF_LUT).to(device=device, dtype=torch.float32)
    lut4_gpu = torch.from_numpy(vqc.VQ4_HALF_LUT).to(device=device, dtype=torch.float32)
    tern5_gpu = torch.from_numpy(TERN5_LUT_NP).to(device=device, dtype=torch.float32)

    resumed_ok = False
    if resume_src is not None and resume_src.is_file() and load_cache_p is not None and load_cache_p.is_file():
        print(f"[V17 Fast Resume] Loading existing checkpoint {resume_src} + Stage 0 cache {load_cache_p}...", flush=True)
        t_path = Path(str(teacher_id))
        for asset_fn in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            dst_a = out_dir / asset_fn
            if (t_path / asset_fn).is_file():
                shutil.copy2(t_path / asset_fn, dst_a)
            elif hf_hub_download is not None:
                try:
                    shutil.copy2(hf_hub_download(str(teacher_id), asset_fn), dst_a)
                except Exception as exc:
                    print(f"[V17 Resume Asset Note] {asset_fn}: {exc}", flush=True)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(out_dir) if (out_dir / "tokenizer.json").is_file() else str(teacher_id))
        if not (out_dir / "tokenizer.json").is_file():
            tok.save_pretrained(str(out_dir))
        cfg = _extract_cfg_from_json(out_dir / "config.json")
        softcap = cfg["softcap"]
        ck = torch.load(load_cache_p, map_location="cpu", weights_only=False)
        train_data, val_data = ck["train_data"], ck["val_data"]
        hf_already_capped = bool((ck.get("sig") or {}).get("hf_already_capped", True))
        del ck
        corpus_stats = {"resumed_from_cache": True, "n_train": int(train_data["input_ids"].shape[0]), "n_val": int(val_data["input_ids"].shape[0])}
        t1_start = time.time()
        q_layers, final_norm_cpu, emb_pb, emb_eff_cpu, vis_norms, vis_mats = load_v17_t16c_checkpoint(resume_src, cfg, h_gpu, device)
        active_backend = f"{backend}_resumed"
        parity_cos = 1.0
        layer_logs: List[Dict[str, Any]] = []
        vis_metrics: Dict[str, Any] = {"resumed_from_t16c": True, "n_vis_mats": len(vis_mats), "n_vis_norms": len(vis_norms)}
        n_intact_done = sum(1 for l in q_layers if not l.get("is_null", False))
        if drive_dir is not None:
            sync_a = [fn for fn in ("config.json", "tokenizer.json", "tokenizer_config.json") if (out_dir / fn).is_file()]
            if sync_a:
                v14.atomic_sync_dir(out_dir, drive_dir, sync_a)
        print(f"[V17 Fast Resume Ready] Loaded {n_intact_done}L + {len(vis_mats)} vis mats in {time.time() - t1_start:.1f}s (skipped Stage 0 & 1!)", flush=True)
        resumed_ok = True

    if not resumed_ok:
        patched_w4 = v15.patch_fast_w4a16_dequant()
        hf_model, tok, active_backend = v14.load_teacher_model_and_tokenizer(teacher_id, backend, device=device)
        cfg = v15.extract_text_cfg(hf_model)
        hf_layers, embed_tokens, lm_head, softcap = v14._find_lm_components(hf_model)
        cfg["softcap"] = softcap
        assert len(hf_layers) == cfg["n_layers"]

        probe_ids = tok.encode(v15.format_gemma4_chat_prompt("What is 2 + 2?"), add_special_tokens=True)
        print(f"[V17 Chat Template Check] len={len(probe_ids)} tail_ids={probe_ids[-8:]}", flush=True)

        train_ids, val_ids, corpus_stats = v15._build_decontaminated_v15_corpus(tok, total_seqs=args.calib_seqs, seq_len=args.seq_len, seed=args.seed)
        parity_cos, hf_already_capped = v16.verify_v16_math_parity(hf_model, train_ids, cfg, device)
        print(f"[V17 Parity Check L0..L5 vs HF] cosine={parity_cos:.6f} hf_already_capped={hf_already_capped}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

        cache_sig = {
            "revision": V17_REVISION, "teacher_id": str(teacher_id), "calib_seqs": int(args.calib_seqs),
            "seq_len": int(args.seq_len), "seed": int(args.seed),
            "n_train": int(train_ids.shape[0]), "n_val": int(val_ids.shape[0]),
            "hf_already_capped": hf_already_capped,
        }
        train_data = val_data = None
        if load_cache_p is not None:
            try:
                ck = torch.load(load_cache_p, map_location="cpu", weights_only=False)
                ck_sig = {k: v for k, v in (ck.get("sig") or {}).items() if k != "revision"}
                cur_sig = {k: v for k, v in cache_sig.items() if k != "revision"}
                if ck_sig == cur_sig and torch.equal(ck["train_data"]["input_ids"], train_ids) and torch.equal(ck["val_data"]["input_ids"], val_ids):
                    train_data, val_data = ck["train_data"], ck["val_data"]
                    print(f"[V17 Stage 0] Loaded cached teacher states from {load_cache_p}", flush=True)
                del ck
            except Exception as exc:
                print(f"[V17 Stage 0 Cache Miss] {exc}", flush=True)
        if train_data is None or val_data is None:
            print(f"[V17 Stage 0] Capturing 60L teacher states (train={train_ids.shape[0]}, val={val_ids.shape[0]}, chunked_w4={patched_w4})...", flush=True)
            train_data = _collect_v17_stage0_cache(hf_model, train_ids, hf_layers, softcap, topk=64, batch_size=2, device=device, already_softcapped=hf_already_capped)
            val_data = _collect_v17_stage0_cache(hf_model, val_ids, hf_layers, softcap, topk=64, batch_size=2, device=device, already_softcapped=hf_already_capped)
            tmp_c = out_dir / ".v17_stage0_cache.pt.tmp"
            torch.save({"sig": cache_sig, "train_data": train_data, "val_data": val_data}, tmp_c)
            os.replace(tmp_c, cache_p)
            print(f"[V17 Stage 0] Saved teacher cache -> {cache_p}", flush=True)
            if drive_dir is not None:
                v14.atomic_sync_dir(out_dir, drive_dir, [cache_p.name])
                print(f"[V17 Stage 0] Synced teacher cache -> {drive_dir / cache_p.name}", flush=True)

        lm_root = hf_model.model.language_model if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model") else hf_model
        norm_mod = getattr(lm_root, "norm", None) or getattr(hf_model, "norm", None)
        assert norm_mod is not None
        final_norm_cpu = norm_mod.weight.detach().float().cpu()
        embed_w_cpu = embed_tokens.weight.detach().cpu()
        t_path = Path(str(teacher_id))
        for asset_fn in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            dst_a = out_dir / asset_fn
            if (t_path / asset_fn).is_file():
                shutil.copy2(t_path / asset_fn, dst_a)
            elif hf_hub_download is not None:
                try:
                    shutil.copy2(hf_hub_download(str(teacher_id), asset_fn), dst_a)
                except Exception as exc:
                    print(f"[V17 Asset Fallback] {asset_fn}: {exc}", flush=True)
        if not (out_dir / "config.json").is_file():
            hf_model.config.to_json_file(str(out_dir / "config.json"))
        if not (out_dir / "tokenizer.json").is_file():
            tok.save_pretrained(str(out_dir))
        if drive_dir is not None:
            sync_a = [fn for fn in ("config.json", "tokenizer.json", "tokenizer_config.json") if (out_dir / fn).is_file()]
            if sync_a:
                v14.atomic_sync_dir(out_dir, drive_dir, sync_a)
        hf_model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[V17 Stage 0->1] Offloaded teacher to CPU RAM; free GPU VRAM ready (alloc={torch.cuda.memory_allocated() / (1024**3):.2f} GiB)", flush=True)

        lib_fq = v90._compile_fast_quant(out_dir / "libfast_quant.so")
        vis_norms = []
        vis_mats = []
        vis_metrics = {"skipped": True}
        if not args.skip_vision:
            vis_norms, vis_mats, vis_metrics = pack_vision_tower_3b_gauss(teacher_id, lib_fq, device)

        print("[V17 Stage 1] Packing embed_tokens (3b_gauss, bsize=256)...", flush=True)
        emb_pb, emb_eff_cpu = pack_embed_3b_gauss(embed_w_cpu, V17_BLOCK_SIZE, h_gpu, lib_fq, device)
        emb_cos = float(F.cosine_similarity(emb_eff_cpu[:1024].float().reshape(-1), embed_w_cpu[:1024].float().reshape(-1), dim=0).item())
        print(f"[V17 Stage 1] embed_tokens 3b_gauss cos={emb_cos:.5f}", flush=True)
        assert emb_cos >= 0.96, f"embed_tokens 3b_gauss decode parity failed: cos={emb_cos:.5f}"
        del embed_w_cpu
        gc.collect()

        print(f"[V17 Stage 1] Starting {len(V17_INTACT_LAYERS)}-layer sequential Cholesky Block-GPTQ (train_seqs={train_ids.shape[0]}, seq_len={args.seq_len})...", flush=True)
        X_cur = (F.embedding(train_ids.long(), emb_eff_cpu).float() * cfg["escale"]).to(torch.float16)
        cs_s, sn_s = v15.make_rope_tables(args.seq_len, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
        cs_g, sn_g = v15.make_rope_tables(args.seq_len, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)
        q_layers = []
        layer_logs = []
        n_intact_done = 0
        t1_start = time.time()
        for li in range(int(cfg["n_layers"])):
            is_f = cfg["layer_types"][li] == "full_attention"
            if li in V17_NULL_SET:
                ls_raw = getattr(hf_layers[li], "layer_scalar", None)
                ls_cpu = ls_raw.detach().float().cpu().reshape((1,)) if ls_raw is not None else torch.ones((1,), dtype=torch.float32)
                ls_val = float(ls_cpu.item())
                if abs(ls_val - 1.0) > 1e-7:
                    X_cur = (X_cur.float() * ls_val).to(torch.float16)
                q_layers.append({"layer_idx": li, "is_full": is_f, "is_null": True, "layer_scalar": ls_cpu, "projs": {}})
                hf_layers[li] = nn.Identity()
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[V17 Stage 1] L{li:02d} NULL BYPASS (layer_scalar={ls_val:.5f}, skipped & freed)", flush=True)
                continue
            cs_r, sn_r = (cs_g, sn_g) if is_f else (cs_s, sn_s)
            lyr_gpu = hf_layers[li].to(device)
            lyr_rec, X_cur, st = _quantize_v17_layer_sequential(
                li, lyr_gpu, X_cur, cfg, cs_r, sn_r, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, device,
                bsize=V17_BLOCK_SIZE, noncore_mlp_mode=args.noncore_mlp_mode,
            )
            del lyr_gpu
            q_layers.append(lyr_rec)
            layer_logs.append(st)
            n_intact_done += 1
            hf_layers[li] = nn.Identity()
            gc.collect()
            torch.cuda.empty_cache()
            if li == 29 or li == 59:
                h_ref = train_data["h_29" if li == 29 else "h_59"][:16].float()
                h_cos = float(F.cosine_similarity(X_cur[:16].float().reshape(-1, h_ref.shape[-1]), h_ref.reshape(-1, h_ref.shape[-1]), dim=-1).mean().item())
                print(f"[V17 Stage 1 Health] L{li:02d} vs 60L teacher cos={h_cos:.5f} | rms={float(X_cur[:16].float().pow(2).mean().sqrt().item()):.3f}", flush=True)
            if li == 0 or li % 5 == 0 or li == 59:
                vram_now = torch.cuda.memory_allocated() / (1024**3)
                print(f"[V17 Stage 1] L{li:02d}/59 done ({st['elapsed_s']}s) | q_layers={n_intact_done}/{len(V17_INTACT_LAYERS)} | vram={vram_now:.2f} GiB", flush=True)

        n_fn = min(32, int(X_cur.shape[0]))
        if n_fn >= 4 and "h_59" in train_data:
            z_fn_s = v15.rmsn_fn(X_cur[:n_fn, ::4, :].float().reshape(-1, int(cfg["d_mod"])).to(device), None, cfg["eps"])
            y_fn_t = v15.rmsn_fn(
                train_data["h_59"][:n_fn, ::4, :].float().reshape(-1, int(cfg["d_mod"])).to(device),
                final_norm_cpu.to(device),
                cfg["eps"],
            )
            ntr_fn = max(1, (3 * z_fn_s.shape[0]) // 4)
            fn_cal, fn_m0, fn_m1 = v90.solve_wiener_post_norm(
                z_fn_s[:ntr_fn], y_fn_t[:ntr_fn], z_fn_s[ntr_fn:], y_fn_t[ntr_fn:], final_norm_cpu.to(device)
            )
            final_norm_cpu = fn_cal.detach().float().cpu()
            print(f"[V17 Stage 1 Final-Norm Wiener] val_mse {fn_m0:.5f} -> {fn_m1:.5f}", flush=True)
            del z_fn_s, y_fn_t, fn_cal

        del hf_model, hf_layers, embed_tokens, lm_head, lm_root, X_cur
        gc.collect()
        torch.cuda.empty_cache()

        _, _, ck_b = pack_v17_t16c(q_layers, final_norm_cpu, emb_pb, cfg, t16c_p, vis_norms=vis_norms, vis_mats=vis_mats, ee_norm_path=None, bsize=V17_BLOCK_SIZE)
        if drive_dir is not None:
            v14.atomic_sync_dir(out_dir, drive_dir, [t16c_p.name])
        print(f"[V17 Stage 1 Checkpoint] Saved base .t16c ({ck_b / (1024**3):.4f} GiB) -> {drive_dir or out_dir}", flush=True)

    emb_eff_gpu = emb_eff_cpu.to(device=device, dtype=torch.bfloat16)
    del emb_eff_cpu
    fn_w_gpu = final_norm_cpu.to(device=device, dtype=torch.float32)

    cache_gib = prepare_v17_gpu_cache(q_layers, device)
    print(f"[V17 GPU Cache] Pre-loaded {n_intact_done}L compact codes onto VRAM ({cache_gib:.2f} GiB)", flush=True)
    eval_bs = 2 if vram_gb < 18.0 else 4

    run_qat_steps = int(args.qat_steps)
    pre_res_ev: Optional[Dict[str, float]] = None
    if resumed_ok and run_qat_steps > 0:
        pre_res_ev = evaluate_v17_val(q_layers, emb_eff_gpu, fn_w_gpu, val_data, cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, batch_size=eval_bs)
        if pre_res_ev.get("val_kl", 99.0) <= 0.75 and pre_res_ev["val_top1_agree"] >= 0.64:
            print(f"[V17 Stage 1.5 Auto-Skip] Resumed .t16c already healed ({pre_res_ev}); proceeding to Gate 1 & Stage 2.", flush=True)
            run_qat_steps = 0

    fn_w_gpu, qat_rpt = train_stage1_5_e2e_scale_norm_qat(
        q_layers, emb_eff_gpu, fn_w_gpu, train_data, val_data, cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, qat_steps=run_qat_steps,
    )
    if qat_rpt.get("accepted"):
        final_norm_cpu = fn_w_gpu.detach().float().cpu()
        _, _, ck_b = pack_v17_t16c(q_layers, final_norm_cpu, emb_pb, cfg, t16c_p, vis_norms=vis_norms, vis_mats=vis_mats, ee_norm_path=None, bsize=V17_BLOCK_SIZE)
        if drive_dir is not None:
            v14.atomic_sync_dir(out_dir, drive_dir, [t16c_p.name])
        print(f"[V17 Stage 1.5 Checkpoint] Updated healed .t16c ({ck_b / (1024**3):.4f} GiB) -> {drive_dir or out_dir}", flush=True)

    # Gate 1: Quantitative Val + Live KV-Cached Greedy Generation (+ optional Split-Reality probe)
    g1_val = pre_res_ev if (pre_res_ev is not None and run_qat_steps == 0) else evaluate_v17_val(q_layers, emb_eff_gpu, fn_w_gpu, val_data, cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, batch_size=eval_bs)
    p_ids_chk, p_stop_chk = _encode_gemma4_chat_ids(tok, "What is 2 + 2?")
    print(f"[V17 Chat BOS Check] len={len(p_ids_chk)} head_ids={p_ids_chk[:4]} tail_ids={p_ids_chk[-6:]} stop_ids={sorted(p_stop_chk)}", flush=True)
    print(f"[V17 Gate 1 Val] {g1_val} (stage1_s={round(time.time() - t1_start, 1)})", flush=True)
    all_prompts = list(v15.UNSEEN_EVAL_PROMPTS) + list(v16.COMPLEX_EVAL_PROMPTS)
    g1_samples = greedy_generate_v17_kv(q_layers, emb_eff_gpu, fn_w_gpu, cfg, tok, all_prompts, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, max_new_tokens=28)
    for s in g1_samples:
        print(f"  [Gate 1] Q: {s['prompt']!r} -> A: {s['output']!r}", flush=True)
    g1_split_samples: List[Dict[str, Any]] = []
    if args.split_reality_eval:
        sr_prompts = [
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            *list(v16.COMPLEX_EVAL_PROMPTS),
        ]
        g1_split_samples = greedy_generate_v17_split_reality(
            q_layers, emb_eff_gpu, fn_w_gpu, cfg, tok, sr_prompts, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, max_new_tokens=32,
        )
        print("[V17 Gate 1 Split-Reality Thought Probes]", flush=True)
        for s in g1_split_samples:
            print(f"  [Split-Reality] Q: {s['prompt']!r} -> A: {s['output']!r} | meta={s['split_reality']}", flush=True)
    uniq_g1 = {s["output"].strip() for s in g1_samples}
    degen_g1 = sum(1 for s in g1_samples if _has_loop_degeneracy(s["output"]))
    quant_ok = g1_val["val_ppl"] <= 35.0 or (g1_val.get("val_kl", 99.0) <= 1.50 and g1_val["val_top1_agree"] >= 0.58)
    gate1_strict_ok = bool(quant_ok and len(uniq_g1) >= min(5, len(g1_samples)) and degen_g1 <= 2)
    print(f"[V17 Gate 1 Summary] strict_ok={gate1_strict_ok} quant_ok={quant_ok} uniq={len(uniq_g1)}/{len(g1_samples)} degen={degen_g1}/{len(g1_samples)}", flush=True)
    if g1_val["val_ppl"] > 60.0 or g1_val["val_top1_agree"] < 0.45 or len(uniq_g1) <= 1:
        raise RuntimeError(
            f"[V17 Gate 1 FAIL-CLOSED] val={g1_val} uniq={len(uniq_g1)} degen={degen_g1}"
        )

    # Stage 2: Quantized Replay -> Accept-Only post_cell60 C8DB + Quantized EarlyExit L29 + Final Export
    print(f"[V17 Stage 2] Replaying quantized {len(V17_INTACT_LAYERS)}L stack for post_cell60 & EarlyExit L29 (bs={eval_bs})...", flush=True)
    h29_tr, h59_tr = _replay_v17_hidden(q_layers, emb_eff_gpu, train_data["input_ids"], cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, batch_size=eval_bs)
    h29_va, h59_va = _replay_v17_hidden(q_layers, emb_eff_gpu, val_data["input_ids"], cfg, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, batch_size=eval_bs)
    torch.cuda.empty_cache()

    post60_adp, post60_rpt = _train_accept_only_post60_c8db(
        h59_tr, h59_va, train_data, val_data, emb_eff_gpu, fn_w_gpu, cfg, steps=args.post60_steps, device=device,
    )
    exported_files: List[str] = [
        fn for fn in ("config.json", "tokenizer.json", "tokenizer_config.json") if (out_dir / fn).is_file()
    ]
    assert "config.json" in exported_files and "tokenizer.json" in exported_files, "Missing config.json or tokenizer.json in out_dir!"
    if post60_adp is not None:
        c8_path = out_dir / "gemma4_31b_v17_post60.c8d"
        c8_ent = post60_adp.export_c8db_entry(domain="general")
        c8d.write_c8db_file(c8_path, [], [c8_ent])
        _, ver_c8 = c8d.read_c8db_file(c8_path)
        assert "model.language_model.norm.post_cell60" in ver_c8
        exported_files.append(c8_path.name)
        g2_samples = greedy_generate_v17_kv(q_layers, emb_eff_gpu, fn_w_gpu, cfg, tok, all_prompts, h_gpu, lut8_gpu, lut4_gpu, tern5_gpu, max_new_tokens=28, post60_adp=post60_adp)
        for s in g2_samples:
            print(f"  [Gate 2 post_cell60] Q: {s['prompt']!r} -> A: {s['output']!r}", flush=True)
    else:
        g2_samples = g1_samples
    clear_v17_gpu_cache(q_layers)

    # Quantized-Manifold EarlyExit L29 (aligned to quantized V17 top-64 logits)
    @torch.no_grad()
    def _mk_ee_split(ids_s: torch.Tensor, h29_s: torch.Tensor, h59_s: torch.Tensor) -> Dict[str, torch.Tensor]:
        ti_l, tp_l, t1_l = [], [], []
        for b0 in range(0, int(ids_s.shape[0]), 4):
            b1 = min(b0 + 4, int(ids_s.shape[0]))
            hb = h59_s[b0:b1].to(device, dtype=torch.float32)
            hn = v15.rmsn_fn(hb, fn_w_gpu, cfg["eps"])
            if post60_adp is not None:
                dh, _ = post60_adp(hn)
                hn = hn + dh.float()
            lgs = v15.apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            pr = F.softmax(lgs, dim=-1)
            tv, ti = torch.topk(pr, k=64, dim=-1)
            tv = tv / tv.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            ti_l.append(ti.cpu().to(torch.int32))
            tp_l.append(tv.cpu().to(torch.float16))
            t1_l.append(ti[..., 0].cpu().to(torch.int32))
        return {"input_ids": ids_s, "h_29": h29_s, "topk_idx": torch.cat(ti_l, 0), "topk_prob": torch.cat(tp_l, 0), "top1": torch.cat(t1_l, 0)}

    ee_tr = _mk_ee_split(train_data["input_ids"], h29_tr, h59_tr)
    ee_va = _mk_ee_split(val_data["input_ids"], h29_va, h59_va)
    ee_rpt = v14.train_early_exit_l29(ee_tr, ee_va, emb_eff_gpu, softcap, out_dir, steps=args.ee_steps, device=device)
    ee_bundle_p = out_dir / "v17_early_exit_l29_bundle.safetensors"
    ee_bytes = v15.export_v15_earlyexit_bundle(out_dir / "early_exit_l29_classifier.pt", ee_bundle_p)
    exported_files.append(ee_bundle_p.name)

    t16c_p = out_dir / "gemma4_31b_v17_lattice_glyph.t16c"
    ee_norm_p = out_dir / "early_exit_l29_norm.safetensors"
    n_norms, n_mats, t16c_bytes = pack_v17_t16c(
        q_layers, final_norm_cpu, emb_pb, cfg, t16c_p,
        vis_norms=vis_norms, vis_mats=vis_mats,
        ee_norm_path=ee_norm_p if ee_norm_p.is_file() else None,
        bsize=V17_BLOCK_SIZE,
    )
    exported_files.append(t16c_p.name)

    l1_h2h = next((st["layer1_semantic_head_to_head"] for st in layer_logs if "layer1_semantic_head_to_head" in st), None)
    report = {
        "revision": V17_REVISION, "gpu": gpu_name, "vram_gib": round(vram_gb, 2), "sys_ram_gib": round(sys_ram_gb, 1),
        "teacher_id": teacher_id, "backend": active_backend, "noncore_mlp_mode": args.noncore_mlp_mode,
        "codebooks_sha256": vqc.VQ_CODEBOOKS_SHA256,
        "null_layers": list(V17_NULL_LAYERS), "intact_layers": n_intact_done,
        "parity_l0_l5_cos": round(parity_cos, 6), "hf_already_capped": hf_already_capped,
        "layer1_semantic_head_to_head": l1_h2h,
        "corpus": corpus_stats, "vision": vis_metrics, "budget_est": budget,
        "t16c": {"file": t16c_p.name, "bytes": t16c_bytes, "gib": round(t16c_bytes / (1024**3), 4), "n_norms": n_norms, "n_mats": n_mats},
        "stage1_5_qat": qat_rpt,
        "gate1_strict_ok": gate1_strict_ok, "gate1_degen": degen_g1,
        "gate1_val": g1_val, "gate1_samples": g1_samples, "gate1_split_reality": g1_split_samples,
        "post60_c8db": post60_rpt, "gate2_samples": g2_samples,
        "early_exit_l29": ee_rpt, "early_exit_bundle_bytes": ee_bytes,
        "elapsed_s": round(time.time() - t0_all, 1),
    }
    rpt_p = out_dir / "v17_report.json"
    rpt_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    exported_files.append(rpt_p.name)

    sha_name = "SHA256SUMS_V17.txt"
    v14.write_sha256_manifest(out_dir, [out_dir / fn for fn in exported_files], manifest_name=sha_name)
    exported_files.append(sha_name)
    print(f"[V17 Export] {t16c_p.name}: {t16c_bytes / (1024**3):.4f} GiB ({n_norms} norms, {n_mats} mats) | total={report['elapsed_s']}s", flush=True)

    if drive_dir is not None:
        v14.atomic_sync_dir(out_dir, drive_dir, exported_files)
        print(f"[V17 Drive Sync] Synced {len(exported_files)} files -> {drive_dir}", flush=True)

    if os.environ.get("COLAB_AUTO_UNASSIGN", "0") == "1":
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as exc:
            print(f"[V17 Unassign Skip] {exc}", flush=True)
    return 0


def _selftest() -> int:
    """Mandatory 6-gate V17 Lattice Glyph-Core verification battery."""
    print("[V17 SELFTEST] Running 6-gate self-verification battery...", flush=True)
    failures = 0
    torch.manual_seed(2026)
    dev = torch.device("cpu")
    bsize = 64
    h64 = torch.from_numpy(pa.make_sylvester_hadamard(bsize)).float()
    lut8 = torch.from_numpy(vqc.VQ8_HALF_LUT).float()
    lut4 = torch.from_numpy(vqc.VQ4_HALF_LUT).float()
    lut16 = torch.from_numpy(vqc.VQ16_HALF_LUT).float()
    t5lut = torch.from_numpy(TERN5_LUT_NP).float()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Gate 1: Codebook SHA-256 + Gaussian SQNR (VQ8 >= 4.85, VQ4 >= 10.0, VQ16 >= 2.20 dB)
        try:
            assert vqc.verify_codebooks_sha256(), "VQ codebooks SHA-256 mismatch!"
            g8 = torch.randn((4096, 8))
            d8 = g8 @ lut8.T
            i8 = (2.0 * d8.abs() - (lut8 * lut8).sum(1)).argmax(dim=-1)
            q8 = torch.where(d8.gather(1, i8[:, None]).squeeze(1) < 0, -1.0, 1.0)[:, None] * lut8[i8]
            sqnr8 = 10.0 * math.log10(float((g8 * g8).sum() / (g8 - q8).pow(2).sum()))
            g4 = torch.randn((4096, 4))
            d4 = g4 @ lut4.T
            i4 = (2.0 * d4.abs() - (lut4 * lut4).sum(1)).argmax(dim=-1)
            q4 = torch.where(d4.gather(1, i4[:, None]).squeeze(1) < 0, -1.0, 1.0)[:, None] * lut4[i4]
            sqnr4 = 10.0 * math.log10(float((g4 * g4).sum() / (g4 - q4).pow(2).sum()))
            g16 = torch.randn((4096, 16))
            d16 = g16 @ lut16.T
            i16 = (2.0 * d16.abs() - (lut16 * lut16).sum(1)).argmax(dim=-1)
            q16 = torch.where(d16.gather(1, i16[:, None]).squeeze(1) < 0, -1.0, 1.0)[:, None] * lut16[i16]
            sqnr16 = 10.0 * math.log10(float((g16 * g16).sum() / (g16 - q16).pow(2).sum()))
            assert sqnr8 >= 4.85 and sqnr4 >= 10.0 and sqnr16 >= 2.20, f"SQNR low: {sqnr8:.3f}, {sqnr4:.3f}, {sqnr16:.3f}"
            print(f"[Gate 1 PASS] VQ SHA-256 verified | SQNR VQ8={sqnr8:.2f} dB, VQ4={sqnr4:.2f} dB, VQ16={sqnr16:.2f} dB", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 1 FAIL] {e}", flush=True)

        # Gate 2: Block-GPTQ beats RTN (VQ8 & VQ16) & VQ16+Semantic-LR beats 1-bit on correlated semantic H
        try:
            di = 128
            do = 32
            w_syn = torch.randn((do, di)) * 0.08
            z_lat = torch.randn((256, 16))
            mix = torch.randn((16, di)) * 0.6
            x_corr = z_lat @ mix + torch.randn((256, di)) * 0.10
            x_rms = torch.sqrt((x_corr * x_corr).mean(dim=0).clamp(min=1e-6))
            h_full = (x_corr.T @ x_corr) / float(x_corr.shape[0])
            acc = _BlockHessAccum(di, bsize, dev)
            acc.update(x_corr)
            h_3d, _, _ = acc.finalize()
            assert torch.allclose(_h_to_blks_rot(h_full, 1.0 / x_rms, h64, bsize), _h_to_blks_rot(h_3d, 1.0 / x_rms, h64, bsize), atol=1e-4)

            y_ref = x_corr @ w_syn.T
            _, w_vq8_gptq = quantize_vq_gptq_gpu(w_syn, x_rms, 7, h_3d, h64, bsize=bsize, lr_rank=0, x_eval=None)
            _, w_vq8_rtn = quantize_vq_gptq_gpu(w_syn, x_rms, 7, None, h64, bsize=bsize, lr_rank=0, x_eval=None)
            ratio_vq8 = float((y_ref - x_corr @ w_vq8_gptq.T).pow(2).mean().item()) / max(float((y_ref - x_corr @ w_vq8_rtn.T).pow(2).mean().item()), 1e-12)

            rec_vq16_sem, w_vq16_sem = quantize_vq_gptq_gpu(w_syn, x_rms, 9, h_3d, h64, bsize=bsize, lr_rank=8, x_eval=x_corr)
            assert rec_vq16_sem["lr_tuple"] is not None, "Expected _fit_v17_semantic_lr_int8 to fire on VQ16!"
            _, w_t5 = quantize_tern5_gptq_gpu(w_syn, x_rms, h_3d, h64, bsize=bsize, lr_rank=0, x_eval=None)
            w_1b = w_syn.sign() * w_syn.abs().mean(dim=-1, keepdim=True)
            e_1b = float((y_ref - x_corr @ w_1b.T).pow(2).mean().item())
            ratio_vq16_vs_1b = float((y_ref - x_corr @ w_vq16_sem.T).pow(2).mean().item()) / max(e_1b, 1e-12)
            ratio_t5 = float((y_ref - x_corr @ w_t5.T).pow(2).mean().item()) / max(e_1b, 1e-12)
            assert ratio_vq8 < 0.96 and ratio_t5 < 0.70 and ratio_vq16_vs_1b < 0.85, (
                f"GPTQ ratios failed: vq8={ratio_vq8:.4f}, t5={ratio_t5:.4f}, vq16_vs_1b={ratio_vq16_vs_1b:.4f}"
            )
            # Heavy-tailed sparse GeGLU OOD spike regression guard (prevents unclamped inv_s = 1/x_rms blowup)
            x_sp = torch.randn((128, di)) * torch.logspace(-3.5, 1.5, di).unsqueeze(0)
            xr_sp = torch.sqrt((x_sp * x_sp).mean(dim=0).clamp(min=1e-8))
            rec_ood, w_ood = quantize_vq_gptq_gpu(w_syn, xr_sp, 7, None, h64, bsize=bsize, lr_rank=4, x_eval=x_sp)
            x_ood = torch.randn((32, di))  # previously quiet channels now active OOD
            cos_ood = float(F.cosine_similarity((x_ood @ w_ood.T).reshape(-1), (x_ood @ w_syn.T).reshape(-1), dim=0).item())
            assert float(np.max(rec_ood["inv_s"])) <= 1.51 and cos_ood >= 0.72, (
                f"OOD SmoothQuant guard failed: max_inv_s={float(np.max(rec_ood['inv_s'])):.2f} cos_ood={cos_ood:.4f}"
            )
            print(
                f"[Gate 2 PASS] Block-GPTQ beats RTN (VQ8={ratio_vq8:.4f}) & 1-bit "
                f"(VQ16+SemLR={ratio_vq16_vs_1b:.4f}x, 5-trit={ratio_t5:.4f}x) | OOD GeGLU cos={cos_ood:.4f}",
                flush=True,
            )
        except Exception as e:
            failures += 1
            print(f"[Gate 2 FAIL] {e}", flush=True)

        # Gate 3: Exact pack -> unpack -> matmul parity (cos >= 0.999999) for VQ8, VQ4, VQ16, 5-trit
        try:
            x_m = torch.randn((16, 128))
            xr_m = torch.ones((128,))
            w_m = torch.randn((32, 128)) * 0.1
            for tag, fn in (
                ("VQ8_256", lambda: quantize_vq_gptq_gpu(w_m, xr_m, 7, None, h64, bsize=bsize, lr_rank=4, x_eval=x_m, is_cb=True)),
                ("VQ4_256", lambda: quantize_vq_gptq_gpu(w_m, xr_m, 8, None, h64, bsize=bsize, lr_rank=4, x_eval=x_m, is_cb=True)),
                ("VQ16_256", lambda: quantize_vq_gptq_gpu(w_m, xr_m, 9, None, h64, bsize=bsize, lr_rank=4, x_eval=x_m, is_cb=True)),
                ("5-trit", lambda: quantize_tern5_gptq_gpu(w_m, xr_m, None, h64, bsize=bsize, lr_rank=4, x_eval=x_m, is_cb=True)),
            ):
                rec, w_eff = fn()
                w_unp = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                cos_m = float(F.cosine_similarity((x_m @ w_unp.T).reshape(-1), (x_m @ w_eff.T).reshape(-1), dim=0).item())
                assert cos_m >= 0.999999, f"{tag} unpack parity failed: cos={cos_m:.7f}"
                prepare_v17_gpu_cache([{"projs": {"p": rec}}], dev)
                w_cached = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                cos_c = float(F.cosine_similarity((x_m @ w_cached.T).reshape(-1), (x_m @ w_eff.T).reshape(-1), dim=0).item())
                clear_v17_gpu_cache([{"projs": {"p": rec}}])
                assert cos_c >= 0.999999, f"{tag} cached unpack parity failed: cos={cos_c:.7f}"
                sc_mod = np.full((32, 2), 0.125, dtype=np.float32)
                prepare_v17_gpu_cache([{"projs": {"p": rec}}], dev)
                update_v17_pbytes_scales(rec, sc_mod)
                w_sc_c = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                clear_v17_gpu_cache([{"projs": {"p": rec}}])
                w_sc_u = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                assert float(F.cosine_similarity(w_sc_c.reshape(-1), w_sc_u.reshape(-1), dim=0).item()) >= 0.999999
                prepare_v17_gpu_cache([{"projs": {"p": rec}}], dev)
                update_v17_proj_lr(rec, torch.randn((32, 4)) * 0.02, torch.randn((4, 128)) * 0.02)
                w_lr_c = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                clear_v17_gpu_cache([{"projs": {"p": rec}}])
                w_lr_u = unpack_v17_proj_weight(rec, h64, lut8, lut4, t5lut, dev, lut16_gpu=lut16)
                assert float(F.cosine_similarity(w_lr_c.reshape(-1), w_lr_u.reshape(-1), dim=0).item()) >= 0.999999
            print("[Gate 3 PASS] Exact COLBLOCK pack->unpack->matmul parity >= 0.999999 (VQ8, VQ4, VQ16, 5-trit, cached & uncached)", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 3 FAIL] {e}", flush=True)

        # Gate 4: `.t16c` roundtrip with `sdc.verify_t16c_file` (VQ16 + VQ8 + VQ4 + 5-trit + 3b_gauss embed + tiny vision)
        try:
            cfg_t = {"d_mod": 64, "vocab_size": 128, "n_layers": 1, "ff": 128, "layer_types": ["sliding_attention"]}
            emb_pb, _ = _pack_3b_gauss_matrix(torch.randn((128, 64)) * 0.1, 64, h64, None, dev)
            r_vq8, _ = quantize_vq_gptq_gpu(torch.randn((64, 64)) * 0.1, torch.ones(64), 7, None, h64, bsize=64, is_cb=True)
            r_vq4, _ = quantize_vq_gptq_gpu(torch.randn((64, 64)) * 0.1, torch.ones(64), 8, None, h64, bsize=64, is_cb=True)
            r_t5, _ = quantize_tern5_gptq_gpu(torch.randn((64, 64)) * 0.1, torch.ones(64), None, h64, bsize=64, is_cb=True)
            r_m, _ = quantize_vq_gptq_gpu(torch.randn((128, 64)) * 0.1, torch.ones(64), 9, None, h64, bsize=64, is_cb=True)
            r_d, _ = quantize_vq_gptq_gpu(torch.randn((64, 128)) * 0.1, torch.ones(128), 9, None, h64, bsize=64, is_cb=True)
            lyr0 = {
                "layer_idx": 0, "is_full": False,
                "g_in": torch.ones(64), "g_pa": torch.ones(64), "g_pf": torch.ones(64), "g_pff": torch.ones(64),
                "g_qn": torch.ones(16), "g_kn": torch.ones(16), "layer_scalar": torch.ones(1),
                "projs": {
                    "self_attn.q_proj": r_vq4, "self_attn.k_proj": r_t5, "self_attn.v_proj": r_t5, "self_attn.o_proj": r_vq8,
                    "mlp.gate_proj": r_m, "mlp.up_proj": r_m, "mlp.down_proj": r_d,
                },
            }
            v_pb, v_inv, v_lr, v_weff = quantize_3b_gauss_gptq_gpu(
                torch.randn((64, 64)) * 0.1, torch.linspace(0.2, 5.0, 64), None, h64, bsize=64, lr_rank=8, x_eval=torch.randn((64, 64))
            )
            u_vg, sc_vg, _ = v90.unpack_tile16_headers_and_units(v_pb, 64, 64, 64, 6, h64)
            w_vg_rec = v90.reconstruct_from_headers(u_vg, sc_vg, None, torch.from_numpy(v_inv), h64) + v90._lr_tuple_to_dense(v_lr, dev)
            cos_vg = float(F.cosine_similarity(v_weff.reshape(-1), w_vg_rec.reshape(-1), dim=0).item())
            assert cos_vg >= 0.999999, f"3b_gauss GPTQ pack->unpack parity failed: cos={cos_vg:.7f}"
            if os.name != "nt":
                lib_fq_t = v90._compile_fast_quant(tmp_dir / "libfast_quant_selftest.so")
                assert lib_fq_t is not None, "Expected libfast_quant on POSIX selftest"
                w_fq_t = torch.randn((64, 64)) * 0.1
                pb_fq, rec_fq = _pack_3b_gauss_matrix(w_fq_t, 64, h64, lib_fq_t, dev)
                cos_fq = float(F.cosine_similarity(w_fq_t.reshape(-1), rec_fq.reshape(-1), dim=0).item())
                assert pb_fq.ndim == 1 and pb_fq.dtype == np.uint8 and cos_fq > 0.90, f"fast_quant 3b_gauss parity failed: cos={cos_fq:.4f}"
                emb_fq_pb, emb_fq_eff = pack_embed_3b_gauss(w_fq_t, 64, h64, lib_fq_t, dev, chunk_rows=32)
                cos_efq = float(F.cosine_similarity(w_fq_t.reshape(-1), emb_fq_eff.float().reshape(-1), dim=0).item())
                assert emb_fq_pb.ndim == 1 and cos_efq > 0.90, f"fast_quant embed parity failed: cos={cos_efq:.4f}"
            w_vt = torch.randn((64, 64)) * 0.1
            q8_pb, q8_rec = v17v.pack_q8_sym_fwht_gpu(w_vt, 64, h64)
            q8_dec = v17v.decode_vis_t16c_mat(q8_pb, 64, 64, 64, 8, h64)
            assert len(q8_pb) == len(pa.pack_chunk_sym8_tile16(w_vt.numpy(), block_size=64, has_fwht=True))
            assert float(F.cosine_similarity(q8_rec.reshape(-1), q8_dec.reshape(-1), dim=0).item()) >= 0.999999
            v4_pb, v4_lr, v4_rec = v17v.pack_4b_lloyd_svd_fwht_gpu(w_vt, 64, h64, lr_rank=8)
            v4_dec = v17v.decode_vis_t16c_mat(v4_pb, 64, 64, 64, 4, h64, lr_tuple=v4_lr)
            assert float(F.cosine_similarity(v4_rec.reshape(-1), v4_dec.reshape(-1), dim=0).item()) >= 0.999999
            v_mats = [
                {"name": "model.vision_tower.patch_embedder.input_proj.weight", "do": 64, "di": 64, "bsize": 64, "n_bits": 8, "is_asym": False, "is_cb": False, "has_fwht": True, "pbytes": q8_pb, "inv_s": None, "lr_tuple": None},
                {"name": "model.vision_tower.encoder.layers.2.self_attn.q_proj.linear.weight", "do": 64, "di": 64, "bsize": 64, "n_bits": 4, "is_asym": False, "is_cb": False, "has_fwht": True, "pbytes": v4_pb, "inv_s": None, "lr_tuple": v4_lr},
            ]
            v_norms = [("model.vision_tower.std_bias", np.zeros(64, dtype="<f4"))]
            t16c_p = tmp_dir / "tiny_v17.t16c"
            nn_c, nm_c, nb_c = pack_v17_t16c([lyr0], torch.ones(64), emb_pb, cfg_t, t16c_p, vis_norms=v_norms, vis_mats=v_mats, bsize=64)
            ver = sdc.verify_t16c_file(t16c_p)
            assert ver["n_mats"] == 10 and ver["colblock_mats"] == 7 and nn_c == 9 and nm_c == 10
            q_ld, fn_ld, emb_pb_ld, emb_eff_ld, vn_ld, vm_ld = load_v17_t16c_checkpoint(t16c_p, cfg_t, h64, dev)
            assert len(q_ld) == 1 and len(q_ld[0]["projs"]) == 7 and len(vn_ld) == 1 and len(vm_ld) == 2
            assert np.array_equal(emb_pb_ld, emb_pb) and emb_eff_ld.shape == (128, 64) and fn_ld.shape == (64,)
            assert q_ld[0]["projs"]["self_attn.q_proj"]["pbytes"] == r_vq4["pbytes"]
            cfg_j = tmp_dir / "config.json"
            cfg_j.write_text(json.dumps({"text_config": {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1, "layer_types": ["sliding_attention"], "vocab_size": 128}}), encoding="utf-8")
            assert _extract_cfg_from_json(cfg_j)["d_mod"] == 64
            sha_m = v14.write_sha256_manifest(tmp_dir, [t16c_p], manifest_name="SHA256SUMS_V17.txt")
            assert sha_m.is_file() and t16c_p.name in sha_m.read_text(encoding="utf-8")
            print(f"[Gate 4 PASS] V17 `.t16c` roundtrip verified ({nb_c} B, {nm_c} mats, 7 COLBLOCK incl. VQ16)", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 4 FAIL] {e}", flush=True)

        # Gate 5: Full 60L + 27L Hybrid/Q8 Vision + Embed byte budget for VQ16 & VQ8
        try:
            bgt16 = compute_v17_byte_budget(noncore_mlp_mode="vq16")
            bgt8 = compute_v17_byte_budget(noncore_mlp_mode="vq8")
            assert bgt16["intact_layers"] == 60 and bgt16["null_layers"] == 0
            assert bgt16["text_gib"] <= 5.45 and bgt16["total_gib"] <= 5.85 and bgt16["total_max_q8_gib"] <= 6.05, f"VQ16 budget exceeded: {bgt16}"
            assert bgt8["text_gib"] <= 5.95 and bgt8["total_gib"] <= 6.30 and bgt8["total_max_q8_gib"] <= 6.50, f"VQ8 budget exceeded: {bgt8}"
            print(
                f"[Gate 5 PASS] Byte budget verified (60L) | VQ16: {bgt16['text_gib']:.4f} text / {bgt16['total_gib']:.4f}..{bgt16['total_max_q8_gib']:.4f} GiB full "
                f"| VQ8: {bgt8['text_gib']:.4f} text / {bgt8['total_gib']:.4f}..{bgt8['total_max_q8_gib']:.4f} GiB full",
                flush=True,
            )
        except Exception as e:
            failures += 1
            print(f"[Gate 5 FAIL] {e}", flush=True)

        # Gate 6: Corpus decontamination + `<|channel>` template + KV-cache vs full-sequence parity (incl. VQ16)
        try:
            assert "<|channel>thought\n<channel|>" in v15.format_gemma4_chat_prompt("hi")
            assert not v15.is_decontaminated_text("What is the capital of France?")
            assert v15.is_decontaminated_text("Solve x^2 - 5x + 6 = 0 step by step.")
            assert _has_loop_degeneracy("To find the speed in the same same same same")
            assert _has_loop_degeneracy("////////") and not _has_loop_degeneracy("Let the ball cost x dollars, so x = 0.05.")
            cfg_kv = {"d_mod": 64, "vocab_size": 64, "eps": 1e-6, "escale": 8.0, "softcap": 30.0, "nh": 4, "nkv_s": 2, "nkv_f": 2, "hd_s": 16, "hd_f": 16, "part_l": 0.5, "part_g": 0.5, "theta_l": 1e4, "theta_g": 1e6, "window": 4, "k_eq_v": True}
            def _mk_l(idx: int, is_f: bool) -> Dict[str, Any]:
                rq, _ = quantize_vq_gptq_gpu(torch.randn((64, 64)) * 0.1, torch.ones(64), 8, None, h64, bsize=64, lr_rank=4)
                rk, _ = quantize_tern5_gptq_gpu(torch.randn((32, 64)) * 0.1, torch.ones(64), None, h64, bsize=64, lr_rank=4)
                ro, _ = quantize_vq_gptq_gpu(torch.randn((64, 64)) * 0.1, torch.ones(64), 7, None, h64, bsize=64, lr_rank=4)
                rg, _ = quantize_vq_gptq_gpu(torch.randn((128, 64)) * 0.1, torch.ones(64), 9, None, h64, bsize=64, lr_rank=4)
                ru, _ = quantize_vq_gptq_gpu(torch.randn((128, 64)) * 0.1, torch.ones(64), 9, None, h64, bsize=64, lr_rank=4)
                rd, _ = quantize_vq_gptq_gpu(torch.randn((64, 128)) * 0.1, torch.ones(128), 9, None, h64, bsize=64, lr_rank=4)
                pr = {"self_attn.q_proj": rq, "self_attn.k_proj": rk, "self_attn.o_proj": ro, "mlp.gate_proj": rg, "mlp.up_proj": ru, "mlp.down_proj": rd}
                if not is_f:
                    rv, _ = quantize_tern5_gptq_gpu(torch.randn((32, 64)) * 0.1, torch.ones(64), None, h64, bsize=64, lr_rank=4)
                    pr["self_attn.v_proj"] = rv
                return {"layer_idx": idx, "is_full": is_f, "g_in": torch.ones(64), "g_pa": torch.ones(64), "g_pf": torch.ones(64), "g_pff": torch.ones(64), "g_qn": torch.ones(16), "g_kn": torch.ones(16), "layer_scalar": torch.ones(1), "projs": pr}
            stack_kv = [_mk_l(0, False), {"layer_idx": 1, "is_full": False, "is_null": True, "layer_scalar": torch.tensor([0.75]), "projs": {}}, _mk_l(2, True)]
            emb_kv = torch.randn((64, 64)) * 0.1
            ids_kv = torch.randint(0, 64, (1, 7))
            cs_s, sn_s = v15.make_rope_tables(16, 1e4, 8, 16, dev)
            cs_g, sn_g = v15.make_rope_tables(16, 1e6, 8, 16, dev)
            h_full = F.embedding(ids_kv, emb_kv) * 8.0
            for lyr in stack_kv:
                cr, sr = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                h_full = forward_v17_q_layer(h_full, lyr, cfg=cfg_kv, cs_r=cr, sn_r=sr, h_gpu=h64, lut8_gpu=lut8, lut4_gpu=lut4, tern5_gpu=t5lut)
            caches = [{}, {}, {}]
            h_pref = F.embedding(ids_kv[:, :5], emb_kv) * 8.0
            for i, lyr in enumerate(stack_kv):
                cr, sr = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                h_pref = forward_v17_q_layer(h_pref, lyr, cfg=cfg_kv, cs_r=cr, sn_r=sr, h_gpu=h64, lut8_gpu=lut8, lut4_gpu=lut4, tern5_gpu=t5lut, kv_cache=caches[i], pos_offset=0)
            h_step = h_pref[:, -1:, :]
            for pos in (5, 6):
                h_step = F.embedding(ids_kv[:, pos : pos + 1], emb_kv) * 8.0
                for i, lyr in enumerate(stack_kv):
                    cr, sr = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                    h_step = forward_v17_q_layer(h_step, lyr, cfg=cfg_kv, cs_r=cr, sn_r=sr, h_gpu=h64, lut8_gpu=lut8, lut4_gpu=lut4, tern5_gpu=t5lut, kv_cache=caches[i], pos_offset=pos)
            diff = float((h_full[:, -1:, :] - h_step).abs().max().item())
            assert diff < 1e-4, f"KV-cache parity mismatch: max_abs_diff={diff}"
            prepare_v17_gpu_cache(stack_kv, dev)
            h_full_c = F.embedding(ids_kv, emb_kv) * 8.0
            for lyr in stack_kv:
                cr, sr = (cs_g, sn_g) if lyr["is_full"] else (cs_s, sn_s)
                h_full_c = forward_v17_q_layer(h_full_c, lyr, cfg=cfg_kv, cs_r=cr, sn_r=sr, h_gpu=h64, lut8_gpu=lut8, lut4_gpu=lut4, tern5_gpu=t5lut)
            assert float((h_full - h_full_c).abs().max().item()) < 1e-4, "Activation-FWHT vs unpack parity mismatch!"
            class _TinyTok:
                eos_token_id = 63
                def encode(self, _s, add_special_tokens=True):
                    return [1, 2, 3, 4]
                def decode(self, ids_d, skip_special_tokens=False):
                    return " ".join(str(x) for x in ids_d)
            sr_out = greedy_generate_v17_split_reality(
                stack_kv, emb_kv, torch.ones(64), cfg_kv, _TinyTok(), ["test"], h64, lut8, lut4, t5lut,
                max_new_tokens=6, split_margin=100.0, split_entropy_min=0.0, split_max_steps=3,
            )
            bos_ids_t, stop_ids_t = _encode_gemma4_chat_ids(_TinyTok(), "hi")
            assert bos_ids_t[0] == 2 and 106 in stop_ids_t and 63 in stop_ids_t
            assert len(sr_out) == 1 and sr_out[0]["split_reality"] is not None and sr_out[0]["tokens"] > 0
            tr_q = {
                "input_ids": torch.randint(0, 64, (4, 8)),
                "topk_idx": torch.arange(8).view(1, 1, 8).expand(4, 8, 8).contiguous(),
                "topk_prob": torch.full((4, 8, 8), 0.125),
                "top1": torch.zeros((4, 8), dtype=torch.long),
            }
            fn_healed, qat_t_rpt = train_stage1_5_e2e_scale_norm_qat(
                stack_kv, emb_kv, torch.ones(64), tr_q, tr_q, cfg_kv, h64, lut8, lut4, t5lut, qat_steps=4, lr=2e-3
            )
            assert fn_healed.shape == (64,) and "best" in qat_t_rpt and "val_kl" in qat_t_rpt["best"]
            _, p60_rpt = _train_accept_only_post60_c8db(
                torch.randn((4, 8, 64)), torch.randn((2, 8, 64)), tr_q,
                {k: v[:2] for k, v in tr_q.items()}, emb_kv, fn_healed, cfg_kv, steps=2, device=dev,
            )
            assert "post" in p60_rpt
            adp_chk = v16.V16GlyphGapAdapter(64, rank=8, n_experts=4, top_k=2, c8_name="model.language_model.norm.post_cell60")
            assert adp_chk.export_c8db_entry(domain="general")["name"] == "model.language_model.norm.post_cell60"
            clear_v17_gpu_cache(stack_kv)
            print(f"[Gate 6 PASS] Decontamination, <|channel>, KV & Act-FWHT parity (diff={diff:.2e}), STE-LR QAT, post_cell60 & Split-Reality verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 6 FAIL] {e}", flush=True)

    print(f"[V17 SELFTEST] Completed with {failures} failures.", flush=True)
    return 0 if failures == 0 else failures


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Language-U V17 Lattice Glyph-Core GPU Pipeline")
    ap.add_argument("--selftest", action="store_true", help="Run 6-gate offline self-verification battery")
    ap.add_argument("--run", action="store_true", help="Execute full Stage 0-2 V17 GPU pipeline")
    ap.add_argument("--teacher-model", default="auto")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--out-dir", default="/content/v17_outputs")
    ap.add_argument("--drive-dir", default="")
    ap.add_argument("--calib-seqs", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--qat-steps", type=int, default=120, help="Stage 1.5 E2E Logit-KL STE-LR, scale & norm healing steps")
    ap.add_argument("--post60-steps", type=int, default=250)
    ap.add_argument("--ee-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--noncore-mlp-mode", choices=["vq16", "vq8"], default="vq8")
    ap.add_argument("--resume-t16c", default="auto", help="Resume from existing .t16c ('auto', path, or 'none')")
    ap.add_argument("--split-reality-eval", action="store_true", help="Run Gate 1 Split-Reality bifurcation & L29 resonance probes")
    ap.add_argument("--skip-vision", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if args.selftest:
        return _selftest()
    if args.run:
        return run_v17_pipeline(args)
    print("Specify --selftest or --run", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
