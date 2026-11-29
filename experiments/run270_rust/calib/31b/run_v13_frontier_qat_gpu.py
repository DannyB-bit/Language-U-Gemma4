#!/usr/bin/env python3
"""Language-U V13: Frontier Fresh-Domain + Bitplane-STE + Core-LR + Joint Vision + 1600-Step Assistant QAT.

Resumes directly from the finished SHA-256-verified V12.5 `.t16c` checkpoint
(`gemma4_31b_v12_5_atlas_cascade.t16c`, or any valid T16C v3 atlas checkpoint via
`--init-t16c`) while staying strictly below the V10 byte budget (<= 6.274 GiB `.t16c`)
and Pi 4 6.50 GiB RAM ceiling.

Five integrated training upgrades over V12.5:
  1. Disjoint Fresh Multi-Domain Calibration Corpus (`N_TEXT <= 1280` + `N_VLM <= 160`):
     Samples open-domain factual/science QA (`ai2_arc`, `openbookqa`, `hellaswag`),
     offset math/science (`gsm8k[1200:]`, `sciq[1200:]`), code (`mbpp` test/val/prompt),
     and fresh COCO images (`val[136:340]`), strictly vetted by Rule-2 holdout 4-gram checks
     while anchoring `perm_pi` to V12.5's Stage-1 permutation (`cos >= 0.975` fail-closed).
  2. Teacher-Fitted Core Int8 Low-Rank Expansion (+2.09 MiB at r=4 inside <= 6.274 GiB):
     Fits rank-4 INT8 ALS adapters on `mlp.down_proj` for all 15 unadapted Cognitive Core
     layers (`20..55`) plus fragile layers `[0, 1]` (preserving ~1.7 MiB Pi 4 memory margin).
  3. Smooth E2E QAT (`3.5e-5`, KL + Teacher-Top1 CE) + Apples-to-Apples Fixed Anchor Val:
     Evaluates both V13's multi-domain val set and V12/V12.5's held-out Stage-1 anchor cleanly,
     with optional `--enable-bitplane-ste` trust-region hysteresis flips behind an experiment flag.
  4. Optional Joint Vision-LM Grounding (`--vis-steps N`, 3-bit H64 STE, relative hook tolerance):
     Tunes `embed_vision.embedding_projection.weight` through the finalized 60-layer Student LM.
  5. Supports `--mode full|assistant-only|e2e-only`: Fast 1-2 CU Assistant-only (`1600`-step 4-step
     rollout Q4/Q2 + `BHDR-256` `5000`-step + CRTR/C8DB) or full upgraded run.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import ctypes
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_assistant_t16c as pa  # noqa: E402
import pack_t16c_v3 as p3  # noqa: E402
import run_v7_0_fullrank_crtr_gpu as v70  # noqa: E402
import run_v9_0_sparse_spinquant_qat_gpu as v90  # noqa: E402
import run_v9_3_e2e_kl_qat_gpu as v93  # noqa: E402
import run_v10_cortical_cascade_gpu as v10  # noqa: E402
import run_v12_atlas_cascade_gpu as v12  # noqa: E402
import run_v12_5_atlas_cascade_gpu as v12_5  # noqa: E402
import spatial_district_converter as sdc  # noqa: E402
import train_assistant_v7_byte_head as bhmod  # noqa: E402
import train_c8d_pattern_bank as c8d  # noqa: E402
import train_cortical_router as crtr  # noqa: E402
import v4_corpus as vc  # noqa: E402

V13_PIPELINE_REVISION = "v13_0_frontier_fresh_bitplane_ste_lr18_vis_ast1600_bhdr256"

OUT_DIR = Path(os.environ.get("V13_OUT_DIR", "/content/v13_outputs"))
CKPT_DIR = OUT_DIR / "ckpt_v13"
_drv_env = os.environ.get("V13_DRIVE_DIR", "").strip()
DRIVE_DIR: Optional[Path] = Path(_drv_env) if _drv_env else None
DEFAULT_INIT_T16C = Path(
    os.environ.get(
        "V13_INIT_T16C",
        "/content/drive/MyDrive/gemma4_v12_atlas_cascade/gemma4_31b_v12_atlas_cascade.t16c",
    )
)

OUT_T16C = OUT_DIR / "gemma4_31b_v13_frontier_qat.t16c"
OUT_CRTR = OUT_DIR / "gemma4_31b_v13_router.crtr"
OUT_HEAD_CRTR = OUT_DIR / "gemma4_31b_v13_head_router.crtr"
OUT_C8D = OUT_DIR / "gemma4_31b_v13_c8d.c8d"
OUT_AST_Q2 = OUT_DIR / "gemma4_31b_v13_assistant_body_q2.t16c"
OUT_AST_Q4 = OUT_DIR / "gemma4_31b_v13_assistant_body_q4.t16c"
OUT_BHDR = OUT_DIR / "gemma4_31b_v13_assistant.bhdr"
OUT_REPORT = OUT_DIR / "v13_report.json"

V13_BLOCK_SIZE = v12.V12_BLOCK_SIZE
V13_EARLY_LAYER = v12.V12_EARLY_LAYER
V13_CORE_LR_RANK = 4
V13_ALS_DOWN_LAYERS = frozenset({0, 1}) | (v12.V12_COGNITIVE_CORE_LAYERS - {59})
V13_FLIP_MLP_CORE_LAYERS = v12.V12_COGNITIVE_CORE_LAYERS
V13_FLIP_EARLY_DOWN_LAYERS = frozenset({0, 1, 2, 3})
MAX_V13_T16C_BYTES = 6_736_000_000  # Strictly < V10 6,736,753,408 B & <= 6.2734 GiB

_GAUSS3_LV = (-7.430, -5.430, -3.270, -1.270, 1.270, 3.270, 5.430, 7.430)
_GAUSS3_MID = (-6.430, -4.350, -2.270, 0.0, 2.270, 4.350, 6.430)


def get_v13_proj_spec(
    l_idx: int, pname: str, is_full: Optional[bool] = None, lr_rank: int = V13_CORE_LR_RANK
) -> Tuple[int, int, int, bool, bool]:
    """V13 projection quantization + INT8 low-rank spec keeping size safely below Pi 4 ceiling."""
    mode, bsz, lrr, is_rm, is_cb = v12.get_v12_proj_spec(l_idx, pname, is_full)
    if pname == "mlp.down_proj" and l_idx in V13_ALS_DOWN_LAYERS and lrr == 0 and lr_rank > 0:
        return (mode, bsz, int(lr_rank), is_rm, is_cb)
    return (mode, bsz, lrr, is_rm, is_cb)


def compute_v13_budget_bytes(
    *,
    vocab_size: int = 262144,
    d_mod: int = v12.V12_D_MOD,
    n_layers: int = v12.V12_N_LAYERS,
    nh: int = 32,
    nkv_s: int = 16,
    nkv_f: int = 4,
    hd_s: int = 256,
    hd_f: int = 512,
    ff: int = v12.V12_FF,
    vision_bytes: int = 237_253_152,
    lr_rank: int = V13_CORE_LR_RANK,
) -> Dict[str, object]:
    """Exact byte census verifying V13 stays strictly below V10's `.t16c` footprint."""
    embed_b = p3.expected_tile16_bytes(vocab_size, d_mod, V13_BLOCK_SIZE, 3, False) + 256
    attn_b = mlp_b = lr_b = added_lr_cnt = 0
    tern5_cnt = attn_1b_cnt = 0
    unprotected_cores: List[int] = []

    for l_idx in range(n_layers):
        is_f = l_idx in v12.GLOBAL_ATTN_LAYERS
        nkv, hd = (nkv_f, hd_f) if is_f else (nkv_s, hd_s)
        q_dim, kv_dim = nh * hd, nkv * hd
        attn_shapes: List[Tuple[str, int, int]] = [
            ("self_attn.q_proj", q_dim, d_mod),
            ("self_attn.k_proj", kv_dim, d_mod),
            ("self_attn.o_proj", d_mod, q_dim),
        ]
        if not is_f:
            attn_shapes.append(("self_attn.v_proj", kv_dim, d_mod))
        for pn, do, di in attn_shapes:
            mode, bsz, lrr, _, _ = get_v13_proj_spec(l_idx, pn, is_f, lr_rank=lr_rank)
            nb, asym = p3.MODE_TO_T16C[mode]
            if mode == 1:
                tern5_cnt += 1
            if (nb & 0x1F) == 1:
                attn_1b_cnt += 1
            attn_b += p3.expected_tile16_bytes(do, di, bsz, nb, asym) + 128 + di * 4
            if lrr > 0:
                lr_b += do * 4 + lrr * 4 + do * lrr + lrr * di

        m_down = get_v13_proj_spec(l_idx, "mlp.down_proj", is_f, lr_rank=lr_rank)[0]
        if l_idx in v12.V12_COGNITIVE_CORE_LAYERS and (p3.MODE_TO_T16C[m_down][0] & 0x1F) < 2:
            unprotected_cores.append(l_idx)

        for pn, do, di in (
            ("mlp.gate_proj", ff, d_mod),
            ("mlp.up_proj", ff, d_mod),
            ("mlp.down_proj", d_mod, ff),
        ):
            mode, bsz, lrr, _, _ = get_v13_proj_spec(l_idx, pn, is_f, lr_rank=lr_rank)
            _, _, lrr12, _, _ = v12.get_v12_proj_spec(l_idx, pn, is_f)
            if lrr > lrr12:
                added_lr_cnt += 1
            nb, asym = p3.MODE_TO_T16C[mode]
            if mode == 1:
                tern5_cnt += 1
            mlp_b += p3.expected_tile16_bytes(do, di, bsz, nb, asym) + 128 + di * 4
            if lrr > 0:
                lr_b += do * 4 + lrr * 4 + do * lrr + lrr * di

    total_b = embed_b + vision_bytes + attn_b + mlp_b + lr_b
    v12_b = int(v12.compute_v12_budget_bytes()["total_t16c_bytes"])
    return {
        "embed_bytes": embed_b,
        "vision_bytes": vision_bytes,
        "attn_bytes": attn_b,
        "mlp_bytes": mlp_b,
        "low_rank_bytes": lr_b,
        "added_core_down_lr_count": added_lr_cnt,
        "delta_vs_v12_mib": round((total_b - v12_b) / (1024**2), 2),
        "total_t16c_bytes": total_b,
        "total_t16c_gib": round(total_b / (1024**3), 4),
        "tern5_cnt": tern5_cnt,
        "attn_1b_cnt": attn_1b_cnt,
        "unprotected_cores": unprotected_cores,
    }


def unpack_planes_to_indices(
    planes_u8: torch.Tensor,
    mode_i: int,
    d_out: int,
    d_in: int,
    bsize: int,
    bits_tbl: torch.Tensor,
) -> torch.Tensor:
    """Decode packed bitplanes `[n_tiles, n_blks, eff_bits, bpr, 16]` -> `[d_out, n_blks, bsize]` uint8 levels."""
    nb_m, _ = p3.MODE_TO_T16C[mode_i]
    eff_bits = nb_m & 0x1F
    n_tiles, n_blks, pl_bits, bpr, _ = planes_u8.shape
    assert pl_bits == eff_bits and n_blks * bsize == d_in
    assert bits_tbl.shape == (256, 8)
    qi = bits_tbl[planes_u8[:, :, 0].long()].clone()
    for p in range(1, eff_bits):
        qi.bitwise_or_(bits_tbl[planes_u8[:, :, p].long()] << p)
    return qi.permute(0, 3, 1, 2, 4).reshape(n_tiles * 16, n_blks, bsize)[:d_out].contiguous()


def pack_units_to_planes(
    qi_flat: torch.Tensor,
    mode_i: int,
    d_out: int,
    d_in: int,
    bsize: int,
) -> torch.Tensor:
    """Exact vectorized inverse of `unpack_planes_to_units` / `unpack_planes_to_indices`."""
    nb_m, _ = p3.MODE_TO_T16C[mode_i]
    eff_bits = nb_m & 0x1F
    assert qi_flat.shape == (d_out, d_in // bsize, bsize), f"Unexpected qi_flat shape {qi_flat.shape}"
    n_tiles = (d_out + 15) // 16
    n_blks = d_in // bsize
    bpr = bsize // 8
    pad_rows = n_tiles * 16 - d_out
    if pad_rows > 0:
        q_pad = torch.cat(
            [qi_flat, torch.zeros((pad_rows, n_blks, bsize), dtype=qi_flat.dtype, device=qi_flat.device)],
            dim=0,
        )
    else:
        q_pad = qi_flat
    q5 = q_pad.reshape(n_tiles, 16, n_blks, bpr, 8).permute(0, 2, 3, 1, 4).to(torch.int32)
    bit_w = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=q5.device, dtype=torch.int32)
    planes = torch.empty((n_tiles, n_blks, eff_bits, bpr, 16), device=q5.device, dtype=torch.uint8)
    for p in range(eff_bits):
        planes[:, :, p] = (((q5 >> p) & 1) * bit_w).sum(dim=-1).to(torch.uint8)
    return planes


class _BitSerialFlipGradFn(torch.autograd.Function):
    """Differentiable bit-serial linear layer that also accumulates signed bit-flip hysteresis votes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        sc: torch.Tensor,
        bi: Optional[torch.Tensor],
        planes_u8: torch.Tensor,
        inv_s: Optional[torch.Tensor],
        h_mat: torch.Tensor,
        bits_tbl: torch.Tensor,
        lv_tbl: torch.Tensor,
        mode_i: int,
        flip_votes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        dev = x.device
        dt = x.dtype
        do, n_blks = sc.shape
        bsize = int(h_mat.shape[0])
        di = n_blks * bsize
        p_dev = planes_u8 if planes_u8.device == dev else planes_u8.to(dev, non_blocking=True)
        inv_dev = None if inv_s is None else (inv_s if inv_s.device == dev else inv_s.to(dev, non_blocking=True))
        with torch.no_grad():
            units = v93.unpack_planes_to_units(p_dev, mode_i, do, di, bsize, bits_tbl, lv_tbl)
            w_eff = v93._assemble_w_eff(units, sc.detach(), bi.detach() if bi is not None else None, inv_dev, h_mat)
            y = F.linear(x, w_eff)
            del units, w_eff
        ctx.save_for_backward(x, sc, bi if bi is not None else torch.empty(0, device=dev))
        ctx.has_bi = bi is not None
        ctx.planes_u8 = planes_u8
        ctx.inv_s = inv_s
        ctx.h_mat = h_mat
        ctx.bits_tbl = bits_tbl
        ctx.lv_tbl = lv_tbl
        ctx.mode_i = mode_i
        ctx.flip_votes = flip_votes
        return y.to(dt)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, sc, bi_saved = ctx.saved_tensors
        bi = bi_saved if ctx.has_bi else None
        dev = x.device
        dt = x.dtype
        do, n_blks = sc.shape
        bsize = int(ctx.h_mat.shape[0])
        di = n_blks * bsize
        p_dev = ctx.planes_u8 if ctx.planes_u8.device == dev else ctx.planes_u8.to(dev, non_blocking=True)
        inv_dev = None if ctx.inv_s is None else (ctx.inv_s if ctx.inv_s.device == dev else ctx.inv_s.to(dev, non_blocking=True))
        gy_f = grad_y.reshape(-1, do).to(dt)
        x_f = x.reshape(-1, di).to(dt)

        grad_x = grad_sc = grad_bi = None
        with torch.no_grad():
            units = v93.unpack_planes_to_units(p_dev, ctx.mode_i, do, di, bsize, ctx.bits_tbl, ctx.lv_tbl)
            if ctx.needs_input_grad[0]:
                w_eff = v93._assemble_w_eff(units, sc.detach(), bi.detach() if bi is not None else None, inv_dev, ctx.h_mat)
                grad_x = (gy_f @ w_eff).reshape_as(x)
                del w_eff
            need_rot = ctx.needs_input_grad[1] or (ctx.has_bi and ctx.needs_input_grad[2]) or (ctx.flip_votes is not None)
            if need_rot:
                x_s = x_f * inv_dev.unsqueeze(0) if inv_dev is not None else x_f
                x_tilde = (x_s.reshape(-1, bsize) @ ctx.h_mat).reshape(-1, di)
                gw_rot = (gy_f.T @ x_tilde).reshape(do, n_blks, bsize)
                if ctx.needs_input_grad[1]:
                    grad_sc = (gw_rot * units).sum(dim=-1).to(sc.dtype)
                if ctx.has_bi and ctx.needs_input_grad[2]:
                    grad_bi = gw_rot.sum(dim=-1).to(bi.dtype)
                if ctx.flip_votes is not None:
                    sig_step = (-gw_rot.float() * sc.detach().abs().unsqueeze(-1))
                    s_rms = sig_step.pow(2).mean().sqrt().clamp(min=1e-12)
                    delta_i8 = torch.clamp(torch.round(4.0 * sig_step / s_rms), -12, 12).to(torch.int8)
                    mask = delta_i8.abs() >= 5
                    if mask.any():
                        fv_flat = ctx.flip_votes.reshape(-1)
                        flat_mask = mask.reshape(-1)
                        idx_dst = torch.nonzero(flat_mask, as_tuple=False).squeeze(1)
                        vals_dst = delta_i8.reshape(-1)[flat_mask].to(torch.int16)
                        if fv_flat.device.type == "cpu" and idx_dst.device.type != "cpu":
                            idx_dst = idx_dst.cpu()
                            vals_dst = vals_dst.cpu()
                        fv_flat[idx_dst] = torch.clamp(fv_flat[idx_dst].to(torch.int16) + vals_dst, -127, 127).to(torch.int8)
                        del idx_dst, vals_dst
                    del sig_step, delta_i8, mask
                del x_s, x_tilde, gw_rot
            del units
        return grad_x, grad_sc, grad_bi, None, None, None, None, None, None, None


def bitserial_linear_v13(
    x: torch.Tensor,
    proj: dict,
    bits_tbl: torch.Tensor,
    lv_tbls: Dict[int, torch.Tensor],
    h_mat: torch.Tensor,
    use_ste_lr: bool = True,
    collect_flips: bool = False,
) -> torch.Tensor:
    """Apply quantized BitSerial projection + optional INT8 low-rank residual & flip votes."""
    mode_i = int(proj["mode_i"])
    dt = h_mat.dtype
    fv = proj.get("flip_votes") if collect_flips else None
    y = _BitSerialFlipGradFn.apply(
        x.to(dt),
        proj["sc"],
        proj["bi"],
        proj["planes_u8"],
        proj["inv_s"],
        h_mat,
        bits_tbl,
        lv_tbls[mode_i],
        mode_i,
        fv,
    )
    if proj["u_lr"] is not None:
        if use_ste_lr:
            u_e, v_e = v93.ste_int8_lr(proj["u_lr"], proj["v_lr"])
        else:
            su = (proj["u_lr"].detach().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
            sv = (proj["v_lr"].detach().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
            u_e = torch.clamp(torch.round(proj["u_lr"] / su), -127.0, 127.0) * su
            v_e = torch.clamp(torch.round(proj["v_lr"] / sv), -127.0, 127.0) * sv
        lr_y = F.linear(F.linear(x.float(), v_e), u_e)
        y = y.float() + lr_y
    return y.float()


def forward_layer_v13(
    x: torch.Tensor,
    lyr: dict,
    *,
    is_f: bool,
    k_eq_v: bool,
    nh: int,
    nkv: int,
    hd: int,
    rot_d: int,
    cs_r: torch.Tensor,
    sn_r: torch.Tensor,
    rmsn_fn,
    apply_rope_fn,
    bits_tbl: torch.Tensor,
    lv_tbls: Dict[int, torch.Tensor],
    h_mat: torch.Tensor,
    head_keep_frac: float = 1.0,
    mlp_keep_frac: float = 1.0,
    use_ste_lr: bool = True,
    collect_flips: bool = False,
) -> torch.Tensor:
    """Single-layer E2E forward matching `v93.forward_layer_e2e` with V13 bitplane vote collection."""
    bsz, seq_len, _ = x.shape
    rep = nh // nkv
    xn = rmsn_fn(x, lyr["g_in"])
    q_lin = bitserial_linear_v13(xn, lyr["projs"]["self_attn.q_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, False)
    k_lin = bitserial_linear_v13(xn, lyr["projs"]["self_attn.k_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, False)
    q = apply_rope_fn(rmsn_fn(q_lin.view(bsz, seq_len, nh, hd), lyr["g_qn"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
    k = apply_rope_fn(rmsn_fn(k_lin.view(bsz, seq_len, nkv, hd), lyr["g_kn"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
    if is_f and k_eq_v:
        v = rmsn_fn(k_lin.view(bsz, seq_len, nkv, hd), None).transpose(1, 2)
    else:
        v_lin = bitserial_linear_v13(xn, lyr["projs"]["self_attn.v_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, False)
        v = rmsn_fn(v_lin.view(bsz, seq_len, nkv, hd), None).transpose(1, 2)

    ctx_s = (
        F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0)
        .transpose(1, 2)
        .contiguous()
    )
    if head_keep_frac < 0.999:
        k_h = max(1, min(nh, int(round(nh * head_keep_frac))))
        with torch.no_grad():
            h_norm = ctx_s.pow(2).sum(dim=-1).sqrt()
            top_h = torch.topk(h_norm, k_h, dim=-1).indices
            hm = torch.zeros_like(h_norm).scatter_(-1, top_h, 1.0)
        ctx_s = ctx_s * hm.unsqueeze(-1)

    o_lin = bitserial_linear_v13(ctx_s.view(bsz, seq_len, nh * hd), lyr["projs"]["self_attn.o_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, False)
    xm = x + rmsn_fn(o_lin, lyr["g_pa"])
    xf = rmsn_fn(xm, lyr["g_pf"])
    g_out = bitserial_linear_v13(xf, lyr["projs"]["mlp.gate_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, collect_flips)
    u_out = bitserial_linear_v13(xf, lyr["projs"]["mlp.up_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, collect_flips)
    act = F.gelu(g_out, approximate="tanh") * u_out
    if mlp_keep_frac < 0.999:
        n_blk = act.shape[-1] // v93.V93_BLOCK_SIZE
        k_rt = max(v93.V93_SHARED_BLOCKS + 1, min(n_blk, int(round(n_blk * mlp_keep_frac))))
        with torch.no_grad():
            ab = act.reshape(bsz, seq_len, n_blk, v93.V93_BLOCK_SIZE).pow(2).sum(dim=-1)
            m_blk = torch.zeros_like(ab)
            m_blk[:, :, : v93.V93_SHARED_BLOCKS] = 1.0
            if k_rt > v93.V93_SHARED_BLOCKS:
                r_idx = torch.topk(ab[:, :, v93.V93_SHARED_BLOCKS :], k_rt - v93.V93_SHARED_BLOCKS, dim=-1).indices + v93.V93_SHARED_BLOCKS
                m_blk.scatter_(-1, r_idx, 1.0)
        act = act * m_blk.repeat_interleave(v93.V93_BLOCK_SIZE, dim=-1)
    d_lin = bitserial_linear_v13(act, lyr["projs"]["mlp.down_proj"], bits_tbl, lv_tbls, h_mat, use_ste_lr, collect_flips)
    return (xm + rmsn_fn(d_lin, lyr["g_pff"])) * lyr["layer_scalar"]


@torch.no_grad()
def apply_bitplane_hysteresis_flips(
    e2e_layers: List[dict],
    bits_tbl: torch.Tensor,
    lv_tbls: Dict[int, torch.Tensor],
    *,
    vote_thresh: int = 28,
    max_flip_frac: float = 0.0012,
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, int, Dict[Tuple[int, str], torch.Tensor]]:
    """Flip bounded top-confidence discrete levels whose E2E votes crossed `vote_thresh`."""
    total_flipped = 0
    total_projs = 0
    backup: Dict[Tuple[int, str], torch.Tensor] = {}
    bits_cpu = bits_tbl.cpu() if device.type == "cpu" else bits_tbl
    for li, lyr in enumerate(e2e_layers):
        for pn, p in lyr["projs"].items():
            fv = p.get("flip_votes")
            if fv is None:
                continue
            mode_i = int(p["mode_i"])
            max_q = int(lv_tbls[mode_i].numel()) - 1
            do, di, bsz = int(p["do"]), int(p["di"]), int(p["bsize"])
            dev_work = device if p["planes_u8"].device == device else device
            pl_work = p["planes_u8"] if p["planes_u8"].device == dev_work else p["planes_u8"].to(dev_work)
            b_work = bits_tbl if bits_tbl.device == dev_work else bits_cpu.to(dev_work)
            qi = unpack_planes_to_indices(pl_work, mode_i, do, di, bsz, b_work)
            fv_w = fv if fv.device == dev_work else fv.to(dev_work)

            step_dir = torch.where(
                fv_w >= vote_thresh,
                torch.ones_like(fv_w, dtype=torch.int16),
                torch.where(fv_w <= -vote_thresh, torch.full_like(fv_w, -1, dtype=torch.int16), torch.zeros_like(fv_w, dtype=torch.int16)),
            )
            q_cand = qi.to(torch.int16) + step_dir
            valid = (step_dir != 0) & (q_cand >= 0) & (q_cand <= max_q)
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            total_projs += 1
            backup[(li, pn)] = p["planes_u8"].detach().cpu().clone()
            cap = max(1, int(round(float(qi.numel()) * max_flip_frac)))
            flat_scores = fv_w.abs().to(torch.int32).reshape(-1)
            flat_valid = valid.reshape(-1)
            valid_idx = torch.nonzero(flat_valid, as_tuple=False).squeeze(1)
            if valid_idx.numel() > cap:
                top_local = torch.topk(flat_scores[valid_idx], cap).indices
                chosen_idx = valid_idx[top_local]
            else:
                chosen_idx = valid_idx

            qi_flat = qi.reshape(-1).clone()
            qc_flat = q_cand.reshape(-1)
            qi_flat[chosen_idx] = qc_flat[chosen_idx].to(qi.dtype)
            new_planes = pack_units_to_planes(qi_flat.reshape(do, di // bsz, bsz), mode_i, do, di, bsz)
            if p["planes_u8"].device == dev_work:
                p["planes_u8"] = new_planes
            elif torch.cuda.is_available() and dev_work.type == "cuda":
                p["planes_u8"] = new_planes.cpu().pin_memory()
            else:
                p["planes_u8"] = new_planes.cpu()
            fv_flat = fv.reshape(-1)
            fv_flat[chosen_idx.cpu() if fv.device.type == "cpu" else chosen_idx] = 0
            total_flipped += int(chosen_idx.numel())
            del qi, fv_w, step_dir, q_cand, valid
    return total_flipped, total_projs, backup


def _revert_bitplane_backup(e2e_layers: List[dict], backup: Dict[Tuple[int, str], torch.Tensor]) -> None:
    for (li, pn), old_pl in backup.items():
        dst = e2e_layers[li]["projs"][pn]
        dst["planes_u8"] = old_pl.to(dst["planes_u8"].device)


def _is_clean_text(text: str, h4: set) -> bool:
    low = text.lower()
    if any(b in low for b in v90.ALL_BLACKLIST):
        return False
    ws = v90._normalize_words(text)
    for i in range(len(ws) - 3):
        if (ws[i], ws[i + 1], ws[i + 2], ws[i + 3]) in h4:
            return False
    return True


def _pack_chat_sequences(tk, turns: List[Tuple[str, str, str]], seq_len: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    seq_ids = np.zeros((len(turns), seq_len), dtype=np.int64)
    seq_nxt = np.zeros((len(turns), seq_len), dtype=np.int64)
    ans_mask = np.zeros((len(turns), seq_len), dtype=bool)
    pad_id = tk.token_to_id("<pad>") or 0
    bos_id = tk.token_to_id("<bos>") or 2
    for si, (_, q, a) in enumerate(turns):
        pre_txt = vc.format_gemma4_turn(q, None)
        pre_ids = [bos_id] + list(tk.encode(pre_txt, add_special_tokens=False).ids)
        ans_ids = list(tk.encode(f"{a}<turn|>\n", add_special_tokens=False).ids)
        full_ids = pre_ids + ans_ids
        if len(full_ids) < seq_len + 1:
            full_ids = full_ids + [pad_id] * (seq_len + 1 - len(full_ids))
        full_ids = full_ids[: seq_len + 1]
        seq_ids[si] = np.array(full_ids[:seq_len], dtype=np.int64)
        seq_nxt[si] = np.array(full_ids[1 : seq_len + 1], dtype=np.int64)
        a_start = min(max(len(pre_ids) - 1, 0), seq_len - 1)
        ans_mask[si, a_start:] = True
    return seq_ids, seq_nxt, ans_mask


def build_v13_fresh_decontaminated_text_corpus(
    tk,
    *,
    max_text_seq: int = 1280,
    seq_len: int = v90.V9_SEQ_LEN,
    holdout_4grams: Optional[set] = None,
    hf_rows_override: Optional[List[Tuple[str, str, str]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Build a fresh, multi-domain, strictly decontaminated calibration corpus disjoint from V9-V12.5."""
    h4 = holdout_4grams if holdout_4grams is not None else v90.collect_holdout_4grams()
    buckets: Dict[str, List[Tuple[str, str, str]]] = {
        "arc_science": [],
        "openbook_facts": [],
        "commonsense": [],
        "math_offset": [],
        "code_ext": [],
        "sciq_offset": [],
    }

    if hf_rows_override is not None:
        for dom, q, a in hf_rows_override:
            if _is_clean_text(q + " " + a, h4):
                buckets.setdefault(dom, []).append((dom, q, a))
    else:
        from datasets import load_dataset

        for sub in ("ARC-Challenge", "ARC-Easy"):
            try:
                for row in load_dataset("allenai/ai2_arc", sub, split="train"):
                    q = str(row.get("question", "")).strip()
                    ch = row.get("choices", {})
                    ans_k = str(row.get("answerKey", "")).strip()
                    labels = list(ch.get("label", []))
                    texts = list(ch.get("text", []))
                    ans_t = texts[labels.index(ans_k)] if ans_k in labels else ""
                    if q and ans_t and _is_clean_text(q + " " + ans_t, h4):
                        opts = "; ".join(f"{l}) {t}" for l, t in zip(labels, texts))
                        buckets["arc_science"].append(("arc_science", f"{q}\nOptions: {opts}", f"The correct answer is {ans_k}: {ans_t}."))
                        if len(buckets["arc_science"]) >= 360:
                            break
            except Exception as e:
                print(f"[V13 Corpus] Notice ai2_arc ({sub}): {e}", flush=True)

        try:
            for row in load_dataset("allenai/openbookqa", "main", split="train"):
                q = str(row.get("question_stem", "")).strip()
                ch = row.get("choices", {})
                ans_k = str(row.get("answerKey", "")).strip()
                labels = list(ch.get("label", []))
                texts = list(ch.get("text", []))
                ans_t = texts[labels.index(ans_k)] if ans_k in labels else ""
                fact = str(row.get("fact1", "")).strip()
                if q and ans_t and _is_clean_text(q + " " + fact + " " + ans_t, h4):
                    ans_s = f"{ans_t}. ({fact})" if fact else f"{ans_t}."
                    buckets["openbook_facts"].append(("openbook_facts", q, ans_s))
                    if len(buckets["openbook_facts"]) >= 280:
                        break
        except Exception as e:
            print(f"[V13 Corpus] Notice openbookqa: {e}", flush=True)

        try:
            for row in load_dataset("Rowan/hellaswag", split="validation[:1500]"):
                ctx_s = str(row.get("ctx", "")).strip()
                ends = list(row.get("endings", []))
                lbl_s = str(row.get("label", "")).strip()
                if lbl_s.isdigit() and ends and int(lbl_s) < len(ends):
                    ans_e = str(ends[int(lbl_s)]).strip()
                    if ctx_s and ans_e and _is_clean_text(ctx_s + " " + ans_e, h4):
                        buckets["commonsense"].append(("commonsense", f"Complete coherently:\n{ctx_s}", ans_e))
                        if len(buckets["commonsense"]) >= 240:
                            break
        except Exception as e:
            print(f"[V13 Corpus] Notice hellaswag: {e}", flush=True)

        try:
            for idx, row in enumerate(load_dataset("openai/gsm8k", "main", split="train")):
                if idx < 1200:
                    continue
                q, a = str(row["question"]).strip(), str(row["answer"]).strip()
                if _is_clean_text(q + " " + a, h4):
                    buckets["math_offset"].append(("math_offset", q, a))
                    if len(buckets["math_offset"]) >= 320:
                        break
        except Exception as e:
            print(f"[V13 Corpus] Notice gsm8k offset: {e}", flush=True)

        for mbpp_name in ("google-research-datasets/mbpp", "mbpp"):
            added_code = False
            for split_n in ("test", "validation", "prompt", "train"):
                try:
                    for idx, row in enumerate(load_dataset(mbpp_name, "sanitized", split=split_n)):
                        if split_n == "train" and idx < 250:
                            continue
                        q = str(row.get("prompt", "")).strip()
                        a = str(row.get("code", "")).strip()
                        if q and a and _is_clean_text(q + " " + a, h4):
                            buckets["code_ext"].append(("code_ext", f"Write a clean Python function:\n{q}", f"```python\n{a}\n```"))
                            added_code = True
                            if len(buckets["code_ext"]) >= 240:
                                break
                except Exception as e:
                    print(f"[V13 Corpus] Notice {mbpp_name}/{split_n}: {e}", flush=True)
                if len(buckets["code_ext"]) >= 240:
                    break
            if added_code:
                break

        try:
            for idx, row in enumerate(load_dataset("allenai/sciq", split="train")):
                if idx < 1200:
                    continue
                q = str(row.get("question", "")).strip()
                sup = str(row.get("support", "")).strip()
                ans = str(row.get("correct_answer", "")).strip()
                if q and ans and _is_clean_text(q + " " + sup + " " + ans, h4):
                    body = f"{sup}\nAnswer: {ans}" if sup else ans
                    buckets["sciq_offset"].append(("sciq_offset", q, body))
                    if len(buckets["sciq_offset"]) >= 240:
                        break
        except Exception as e:
            print(f"[V13 Corpus] Notice sciq offset: {e}", flush=True)

    turns: List[Tuple[str, str, str]] = []
    pos_map = {k: 0 for k in buckets}
    keys_order = [k for k in buckets if buckets[k]]
    while len(turns) < max_text_seq and keys_order:
        progressed = False
        for k in keys_order:
            if pos_map[k] < len(buckets[k]) and len(turns) < max_text_seq:
                turns.append(buckets[k][pos_map[k]])
                pos_map[k] += 1
                progressed = True
        if not progressed:
            break

    if len(turns) < 16:
        for cat, q, a in vc.V4_CAL_PAIRS:
            if _is_clean_text(q + " " + a, h4):
                turns.append((cat, q, a))
                if len(turns) >= max_text_seq:
                    break

    v90.verify_corpus_decontaminated([f"{q}\n{a}" for _, q, a in turns], holdout_4grams=h4)
    domain_counts = {k: pos_map.get(k, 0) for k in buckets}
    seq_ids, seq_nxt, ans_mask = _pack_chat_sequences(tk, turns, seq_len)
    return seq_ids, seq_nxt, ans_mask, domain_counts


def prepare_v13_corpus_vlm_and_teacher(
    *,
    st_base: Dict[str, object],
    e2e_layers: List[dict],
    perm_pi: torch.Tensor,
    H256_GPU: torch.Tensor,
    rmsn_gpu,
    apply_rope,
    rope_cs_s: torch.Tensor,
    rope_sn_s: torch.Tensor,
    rope_cs_g: torch.Tensor,
    rope_sn_g: torch.Tensor,
    device: torch.device,
    compute_dtype: torch.dtype,
    gpu_vram_gb: float,
    max_text_seq: int = 1280,
    max_vlm_seq: int = 160,
    fit_als_lr: bool = True,
    lr_rank: int = V13_CORE_LR_RANK,
    anchor_bundle: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Build fresh V13 corpus + fresh COCO VLM pre-proj cache, run 60L Teacher, and fit ALS Core LR."""
    from datasets import load_dataset
    from safetensors import safe_open
    from transformers import AutoConfig, Gemma4ImageProcessor
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    tk = st_base["tk"]
    sf_path: Path = st_base["sf_path"]  # type: ignore[assignment]
    cfg_full: dict = st_base["cfg_full"]  # type: ignore[assignment]
    emb_raw: torch.Tensor = st_base["emb_raw"]  # type: ignore[assignment]
    fn_orig: torch.Tensor = st_base["fn_orig"]  # type: ignore[assignment]
    N_LAYERS = int(st_base["N_LAYERS"])
    D_MOD = int(st_base["D_MOD"])
    ESCALE = float(st_base["ESCALE"])
    NH = int(st_base["NH"])
    NKV_S = int(st_base["NKV_S"])
    NKV_F = int(st_base["NKV_F"])
    HD_S = int(st_base["HD_S"])
    HD_F = int(st_base["HD_F"])
    K_EQ_V = bool(st_base["K_EQ_V"])
    LAYER_TYPES = list(st_base["LAYER_TYPES"])
    PART_L = float(st_base["PART_L"])
    PART_G = float(st_base["PART_G"])
    SOFTCAP = float(st_base["SOFTCAP"])
    soft_tok = int(st_base["soft_tok"])
    SEQ_LEN = v90.V9_SEQ_LEN

    txt_ids, txt_nxt, txt_ans, dom_counts = build_v13_fresh_decontaminated_text_corpus(
        tk, max_text_seq=max_text_seq, seq_len=SEQ_LEN
    )
    print(f"[V13 Corpus] Text seqs={txt_ids.shape[0]} domains={dom_counts}", flush=True)

    # Fresh COCO slice [136:340] disjoint from V9-V12.5 [:136]
    coco_ds = load_dataset("detection-datasets/coco", split="val[136:340]")
    vlm_seqs, vlm_nxts, vlm_masks, vlm_imgs = [], [], [], []
    img_proc = Gemma4ImageProcessor.from_pretrained("google/gemma-4-31B-it-qat-w4a16-ct")
    boi_tok = int(cfg_full.get("boi_token_id", 255999))
    eoi_tok = int(cfg_full.get("eoi_token_id", 258882))
    tok_user_open = list(tk.encode("<|turn>user\n", add_special_tokens=False).ids)
    tok_model_open = list(tk.encode("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", add_special_tokens=False).ids)
    bos_id = tk.token_to_id("<bos>") or 2
    for r in coco_ds:
        objs = r.get("objects", {})
        cats = [str(c) for c in (objs.get("category", []) if isinstance(objs, dict) else [])[:5]]
        cap = "Objects visible in image: " + (", ".join(dict.fromkeys(cats)) if cats else "scene objects") + "."
        if any(b in cap.lower() for b in v90.ALL_BLACKLIST):
            continue
        im = r["image"].convert("RGB").resize((224, 224))
        vlm_imgs.append(im)
        n_img = 16
        prompt_ids = (
            [bos_id]
            + tok_user_open
            + [boi_tok]
            + [soft_tok] * n_img
            + [eoi_tok]
            + list(tk.encode("Describe this image concisely in one sentence.", add_special_tokens=False).ids)
            + tok_model_open
        )
        ans_ids = list(tk.encode(f"{cap}<turn|>\n", add_special_tokens=False).ids)
        full = (prompt_ids + ans_ids + [0] * (SEQ_LEN + 1))[: SEQ_LEN + 1]
        vlm_seqs.append(full[:SEQ_LEN])
        vlm_nxts.append(full[1 : SEQ_LEN + 1])
        m = np.zeros(SEQ_LEN, dtype=bool)
        m[min(len(prompt_ids) - 1, SEQ_LEN - 1) :] = True
        vlm_masks.append(m)
        if len(vlm_seqs) >= max_vlm_seq:
            break

    all_seq_ids = np.concatenate([txt_ids, np.array(vlm_seqs, dtype=np.int64)], axis=0)
    all_seq_nxt = np.concatenate([txt_nxt, np.array(vlm_nxts, dtype=np.int64)], axis=0)
    all_ans_mask = np.concatenate([txt_ans, np.array(vlm_masks, dtype=bool)], axis=0)
    N_TEXT_SEQ = int(txt_ids.shape[0])
    N_VLM_SEQ = len(vlm_seqs)
    N_ANCHOR_SEQ = 0
    if anchor_bundle is not None and len(anchor_bundle["seq_ids"]) > 0:
        a_ids = np.asarray(anchor_bundle["seq_ids"], dtype=np.int64)
        a_nxt = np.asarray(anchor_bundle["seq_nxt"], dtype=np.int64)
        a_msk = np.asarray(anchor_bundle["ans_mask"], dtype=bool)
        all_seq_ids = np.concatenate([all_seq_ids, a_ids], axis=0)
        all_seq_nxt = np.concatenate([all_seq_nxt, a_nxt], axis=0)
        all_ans_mask = np.concatenate([all_ans_mask, a_msk], axis=0)
        N_ANCHOR_SEQ = int(a_ids.shape[0])
    N_SEQ = int(all_seq_ids.shape[0])

    # Load BF16 Vision Tower + Multimodal Embedder & capture exact pre-projection features
    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        vis_keys = [k for k in sf.keys() if k.startswith("model.vision_tower.") or k.startswith("model.embed_vision.")]
        hf_cfg = AutoConfig.from_pretrained("google/gemma-4-31B-it-qat-w4a16-ct")
        vis_model = Gemma4VisionModel(hf_cfg.vision_config)
        mm_embed = Gemma4MultimodalEmbedder(hf_cfg.vision_config, hf_cfg.text_config)
        vis_sd, mm_sd = {}, {}
        for vk in vis_keys:
            if vk.startswith("model.vision_tower."):
                vis_sd[vk[len("model.vision_tower.") :]] = sf.get_tensor(vk)
            elif vk.startswith("model.embed_vision."):
                mm_sd[vk[len("model.embed_vision.") :]] = sf.get_tensor(vk)
        vis_model.load_state_dict(vis_sd, strict=False)
        mm_embed.load_state_dict(mm_sd, strict=False)

    vis_model = vis_model.to(device, dtype=compute_dtype).eval()
    mm_embed = mm_embed.to(device, dtype=compute_dtype).eval()
    vis_hook_buf: List[torch.Tensor] = []

    def _vis_proj_hook(_mod, inp, _out):
        vis_hook_buf.append(inp[0].detach())

    hk = mm_embed.embedding_projection.register_forward_hook(_vis_proj_hook)
    emb_perm_teach = emb_raw[:, perm_pi].contiguous()
    X_teach_perm = (emb_perm_teach[torch.from_numpy(all_seq_ids)] * ESCALE).to(torch.float16)
    vis_pre_proj_all = torch.zeros((N_VLM_SEQ, 16, int(mm_embed.embedding_projection.weight.shape[1])), dtype=torch.float16)
    vlm_slot_indices = torch.full((N_VLM_SEQ, 16), -1, dtype=torch.long)

    with torch.no_grad():
        w_mm_orig = mm_embed.embedding_projection.weight.detach().float()
        for vi, im in enumerate(vlm_imgs):
            si = N_TEXT_SEQ + vi
            vis_hook_buf.clear()
            proc_out = img_proc(images=im, return_tensors="pt")
            pv = proc_out["pixel_values"].to(device, dtype=compute_dtype)
            pos_ids = proc_out["image_position_ids"].to(device)
            vo = vis_model(pixel_values=pv, pixel_position_ids=pos_ids).last_hidden_state
            vm = mm_embed(vo).squeeze(0)[:16]
            pre_v = vis_hook_buf[0].squeeze(0)[:16]
            assert pre_v.shape[0] <= 16 and pre_v.shape[1] == vis_pre_proj_all.shape[2]
            if vi == 0:
                chk = (F.linear(pre_v.float(), w_mm_orig) - vm.float()).abs().max().item()
                scale_ref = max(float(vm.float().abs().amax().item()), 1.0)
                assert chk <= 0.05 * scale_ref, f"Vision embedding_projection hook parity failed: max_diff={chk:.4f}, scale_ref={scale_ref:.4f}"
            vis_pre_proj_all[vi, : pre_v.shape[0]] = pre_v.to(torch.float16).cpu()
            vm_perm = vm.cpu().to(torch.float16)[:, perm_pi]
            pos_m = torch.from_numpy(all_seq_ids[si] == soft_tok)
            take = min(int(pos_m.sum().item()), vm_perm.shape[0])
            idx_m = torch.nonzero(pos_m, as_tuple=False).squeeze(1)[:take]
            vlm_slot_indices[vi, :take] = idx_m
            X_teach_perm[si, idx_m] = vm_perm[:take]

    if N_ANCHOR_SEQ > 0 and anchor_bundle is not None:
        a_xp: torch.Tensor = anchor_bundle["x_teach_perm"]  # type: ignore[assignment]
        X_teach_perm[N_TEXT_SEQ + N_VLM_SEQ : N_SEQ] = a_xp.to(torch.float16)

    hk.remove()
    vis_proj_bf16_perm = mm_embed.embedding_projection.weight.detach().float().cpu()[perm_pi].contiguous()
    del vis_model, mm_embed, vis_sd, mm_sd
    gc.collect()
    torch.cuda.empty_cache()

    # Stream 60L BF16 Teacher + fit ALS INT8 LR on unadapted Core & early down_proj layers
    t0 = time.perf_counter()
    MB_FWD = 32 if gpu_vram_gb >= 20.0 else 16
    perm_pi_g = perm_pi.to(device)
    X_cur = X_teach_perm.clone()
    wo_head_norms: List[torch.Tensor] = []
    teach_mod_sal_list: List[torch.Tensor] = []
    als_fitted = 0
    als_zero_fallback = 0
    als_sample_seqs = torch.linspace(0, N_SEQ - 1, min(64, N_SEQ), dtype=torch.long)

    with safe_open(sf_path, framework="pt", device="cpu") as sf:
        for l_idx in range(N_LAYERS):
            pfx = f"model.language_model.layers.{l_idx}"
            is_f = LAYER_TYPES[l_idx] == "full_attention"
            nkv, hd = (NKV_F, HD_F) if is_f else (NKV_S, HD_S)
            rot_d = int(round(hd * (PART_G if is_f else PART_L)))
            cs_r, sn_r = (rope_cs_g, rope_sn_g) if is_f else (rope_cs_s, rope_sn_s)
            rep = NH // nkv

            g_in = sf.get_tensor(f"{pfx}.input_layernorm.weight").float()[perm_pi].to(device)
            g_pa = sf.get_tensor(f"{pfx}.post_attention_layernorm.weight").float()[perm_pi].to(device)
            g_pf = sf.get_tensor(f"{pfx}.pre_feedforward_layernorm.weight").float()[perm_pi].to(device)
            g_pff = sf.get_tensor(f"{pfx}.post_feedforward_layernorm.weight").float()[perm_pi].to(device)
            g_qn = sf.get_tensor(f"{pfx}.self_attn.q_norm.weight").float().to(device)
            g_kn = sf.get_tensor(f"{pfx}.self_attn.k_norm.weight").float().to(device)
            lsc_t = float(sf.get_tensor(f"{pfx}.layer_scalar").float()[0].item())

            wq_t = v90._load_dequant_proj(sf, f"{pfx}.self_attn.q_proj", perm_pi_g, device, is_perm_col=True)
            wk_t = v90._load_dequant_proj(sf, f"{pfx}.self_attn.k_proj", perm_pi_g, device, is_perm_col=True)
            wv_t = wk_t if (is_f and K_EQ_V) else v90._load_dequant_proj(sf, f"{pfx}.self_attn.v_proj", perm_pi_g, device, is_perm_col=True)
            wo_t = v90._load_dequant_proj(sf, f"{pfx}.self_attn.o_proj", perm_pi_g, device, is_perm_row=True)
            wg_t = v90._load_dequant_proj(sf, f"{pfx}.mlp.gate_proj", perm_pi_g, device, is_perm_col=True)
            wu_t = v90._load_dequant_proj(sf, f"{pfx}.mlp.up_proj", perm_pi_g, device, is_perm_col=True)
            wd_t = v90._load_dequant_proj(sf, f"{pfx}.mlp.down_proj", perm_pi_g, device, is_perm_row=True)

            wo_head_norms.append(wo_t.view(D_MOD, NH, hd).pow(2).sum(dim=(0, 2)).sqrt().clamp(min=1e-6).cpu())
            X_next = torch.empty_like(X_cur)
            sal_cpu = torch.empty((N_SEQ * SEQ_LEN,), dtype=torch.float16)
            act_sample_chunks: List[torch.Tensor] = []
            want_als = fit_als_lr and (l_idx in V13_ALS_DOWN_LAYERS) and (e2e_layers[l_idx]["projs"]["mlp.down_proj"]["u_lr"] is None)

            with torch.no_grad():
                for b0 in range(0, N_SEQ, MB_FWD):
                    b1 = min(b0 + MB_FWD, N_SEQ)
                    xb = X_cur[b0:b1].to(device, dtype=torch.float32)
                    xn = rmsn_gpu(xb, g_in)
                    q = apply_rope(rmsn_gpu(F.linear(xn, wq_t).view(b1 - b0, SEQ_LEN, NH, hd), g_qn), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                    k = apply_rope(rmsn_gpu(F.linear(xn, wk_t).view(b1 - b0, SEQ_LEN, nkv, hd), g_kn), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                    v = rmsn_gpu(F.linear(xn, wv_t).view(b1 - b0, SEQ_LEN, nkv, hd), None).transpose(1, 2)
                    ctx_h = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0).transpose(1, 2).contiguous()
                    xm = xb + rmsn_gpu(F.linear(ctx_h.view(b1 - b0, SEQ_LEN, NH * hd), wo_t), g_pa)
                    xf = rmsn_gpu(xm, g_pf)
                    act = F.gelu(F.linear(xf, wg_t), approximate="tanh") * F.linear(xf, wu_t)
                    if want_als and len(act_sample_chunks) < 4:
                        act_sample_chunks.append(act[:4, ::2, :].reshape(-1, act.shape[-1]).float().cpu())
                    x_nx = (xm + rmsn_gpu(F.linear(act, wd_t), g_pff)) * lsc_t
                    X_next[b0:b1] = x_nx.to(torch.float16).cpu()
                    sal = (x_nx - xb).pow(2).sum(dim=-1).sqrt() / (xb.pow(2).sum(dim=-1).sqrt() + 1e-6)
                    sal_cpu[b0 * SEQ_LEN : b1 * SEQ_LEN] = sal.reshape(-1).to(torch.float16).cpu()

                if want_als and act_sample_chunks:
                    del wq_t, wk_t, wv_t, wo_t, wg_t, wu_t
                    dp = e2e_layers[l_idx]["projs"]["mlp.down_proj"]
                    do_p, di_p, bsz_p, mode_p = int(dp["do"]), int(dp["di"]), int(dp["bsize"]), int(dp["mode_i"])
                    # Decode exact student down_proj weights before Stage 2.5
                    bits_tmp, lvs_tmp = v93.make_unpack_tables(device, dtype=torch.float32)
                    u_tmp = v93.unpack_planes_to_units(dp["planes_u8"].to(device), mode_p, do_p, di_p, bsz_p, bits_tmp, lvs_tmp[mode_p])
                    sc_tmp = dp["sc"].to(device, dtype=torch.float32)
                    bi_tmp = dp["bi"].to(device, dtype=torch.float32) if dp["bi"] is not None else None
                    inv_tmp = dp["inv_s"].to(device, dtype=torch.float32) if dp["inv_s"] is not None else None
                    w_base_g = v93._assemble_w_eff(u_tmp, sc_tmp, bi_tmp, inv_tmp, H256_GPU)
                    xv_g = torch.cat(act_sample_chunks, dim=0).to(device)
                    als_t, _ = v10.fit_v10_als_lr_int8(wd_t.float(), w_base_g, xv_g, lr_rank=lr_rank)
                    if als_t is not None:
                        su_n, sv_n, ui8_n, vi8_n = als_t
                        dp["u_lr"] = torch.from_numpy(ui8_n.astype(np.float32)) * torch.from_numpy(su_n).unsqueeze(1)
                        dp["v_lr"] = torch.from_numpy(vi8_n.astype(np.float32)) * torch.from_numpy(sv_n).unsqueeze(1)
                        als_fitted += 1
                    else:
                        # Exact zero-perturbation LoRA fallback (`U=0, V=randn*1e-3`) so step-1 E2E grads flow cleanly
                        torch.manual_seed(1300 + l_idx)
                        dp["u_lr"] = torch.zeros((do_p, lr_rank), dtype=torch.float32)
                        dp["v_lr"] = torch.randn((lr_rank, di_p), dtype=torch.float32) * 1e-3
                        als_zero_fallback += 1
                    del u_tmp, sc_tmp, bi_tmp, inv_tmp, w_base_g, xv_g, bits_tmp, lvs_tmp
                else:
                    del wq_t, wk_t, wv_t, wo_t, wg_t, wu_t

            X_cur = X_next
            teach_mod_sal_list.append(sal_cpu)
            if (l_idx + 1) % 15 == 0 or l_idx == 59:
                print(f"  [V13 Teacher Forward L{l_idx:02d}/59] elapsed={time.perf_counter()-t0:.1f}s", flush=True)
            del wd_t

    print(f"[V13 Core Down LR Init] als_accepted={als_fitted} | zero_lora_fallback={als_zero_fallback}", flush=True)
    fn_teach_g = fn_orig[perm_pi].to(device=device, dtype=torch.float32)
    emb_teach_g = emb_perm_teach.to(device=device, dtype=compute_dtype)
    top_ids_cpu = torch.empty((N_SEQ, SEQ_LEN, 128), dtype=torch.int32)
    top_probs_cpu = torch.empty((N_SEQ, SEQ_LEN, 128), dtype=torch.float16)
    tb_sz = 8 if gpu_vram_gb < 20.0 else 32
    with torch.no_grad():
        for b0 in range(0, N_SEQ, tb_sz):
            b1 = min(b0 + tb_sz, N_SEQ)
            ht_f = rmsn_gpu(X_cur[b0:b1].to(device=device, dtype=torch.float32), fn_teach_g)
            ht = ht_f.clamp(-65000.0, 65000.0).to(compute_dtype) if compute_dtype == torch.float16 else ht_f.to(compute_dtype)
            lgt = SOFTCAP * torch.tanh((ht @ emb_teach_g.T).float() / SOFTCAP)
            tp, ti = torch.topk(F.softmax(lgt, dim=-1), 128, dim=-1)
            top_ids_cpu[b0:b1] = ti.to(torch.int32).cpu()
            top_probs_cpu[b0:b1] = tp.to(torch.float16).cpu()
            del lgt

    torch.cuda.empty_cache()
    return {
        "all_seq_ids": all_seq_ids,
        "all_seq_nxt": all_seq_nxt,
        "all_ans_mask": all_ans_mask,
        "N_TEXT_SEQ": N_TEXT_SEQ,
        "N_VLM_SEQ": N_VLM_SEQ,
        "N_ANCHOR_SEQ": N_ANCHOR_SEQ,
        "N_SEQ": N_SEQ,
        "domain_counts": dom_counts,
        "X_teach_perm": X_teach_perm,
        "X_teach_l59": X_cur,
        "top_ids_cpu": top_ids_cpu,
        "top_probs_cpu": top_probs_cpu,
        "wo_head_norms": wo_head_norms,
        "teach_mod_sal_list": teach_mod_sal_list,
        "vis_pre_proj_all": vis_pre_proj_all,
        "vlm_slot_indices": vlm_slot_indices,
        "vis_proj_bf16_perm": vis_proj_bf16_perm,
        "als_fitted": als_fitted,
        "als_zero_fallback": als_zero_fallback,
    }


def _pack_vis_3bit_h64_raw(lib_fq: ctypes.CDLL, w_perm: torch.Tensor, h64_gpu: torch.Tensor) -> np.ndarray:
    """Pack `[d_out, d_in]` vision matrix (`bsize=64, mode=6`) matching Stage 2 vision format."""
    do, di = int(w_perm.shape[0]), int(w_perm.shape[1])
    assert di % 64 == 0
    w_rot = (w_perm.to(h64_gpu.device, dtype=torch.float32).reshape(-1, 64) @ h64_gpu).contiguous()
    return v90._c_quant_and_pack_t16c(lib_fq, w_rot, 64, 6)


def _vis_proj_3bit_ste(w_perm: torch.Tensor, h64: torch.Tensor, lv_tbl: torch.Tensor, mid_tbl: torch.Tensor) -> torch.Tensor:
    """Differentiable 3-bit Gaussian + H64 STE linear weight approximation."""
    do, di = int(w_perm.shape[0]), int(w_perm.shape[1])
    assert di % 64 == 0
    w_rot = (w_perm.float().reshape(-1, 64) @ h64.float()).reshape(do, di // 64, 64)
    sc = (w_rot.detach().abs().amax(dim=-1, keepdim=True) / float(lv_tbl[-1].item())).clamp(min=1e-8)
    z = w_rot.detach() / sc
    qi = torch.bucketize(z, mid_tbl)
    u_q = lv_tbl[qi]
    w_rot_q = (u_q * sc).reshape(-1, 64) @ h64.float()
    w_q = w_rot_q.reshape(do, di)
    return w_perm.float() + (w_q - w_perm.float().detach())


def run_stage2_5_v13_e2e_bitplane(
    *,
    e2e_layers: List[dict],
    X_stud_0: torch.Tensor,
    X_teach_l59: torch.Tensor,
    top_ids_cpu: torch.Tensor,
    top_probs_cpu: torch.Tensor,
    all_seq_nxt: np.ndarray,
    ans_mask_np: np.ndarray,
    emb_eff: torch.Tensor,
    fn_param: nn.Parameter,
    early_fn_param: nn.Parameter,
    tr_seq_ids: torch.Tensor,
    va_seq_ids: torch.Tensor,
    ctx: Dict[str, object],
    rmsn_gpu,
    apply_rope,
    rope_cs_s: torch.Tensor,
    rope_sn_s: torch.Tensor,
    rope_cs_g: torch.Tensor,
    rope_sn_g: torch.Tensor,
    H256_GPU: torch.Tensor,
    device: torch.device,
    gpu_vram_gb: float,
    e2e_steps: int = 180,
    micro_bs: int = 8,
    grad_accum: int = 2,
    lr_base: float = 3.5e-5,
    ce_target: str = "teacher_top1",
    ce_weight: float = 0.08,
    anchor_seq_ids: Optional[torch.Tensor] = None,
    enable_bitplane_ste: bool = False,
) -> Dict[str, object]:
    """Smooth low-LR E2E QAT with KL + Teacher-Top1 CE and fixed Stage-1 Anchor evaluation."""
    if e2e_steps <= 0:
        return {"skipped": True, "e2e_steps": 0}
    NH = int(ctx["NH"])
    NKV_S = int(ctx["NKV_S"])
    NKV_F = int(ctx["NKV_F"])
    HD_S = int(ctx["HD_S"])
    HD_F = int(ctx["HD_F"])
    K_EQ_V = bool(ctx["K_EQ_V"])
    LAYER_TYPES = list(ctx["LAYER_TYPES"])
    PART_L = float(ctx["PART_L"])
    PART_G = float(ctx["PART_G"])
    SOFTCAP = float(ctx["SOFTCAP"])
    N_LAYERS = len(e2e_layers)

    has_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if has_bf16 else torch.float32
    emb_dt = torch.bfloat16 if has_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    bits_tbl, lv_tbls = v93.make_unpack_tables(device, dtype=dt)
    h_mat_c = H256_GPU.to(device=device, dtype=dt)
    emb_gpu = emb_eff.to(device=device, dtype=emb_dt)

    def _to_emb_dt(t: torch.Tensor) -> torch.Tensor:
        return t.clamp(-65000.0, 65000.0).to(emb_dt) if emb_dt == torch.float16 else t.to(emb_dt)

    pin_on_gpu = (device.type == "cuda") and (gpu_vram_gb >= 32.0)
    if device.type == "cuda":
        X_stud_0 = X_stud_0.pin_memory()
        X_teach_l59 = X_teach_l59.pin_memory()
        top_ids_cpu = top_ids_cpu.pin_memory()
        top_probs_cpu = top_probs_cpu.pin_memory()

    sc_params: List[torch.nn.Parameter] = []
    lr_params: List[torch.nn.Parameter] = []
    norm_params: List[torch.nn.Parameter] = [fn_param, early_fn_param]
    vote_bytes = 0

    for li, lyr in enumerate(e2e_layers):
        for nk in ("g_in", "g_pa", "g_pf", "g_pff", "g_qn", "g_kn", "layer_scalar"):
            lyr[nk] = nn.Parameter(lyr[nk].detach().to(device=device, dtype=torch.float32))
            norm_params.append(lyr[nk])
        for pn, p in lyr["projs"].items():
            p["sc"] = nn.Parameter(p["sc"].detach().to(device=device, dtype=torch.float32))
            sc_params.append(p["sc"])
            if p["bi"] is not None:
                p["bi"] = nn.Parameter(p["bi"].detach().to(device=device, dtype=torch.float32))
                sc_params.append(p["bi"])
            if p["inv_s"] is not None:
                p["inv_s"] = p["inv_s"].to(device=device, dtype=dt)
            if p["u_lr"] is not None:
                p["u_lr"] = nn.Parameter(p["u_lr"].detach().to(device=device, dtype=torch.float32))
                p["v_lr"] = nn.Parameter(p["v_lr"].detach().to(device=device, dtype=torch.float32))
                lr_params.extend([p["u_lr"], p["v_lr"]])
            if pin_on_gpu:
                p["planes_u8"] = p["planes_u8"].to(device=device)
            elif device.type == "cuda":
                p["planes_u8"] = p["planes_u8"].pin_memory()

            want_vote = enable_bitplane_ste and (
                (li in V13_FLIP_MLP_CORE_LAYERS and pn.startswith("mlp."))
                or (li in V13_FLIP_EARLY_DOWN_LAYERS and pn == "mlp.down_proj")
            )
            if want_vote:
                fv = torch.zeros((int(p["do"]), int(p["di"]) // int(p["bsize"]), int(p["bsize"])), dtype=torch.int8)
                p["flip_votes"] = fv
                vote_bytes += int(fv.numel())
            else:
                p["flip_votes"] = None

    ans_mask_t = torch.from_numpy(ans_mask_np)
    nxt_ids_all = torch.from_numpy(all_seq_nxt).long()
    tok_weights_all = torch.where(
        ans_mask_t,
        torch.full_like(ans_mask_t, 1.5, dtype=torch.float32),
        torch.full_like(ans_mask_t, 0.5, dtype=torch.float32),
    )

    opt = torch.optim.AdamW(
        [
            {"params": sc_params, "lr": lr_base, "weight_decay": 0.0},
            {"params": lr_params, "lr": lr_base * 1.5, "weight_decay": 1e-4},
            {"params": norm_params, "lr": lr_base * 2.0, "weight_decay": 0.0},
        ]
    )
    warmup = max(8, min(16, e2e_steps // 10))

    def _lr_mult(step: int) -> float:
        if step < warmup:
            return 0.02 + 0.98 * float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, e2e_steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _forward_model(
        x_in: torch.Tensor,
        atlas_sparse_tier2: bool = False,
        use_ckpt: bool = True,
        capture_layer: Optional[int] = V13_EARLY_LAYER,
        collect_flips: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = x_in.float()
        h_early: Optional[torch.Tensor] = None
        body_mlp_kf = float(v12.V12_CRTR_TOP_BLOCKS) / float(v12.V12_MLP_BLOCKS)
        for li in range(N_LAYERS):
            lyr = e2e_layers[li]
            if atlas_sparse_tier2 and li in v12.V12_TIER2_BYPASS_LAYERS:
                h = h * lyr["layer_scalar"]
                if capture_layer is not None and li == capture_layer:
                    h_early = h
                continue
            is_core = li in v12.V12_COGNITIVE_CORE_LAYERS
            hk = 1.0 if (not atlas_sparse_tier2 or is_core) else 0.25
            mk = 1.0 if (not atlas_sparse_tier2 or is_core) else body_mlp_kf
            is_f = LAYER_TYPES[li] == "full_attention"
            nkv, hd = (NKV_F, HD_F) if is_f else (NKV_S, HD_S)
            rot_d = int(round(hd * (PART_G if is_f else PART_L)))
            cs_r, sn_r = (rope_cs_g, rope_sn_g) if is_f else (rope_cs_s, rope_sn_s)

            def _fn(hx, _lyr=lyr, _isf=is_f, _nkv=nkv, _hd=hd, _rd=rot_d, _cs=cs_r, _sn=sn_r, _hk=hk, _mk=mk, _cf=collect_flips):
                return forward_layer_v13(
                    hx, _lyr, is_f=_isf, k_eq_v=K_EQ_V, nh=NH, nkv=_nkv, hd=_hd, rot_d=_rd,
                    cs_r=_cs, sn_r=_sn, rmsn_fn=rmsn_gpu, apply_rope_fn=apply_rope,
                    bits_tbl=bits_tbl, lv_tbls=lv_tbls, h_mat=h_mat_c,
                    head_keep_frac=_hk, mlp_keep_frac=_mk, use_ste_lr=True, collect_flips=_cf,
                )

            h = torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False) if use_ckpt else _fn(h)
            if capture_layer is not None and li == capture_layer:
                h_early = h
        return h, h_early

    def _eval_split(split_ids: torch.Tensor, bs_eval: int) -> Tuple[float, float, float, float, float]:
        kl_list, kl_sp_list, kl_e_list, cos_list = [], [], [], []
        top1_hits = top1_tot = 0
        with torch.no_grad():
            for i0 in range(0, int(split_ids.numel()), bs_eval):
                sl = split_ids[i0 : i0 + bs_eval]
                xb = X_stud_0[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                xt = X_teach_l59[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                t_id = top_ids_cpu[sl].to(device=device, dtype=torch.long, non_blocking=True)
                t_pr = top_probs_cpu[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                tw = tok_weights_all[sl].to(device=device)

                hs, he = _forward_model(xb, atlas_sparse_tier2=False, use_ckpt=False, collect_flips=False)
                hn = _to_emb_dt(rmsn_gpu(hs, fn_param))
                lgs = SOFTCAP * torch.tanh((hn @ emb_gpu.T).float() / SOFTCAP)
                kl_list.append(float(v93.compute_topk_kl_loss(lgs, t_id, t_pr, tw).item()))
                cos_list.append(float(F.cosine_similarity(hs.reshape(-1, hs.shape[-1]), xt.reshape(-1, xt.shape[-1]), dim=-1).mean().item()))
                if he is not None:
                    hne = _to_emb_dt(rmsn_gpu(he, early_fn_param))
                    lg_e = SOFTCAP * torch.tanh((hne @ emb_gpu.T).float() / SOFTCAP)
                    kl_e_list.append(float(v93.compute_topk_kl_loss(lg_e, t_id, t_pr, tw).item()))

                pred_top1 = lgs.argmax(dim=-1)
                teach_top1 = t_id[:, :, 0].long()
                m = ans_mask_t[sl].to(device=device)
                if m.any():
                    top1_hits += int((pred_top1[m] == teach_top1[m]).sum().item())
                    top1_tot += int(m.sum().item())

                hs_sp, _ = _forward_model(xb, atlas_sparse_tier2=True, use_ckpt=False, capture_layer=None, collect_flips=False)
                hn_sp = _to_emb_dt(rmsn_gpu(hs_sp, fn_param))
                lgs_sp = SOFTCAP * torch.tanh((hn_sp @ emb_gpu.T).float() / SOFTCAP)
                kl_sp_list.append(float(v93.compute_topk_kl_loss(lgs_sp, t_id, t_pr, tw).item()))
        return (
            float(np.mean(kl_list)),
            float(np.mean(kl_sp_list)),
            float(np.mean(kl_e_list)) if kl_e_list else 0.0,
            float(np.mean(cos_list)),
            float(top1_hits) / float(max(top1_tot, 1)),
        )

    def _eval_val(bs_eval: int) -> Tuple[float, float, float, float, float]:
        return _eval_split(va_seq_ids, bs_eval)

    def _snapshot_best() -> Tuple[Dict[int, torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]:
        p_snap = {id(p): p.detach().cpu().clone() for p in (sc_params + lr_params + norm_params)}
        pl_snap = {
            (li, pn): p["planes_u8"].detach().cpu().clone()
            for li, lyr in enumerate(e2e_layers)
            for pn, p in lyr["projs"].items()
            if p.get("flip_votes") is not None
        }
        return p_snap, pl_snap

    def _restore_best(snap: Tuple[Dict[int, torch.Tensor], Dict[Tuple[int, str], torch.Tensor]]) -> None:
        p_snap, pl_snap = snap
        with torch.no_grad():
            for p in (sc_params + lr_params + norm_params):
                p.copy_(p_snap[id(p)].to(device=device, dtype=p.dtype))
            for (li, pn), pl_cpu in pl_snap.items():
                dst = e2e_layers[li]["projs"][pn]
                dst["planes_u8"] = pl_cpu.to(dst["planes_u8"].device)

    cur_mbs = micro_bs
    cur_acc = grad_accum
    eval_bs_cap = 4 if (device.type == "cuda" and gpu_vram_gb < 20.0) else 8
    kl_before, kl_sp_before, kl_e_before, cos_before, top1_before = _eval_val(min(eval_bs_cap, cur_mbs))
    has_anchor = (anchor_seq_ids is not None) and (int(anchor_seq_ids.numel()) > 0)
    ak0 = asp0 = at1_0 = None
    if has_anchor:
        assert anchor_seq_ids is not None
        ak0, asp0, _, _, at1_0 = _eval_split(anchor_seq_ids, min(eval_bs_cap, cur_mbs))
    print(
        f"[V13 Stage 2.5 Baseline (Fresh Corpus)] dense_kl={kl_before:.4f} | cca_tier2_kl={kl_sp_before:.4f} | "
        f"l29_kl={kl_e_before:.4f} | l59_cos={cos_before:.5f} | top1={top1_before*100:.2f}% | "
        f"anchor_kl={f'{ak0:.4f}' if ak0 is not None else 'n/a'} | ce_target={ce_target} | "
        f"vote_ram={vote_bytes/(1024**3):.2f} GiB | mbs={cur_mbs}x{cur_acc}",
        flush=True,
    )

    best_obj = 0.65 * kl_before + 0.35 * kl_sp_before
    best_snap = _snapshot_best()
    vote_thresh = 28
    flips_kept_total = 0
    flips_reverted_rounds = 0

    rng = np.random.default_rng(20261128)
    tr_np = tr_seq_ids.numpy()
    t0_e2e = time.perf_counter()

    for step in range(e2e_steps):
        mult = _lr_mult(step)
        for pg, blr in zip(opt.param_groups, (lr_base, lr_base * 1.5, lr_base * 2.0)):
            pg["lr"] = blr * mult

        while True:
            opt.zero_grad(set_to_none=True)
            step_kl = 0.0
            try:
                for acc_i in range(cur_acc):
                    sel = rng.choice(tr_np, size=min(cur_mbs, len(tr_np)), replace=False)
                    sl = torch.from_numpy(sel).long()
                    xb = X_stud_0[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                    xt = X_teach_l59[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                    t_id = top_ids_cpu[sl].to(device=device, dtype=torch.long, non_blocking=True)
                    t_pr = top_probs_cpu[sl].to(device=device, dtype=torch.float32, non_blocking=True)
                    tw = tok_weights_all[sl].to(device=device)
                    nxt_t = nxt_ids_all[sl].to(device=device)
                    ans_m = ans_mask_t[sl].to(device=device)

                    do_sp = (acc_i % 2 == 1) if cur_acc >= 2 else (step % 2 == 1)
                    regime_w = 0.55 if do_sp else 1.0
                    collect_v = enable_bitplane_ste and (not do_sp) and (step < e2e_steps - 20)

                    hs, he = _forward_model(
                        xb,
                        atlas_sparse_tier2=do_sp,
                        use_ckpt=True,
                        capture_layer=(None if do_sp else V13_EARLY_LAYER),
                        collect_flips=collect_v,
                    )
                    hn = _to_emb_dt(rmsn_gpu(hs, fn_param))
                    lgs = SOFTCAP * torch.tanh((hn @ emb_gpu.T).float() / SOFTCAP)
                    kl = v93.compute_topk_kl_loss(lgs, t_id, t_pr, tw)
                    ce_tgt = t_id[:, :, 0] if ce_target == "teacher_top1" else nxt_t
                    ce_ans = F.cross_entropy(lgs[ans_m].float(), ce_tgt[ans_m]) if ans_m.any() else lgs.new_zeros(())
                    cos_l = 1.0 - F.cosine_similarity(
                        hs.reshape(-1, hs.shape[-1]), xt.reshape(-1, xt.shape[-1]), dim=-1
                    ).mean()
                    loss_sub = kl + ce_weight * ce_ans + 0.25 * cos_l
                    if he is not None:
                        hne = _to_emb_dt(rmsn_gpu(he, early_fn_param))
                        lg_e = SOFTCAP * torch.tanh((hne @ emb_gpu.T).float() / SOFTCAP)
                        loss_sub = loss_sub + 0.15 * v93.compute_topk_kl_loss(lg_e, t_id, t_pr, tw)
                    loss = (loss_sub * regime_w) / float(cur_acc)
                    loss.backward()
                    step_kl += float(kl.detach().item()) / float(cur_acc)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if cur_mbs <= 2:
                    raise
                cur_mbs = max(2, cur_mbs // 2)
                cur_acc = min(8, cur_acc * 2)
                print(f"[V13 Stage 2.5 OOM Backoff] micro_bs={cur_mbs}, grad_accum={cur_acc}", flush=True)

        torch.nn.utils.clip_grad_norm_(sc_params + lr_params + norm_params, 0.5)
        opt.step()
        with torch.no_grad():
            for lyr in e2e_layers:
                for p in lyr["projs"].values():
                    p["sc"].clamp_(min=0.0, max=65000.0)
                    if p["bi"] is not None:
                        p["bi"].clamp_(min=-65000.0, max=65000.0)
                lyr["layer_scalar"].clamp_(min=-65000.0, max=65000.0)

        if (step + 1) % 10 == 0 or (step + 1) == e2e_steps:
            if (step + 1) % 25 == 0 or (step + 1) == e2e_steps:
                v_kl, v_sp, v_e, _, v_t1 = _eval_val(min(eval_bs_cap, cur_mbs))
                obj = 0.65 * v_kl + 0.35 * v_sp
                improved = ""
                if obj < best_obj:
                    best_obj = obj
                    best_snap = _snapshot_best()
                    improved = " [BEST]"
                print(
                    f"  [V13 E2E step {step+1:03d}/{e2e_steps}] tr_kl={step_kl:.4f} dense_kl={v_kl:.4f} "
                    f"cca_tier2_kl={v_sp:.4f} l29_kl={v_e:.4f} top1={v_t1*100:.2f}% dt={time.perf_counter()-t0_e2e:.1f}s{improved}",
                    flush=True,
                )

                # Trust-region discrete bitplane hysteresis update at intermediate checkpoints
                if enable_bitplane_ste and (step + 1) < e2e_steps - 15:
                    n_fl, n_pr, pl_bkp = apply_bitplane_hysteresis_flips(
                        e2e_layers, bits_tbl, lv_tbls, vote_thresh=vote_thresh, max_flip_frac=0.0012, device=device
                    )
                    if n_fl > 0:
                        f_kl, f_sp, f_e, _, f_t1 = _eval_val(min(eval_bs_cap, cur_mbs))
                        f_obj = 0.65 * f_kl + 0.35 * f_sp
                        if f_obj <= obj + 0.001:
                            flips_kept_total += n_fl
                            if f_obj < best_obj:
                                best_obj = f_obj
                                best_snap = _snapshot_best()
                            print(
                                f"    [V13 Bitplane Flip KEPT] flipped={n_fl:,} ({n_pr} mats) | obj {obj:.4f}->{f_obj:.4f} | top1={f_t1*100:.2f}%",
                                flush=True,
                            )
                        else:
                            _revert_bitplane_backup(e2e_layers, pl_bkp)
                            flips_reverted_rounds += 1
                            vote_thresh = min(80, vote_thresh + 8)
                            print(
                                f"    [V13 Bitplane Flip REVERTED] flipped={n_fl:,} | obj {obj:.4f}->{f_obj:.4f} | new_thresh={vote_thresh}",
                                flush=True,
                            )
            else:
                print(
                    f"  [V13 E2E step {step+1:03d}/{e2e_steps}] tr_kl={step_kl:.4f} mbs={cur_mbs}x{cur_acc} dt={time.perf_counter()-t0_e2e:.1f}s",
                    flush=True,
                )

    _restore_best(best_snap)
    kl_after, kl_sp_after, kl_e_after, cos_after, top1_after = _eval_val(min(eval_bs_cap, cur_mbs))
    ak1 = asp1 = at1_1 = None
    if has_anchor:
        assert anchor_seq_ids is not None
        ak1, asp1, _, _, at1_1 = _eval_split(anchor_seq_ids, min(eval_bs_cap, cur_mbs))
        print(
            f"[V13 Stage-1 Anchor Parity (Untouched)] dense_kl: {ak0:.4f}->{ak1:.4f} | "
            f"cca_tier2_kl: {asp0:.4f}->{asp1:.4f} | top1: {at1_0*100:.2f}%->{at1_1*100:.2f}%",
            flush=True,
        )
    for lyr in e2e_layers:
        for p in lyr["projs"].values():
            p["flip_votes"] = None
    del emb_gpu, opt, best_snap
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[V13 Stage 2.5 Done] dense_kl: {kl_before:.4f}->{kl_after:.4f} | cca_tier2_kl: {kl_sp_before:.4f}->{kl_sp_after:.4f} | "
        f"top1: {top1_before*100:.2f}%->{top1_after*100:.2f}% | flips_kept={flips_kept_total:,}",
        flush=True,
    )
    return {
        "e2e_steps": e2e_steps,
        "lr_base": lr_base,
        "ce_target": ce_target,
        "ce_weight": ce_weight,
        "val_kl_before": round(kl_before, 4),
        "val_kl_after": round(kl_after, 4),
        "val_cca_tier2_kl_before": round(kl_sp_before, 4),
        "val_cca_tier2_kl_after": round(kl_sp_after, 4),
        "val_l29_kl_after": round(kl_e_after, 4),
        "l59_cos_before": round(cos_before, 5),
        "l59_cos_after": round(cos_after, 5),
        "top1_agree_before": round(top1_before, 4),
        "top1_agree_after": round(top1_after, 4),
        "anchor_kl_before": round(ak0, 4) if ak0 is not None else None,
        "anchor_kl_after": round(ak1, 4) if ak1 is not None else None,
        "anchor_cca_tier2_kl_before": round(asp0, 4) if asp0 is not None else None,
        "anchor_cca_tier2_kl_after": round(asp1, 4) if asp1 is not None else None,
        "anchor_top1_before": round(at1_0, 4) if at1_0 is not None else None,
        "anchor_top1_after": round(at1_1, 4) if at1_1 is not None else None,
        "bitplane_flips_kept": flips_kept_total,
        "bitplane_flips_reverted_rounds": flips_reverted_rounds,
        "e2e_elapsed_s": round(time.perf_counter() - t0_e2e, 2),
    }


def run_stage3b_vision_grounding_qat(
    *,
    e2e_layers: List[dict],
    vis_mat_recs: List[tuple],
    vis_pre_proj_all: torch.Tensor,
    vlm_slot_indices: torch.Tensor,
    vis_proj_init_perm: torch.Tensor,
    all_seq_ids: np.ndarray,
    all_seq_nxt: np.ndarray,
    all_ans_mask: np.ndarray,
    N_TEXT_SEQ: int,
    N_VLM_SEQ: int,
    X_teach_l59: torch.Tensor,
    top_ids_cpu: torch.Tensor,
    top_probs_cpu: torch.Tensor,
    emb_eff: torch.Tensor,
    fn_param: nn.Parameter,
    ctx: Dict[str, object],
    rmsn_gpu,
    apply_rope,
    rope_cs_s: torch.Tensor,
    rope_sn_s: torch.Tensor,
    rope_cs_g: torch.Tensor,
    rope_sn_g: torch.Tensor,
    H256_GPU: torch.Tensor,
    lib_fq: ctypes.CDLL,
    device: torch.device,
    gpu_vram_gb: float,
    vis_steps: int = 100,
) -> Dict[str, object]:
    """Tune `model.embed_vision.embedding_projection.weight` (3b GAUSS + H64 STE) through frozen 60L Student LM."""
    if vis_steps <= 0 or N_VLM_SEQ < 16:
        return {"skipped": True, "reason": "vis_steps<=0 or N_VLM_SEQ<16"}

    NH, NKV_S, NKV_F = int(ctx["NH"]), int(ctx["NKV_S"]), int(ctx["NKV_F"])
    HD_S, HD_F, K_EQ_V = int(ctx["HD_S"]), int(ctx["HD_F"]), bool(ctx["K_EQ_V"])
    LAYER_TYPES = list(ctx["LAYER_TYPES"])
    PART_L, PART_G, SOFTCAP = float(ctx["PART_L"]), float(ctx["PART_G"]), float(ctx["SOFTCAP"])
    ESCALE = float(ctx["ESCALE"])
    has_bf16 = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if has_bf16 else torch.float32
    emb_dt = torch.bfloat16 if has_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)

    # Freeze all LM params so backward computes ONLY grad_x back into visual tokens
    saved_req: List[Tuple[nn.Parameter, bool]] = []
    for lyr in e2e_layers:
        for nk in ("g_in", "g_pa", "g_pf", "g_pff", "g_qn", "g_kn", "layer_scalar"):
            saved_req.append((lyr[nk], lyr[nk].requires_grad))
            lyr[nk].requires_grad_(False)
        for p in lyr["projs"].values():
            for pk in ("sc", "bi", "u_lr", "v_lr"):
                if p[pk] is not None:
                    saved_req.append((p[pk], p[pk].requires_grad))
                    p[pk].requires_grad_(False)
    saved_req.append((fn_param, fn_param.requires_grad))
    fn_param.requires_grad_(False)

    bits_tbl, lv_tbls = v93.make_unpack_tables(device, dtype=dt)
    h_mat_c = H256_GPU.to(device=device, dtype=dt)
    emb_gpu = emb_eff.to(device=device, dtype=emb_dt)
    h64_gpu = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(device=device, dtype=torch.float32)
    lv3 = torch.tensor(_GAUSS3_LV, device=device, dtype=torch.float32)
    mid3 = torch.tensor(_GAUSS3_MID, device=device, dtype=torch.float32)

    w_vis_p = nn.Parameter(vis_proj_init_perm.detach().to(device=device, dtype=torch.float32).clone())
    opt_v = torch.optim.AdamW([w_vis_p], lr=1.5e-4, weight_decay=1e-4)
    sch_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=max(vis_steps, 1), eta_min=1.5e-5)

    vlm_va_idx = torch.arange(7, N_VLM_SEQ, 8, dtype=torch.long)
    vlm_tr_idx = torch.tensor([i for i in range(N_VLM_SEQ) if i % 8 != 7], dtype=torch.long)

    def _build_vlm_inputs(v_idxs: torch.Tensor) -> torch.Tensor:
        s_glob = N_TEXT_SEQ + v_idxs
        base_x = (emb_eff[torch.from_numpy(all_seq_ids[s_glob.numpy()])] * ESCALE).to(device=device, dtype=torch.float32)
        w_eff_v = _vis_proj_3bit_ste(w_vis_p, h64_gpu, lv3, mid3)
        pre_b = vis_pre_proj_all[v_idxs].to(device=device, dtype=torch.float32)
        vis_emb = F.linear(pre_b, w_eff_v)
        slots_b = vlm_slot_indices[v_idxs].to(device=device)
        out = base_x.clone()
        for bi in range(int(v_idxs.numel())):
            valid_s = slots_b[bi] >= 0
            if valid_s.any():
                out[bi, slots_b[bi, valid_s]] = vis_emb[bi, valid_s]
        return out

    def _fwd_60(xb_in: torch.Tensor, use_ckpt: bool) -> torch.Tensor:
        h = xb_in.float()
        for li, lyr in enumerate(e2e_layers):
            is_f = LAYER_TYPES[li] == "full_attention"
            nkv, hd = (NKV_F, HD_F) if is_f else (NKV_S, HD_S)
            rot_d = int(round(hd * (PART_G if is_f else PART_L)))
            cs_r, sn_r = (rope_cs_g, rope_sn_g) if is_f else (rope_cs_s, rope_sn_s)

            def _fn(hx, _lyr=lyr, _isf=is_f, _nkv=nkv, _hd=hd, _rd=rot_d, _cs=cs_r, _sn=sn_r):
                return forward_layer_v13(
                    hx, _lyr, is_f=_isf, k_eq_v=K_EQ_V, nh=NH, nkv=_nkv, hd=_hd, rot_d=_rd,
                    cs_r=_cs, sn_r=_sn, rmsn_fn=rmsn_gpu, apply_rope_fn=apply_rope,
                    bits_tbl=bits_tbl, lv_tbls=lv_tbls, h_mat=h_mat_c, head_keep_frac=1.0, mlp_keep_frac=1.0, use_ste_lr=False, collect_flips=False,
                )

            h = torch.utils.checkpoint.checkpoint(_fn, h, use_reentrant=False) if use_ckpt else _fn(h)
        return h

    def _eval_vlm() -> Tuple[float, float]:
        kls = []
        hits = tot = 0
        bs_ev = 4 if gpu_vram_gb < 20.0 else 8
        with torch.no_grad():
            for i0 in range(0, int(vlm_va_idx.numel()), bs_ev):
                vi = vlm_va_idx[i0 : i0 + bs_ev]
                sg = N_TEXT_SEQ + vi
                xb = _build_vlm_inputs(vi)
                hs = _fwd_60(xb, use_ckpt=False)
                hn = rmsn_gpu(hs, fn_param)
                hn = hn.clamp(-65000.0, 65000.0).to(emb_dt) if emb_dt == torch.float16 else hn.to(emb_dt)
                lgs = SOFTCAP * torch.tanh((hn @ emb_gpu.T).float() / SOFTCAP)
                m = torch.from_numpy(all_ans_mask[sg.numpy()]).to(device=device)
                tw = torch.where(m, torch.full_like(m, 1.5, dtype=torch.float32), torch.full_like(m, 0.5, dtype=torch.float32))
                kls.append(float(v93.compute_topk_kl_loss(lgs, top_ids_cpu[sg].to(device).long(), top_probs_cpu[sg].to(device).float(), tw).item()))
                if m.any():
                    hits += int((lgs.argmax(dim=-1)[m] == top_ids_cpu[sg, :, 0].to(device).long()[m]).sum().item())
                    tot += int(m.sum().item())
        return float(np.mean(kls)), float(hits) / float(max(tot, 1))

    vkl0, vt1_0 = _eval_vlm()
    best_vkl = vkl0
    best_wvis = w_vis_p.detach().cpu().clone()
    vlm_bs = 4 if gpu_vram_gb < 20.0 else 8
    rng_v = np.random.default_rng(7713)
    t0_v = time.perf_counter()

    for st_v in range(vis_steps):
        opt_v.zero_grad(set_to_none=True)
        sel_vi = torch.from_numpy(rng_v.choice(vlm_tr_idx.numpy(), size=min(vlm_bs, int(vlm_tr_idx.numel())), replace=False)).long()
        sg = N_TEXT_SEQ + sel_vi
        xb = _build_vlm_inputs(sel_vi)
        hs = _fwd_60(xb, use_ckpt=True)
        hn = rmsn_gpu(hs, fn_param)
        hn = hn.clamp(-65000.0, 65000.0).to(emb_dt) if emb_dt == torch.float16 else hn.to(emb_dt)
        lgs = SOFTCAP * torch.tanh((hn @ emb_gpu.T).float() / SOFTCAP)
        m = torch.from_numpy(all_ans_mask[sg.numpy()]).to(device=device)
        tw = torch.where(m, torch.full_like(m, 1.5, dtype=torch.float32), torch.full_like(m, 0.5, dtype=torch.float32))
        nxt_v = torch.from_numpy(all_seq_nxt[sg.numpy()]).to(device=device, dtype=torch.long)
        loss_v = (
            v93.compute_topk_kl_loss(lgs, top_ids_cpu[sg].to(device).long(), top_probs_cpu[sg].to(device).float(), tw)
            + (0.15 * F.cross_entropy(lgs[m].float(), nxt_v[m]) if m.any() else lgs.new_zeros(()))
            + 0.25 * (1.0 - F.cosine_similarity(hs.reshape(-1, hs.shape[-1]), X_teach_l59[sg].to(device).float().reshape(-1, hs.shape[-1]), dim=-1).mean())
        )
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_([w_vis_p], 1.0)
        opt_v.step()
        sch_v.step()
        if (st_v + 1) % 25 == 0 or (st_v + 1) == vis_steps:
            vk, vt1 = _eval_vlm()
            tag = ""
            if vk < best_vkl:
                best_vkl = vk
                best_wvis = w_vis_p.detach().cpu().clone()
                tag = " [BEST]"
            print(f"  [V13 Vision Step {st_v+1:03d}/{vis_steps}] vlm_val_kl={vk:.4f} vlm_top1={vt1*100:.1f}%{tag}", flush=True)

    # Restore requires_grad flags & update embed_vision in `vis_mat_recs` strictly if improved
    for par, req in saved_req:
        par.requires_grad_(req)

    w_vis_p.data.copy_(best_wvis.to(device))
    vkl1, vt1_1 = _eval_vlm()
    vis_updated = False
    if vkl1 < vkl0:
        pb_vis = _pack_vis_3bit_h64_raw(lib_fq, best_wvis, h64_gpu)
        for idx_r, rec in enumerate(vis_mat_recs):
            if rec[0] == "model.embed_vision.embedding_projection.weight":
                assert len(pb_vis) == len(rec[7]), f"Vision embed_proj byte mismatch {len(pb_vis)} != {len(rec[7])}"
                vis_mat_recs[idx_r] = (rec[0], rec[1], rec[2], rec[3], rec[4], rec[5], rec[6], pb_vis, None, None)
                vis_updated = True
                break
    print(f"[V13 Vision Done] vlm_kl: {vkl0:.4f}->{vkl1:.4f} | top1: {vt1_0*100:.1f}%->{vt1_1*100:.1f}% | updated={vis_updated}", flush=True)
    del w_vis_p, opt_v, sch_v, emb_gpu, h64_gpu, bits_tbl, lv_tbls
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "vis_steps": vis_steps,
        "vlm_kl_before": round(vkl0, 4),
        "vlm_kl_after": round(vkl1, 4),
        "vlm_top1_before": round(vt1_0, 4),
        "vlm_top1_after": round(vt1_1, 4),
        "embed_vision_updated": vis_updated,
        "elapsed_s": round(time.perf_counter() - t0_v, 2),
    }


def _offload_e2e_layers_cpu(e2e_layers: List[dict]) -> None:
    for lyr in e2e_layers:
        for p in lyr["projs"].values():
            p["planes_u8"] = p["planes_u8"].cpu()
            p["sc"] = p["sc"].detach().cpu()
            if p["bi"] is not None:
                p["bi"] = p["bi"].detach().cpu()
            if p["u_lr"] is not None:
                p["u_lr"] = p["u_lr"].detach().cpu()
                p["v_lr"] = p["v_lr"].detach().cpu()
            if p["inv_s"] is not None:
                p["inv_s"] = p["inv_s"].cpu()


def run_v13_pipeline(
    *,
    mode: str = "full",
    init_t16c: Path = DEFAULT_INIT_T16C,
    e2e_steps: int = 180,
    vis_steps: int = 0,
    ast_steps: int = 1600,
    bhdr_steps: int = 5000,
    micro_bs: int = 8,
    grad_accum: int = 2,
    lr_base: float = 3.5e-5,
    lr_rank: int = 0,
    ce_target: str = "teacher_top1",
    ce_weight: float = 0.08,
    enable_bitplane_ste: bool = False,
) -> Dict[str, object]:
    """Execute V13 Frontier QAT (`full`, `assistant-only`, or `e2e-only`) with SHA-256 verification."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import save_file as st_save_file

    t0_all = time.perf_counter()
    if mode not in ("full", "assistant-only", "e2e-only"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'full', 'assistant-only', or 'e2e-only'")
    if not init_t16c.is_file():
        raise FileNotFoundError(f"Missing --init-t16c checkpoint artifact: {init_t16c}")

    if mode == "assistant-only":
        e2e_steps = 0
        vis_steps = 0
        fit_als = False
    elif mode == "e2e-only":
        ast_steps = 0
        bhdr_steps = 0
        fit_als = lr_rank > 0
    else:
        fit_als = lr_rank > 0
    write_t16c = (e2e_steps > 0) or (vis_steps > 0) or fit_als

    assert torch.cuda.is_available(), "CUDA GPU required for V13 pipeline"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    v90.OUT_DIR = OUT_DIR
    v90.DRIVE_DIR = DRIVE_DIR
    v90.OUT_PERM_PT = OUT_DIR / "v13_permutations.pt"
    if DRIVE_DIR is not None:
        DRIVE_DIR.mkdir(parents=True, exist_ok=True)

    bgt = compute_v13_budget_bytes(lr_rank=(lr_rank if fit_als else 0))
    assert int(bgt["total_t16c_bytes"]) <= MAX_V13_T16C_BYTES, f"V13 budget {bgt['total_t16c_bytes']} > {MAX_V13_T16C_BYTES}"
    print(
        f"[V13 Start] mode={mode} | GPU={gpu_name} ({gpu_vram_gb:.1f} GiB) | init={init_t16c.name} | "
        f"e2e_steps={e2e_steps} (lr={lr_base:.1e}, lr_rank={lr_rank if fit_als else 0}, ce={ce_target}, ste_flips={enable_bitplane_ste}) | "
        f"vis_steps={vis_steps} | ast_steps={ast_steps} | mbs={micro_bs}x{grad_accum} | "
        f"budget={bgt['total_t16c_gib']} GiB",
        flush=True,
    )

    st = v90._init_v9_stage1_base(device, compute_dtype)
    tok_path: Path = st["tok_path"]  # type: ignore[assignment]
    N_LAYERS = int(st["N_LAYERS"])
    D_MOD = int(st["D_MOD"])
    EPS = float(st["EPS"])
    ESCALE = float(st["ESCALE"])
    NH, NKV_S, NKV_F = int(st["NH"]), int(st["NKV_S"]), int(st["NKV_F"])
    HD_S, HD_F, K_EQ_V = int(st["HD_S"]), int(st["HD_F"]), bool(st["K_EQ_V"])
    LAYER_TYPES = list(st["LAYER_TYPES"])
    THETA_L, PART_L = float(st["THETA_L"]), float(st["PART_L"])
    THETA_G, PART_G = float(st["THETA_G"]), float(st["PART_G"])
    SOFTCAP = float(st["SOFTCAP"])
    soft_tok = int(st["soft_tok"])
    emb_raw: torch.Tensor = st["emb_raw"]  # type: ignore[assignment]
    fn_orig: torch.Tensor = st["fn_orig"]  # type: ignore[assignment]
    perm_pi: torch.Tensor = st["perm_pi"]  # type: ignore[assignment]

    lib_fq = v90._compile_fast_quant(OUT_DIR / "libfast_quant.so")
    H256_CPU = torch.from_numpy(pa.make_sylvester_hadamard(V13_BLOCK_SIZE)).to(torch.float32)
    H256_GPU = H256_CPU.to(device)
    H8_GPU = torch.from_numpy(c8d.H8_NP).to(device, dtype=torch.float32)
    rmsn_gpu, make_rope, apply_rope = v90._make_gemma4_math_helpers(device, EPS)
    rope_cs_g, rope_sn_g = make_rope(THETA_G, int(round(HD_F * PART_G)), HD_F)
    rope_cs_s, rope_sn_s = make_rope(THETA_L, int(round(HD_S * PART_L)), HD_S)

    emb_perm_teach = emb_raw[:, perm_pi].contiguous()
    vocab_sz = int(emb_perm_teach.shape[0])
    loaded = v12_5.load_e2e_state_from_t16c(init_t16c, n_layers=N_LAYERS, d_mod=D_MOD, vocab_sz=vocab_sz, h256_cpu=H256_CPU)
    e2e_layers: List[dict] = loaded["e2e_layers"]  # type: ignore[assignment]
    emb_eff: torch.Tensor = loaded["emb_eff"]  # type: ignore[assignment]
    emb_pb: np.ndarray = loaded["emb_pb"]  # type: ignore[assignment]
    vision_norm_recs: List[Tuple[str, np.ndarray]] = loaded["vision_norm_recs"]  # type: ignore[assignment]
    vision_mat_recs: List[tuple] = loaded["vision_mat_recs"]  # type: ignore[assignment]
    fn_param = nn.Parameter(loaded["fn_vec"].to(device=device, dtype=torch.float32))  # type: ignore[union-attr]
    early_fn_param = nn.Parameter(loaded["early_fn_vec"].to(device=device, dtype=torch.float32))  # type: ignore[union-attr]

    cos_emb0 = float(F.cosine_similarity(emb_eff[0:16].float().reshape(-1), emb_perm_teach[0:16].float().reshape(-1), dim=0).item())
    cos_emb500 = float(F.cosine_similarity(emb_eff[8000:8016].float().reshape(-1), emb_perm_teach[8000:8016].float().reshape(-1), dim=0).item())
    print(f"  [V13 Perm Anchor Check] tile0_cos={cos_emb0:.5f} tile500_cos={cos_emb500:.5f}", flush=True)
    assert cos_emb0 >= 0.975 and cos_emb500 >= 0.975, f"Permutation mismatch vs {init_t16c.name}: {cos_emb0:.5f}/{cos_emb500:.5f}"

    # Preserve Stage-1 fixed held-out validation anchor (`va_base_idx`) for apples-to-apples comparison
    n_base_seq = int(st["N_SEQ"])
    va_base_idx = torch.arange(15, n_base_seq, 16, dtype=torch.long)
    anchor_bundle = {
        "seq_ids": st["all_seq_ids"][va_base_idx.numpy()],  # type: ignore[index]
        "seq_nxt": st["all_seq_nxt"][va_base_idx.numpy()],  # type: ignore[index]
        "ans_mask": st["all_ans_mask"][va_base_idx.numpy()],  # type: ignore[index]
        "x_teach_perm": st["X_teach_perm"][va_base_idx].clone(),  # type: ignore[index]
    }

    # Free base corpus tensors from st before building V13 fresh corpus
    st.pop("X_teach_perm", None)
    st.pop("all_seq_ids", None)
    st.pop("all_seq_nxt", None)
    st.pop("all_ans_mask", None)
    gc.collect()

    prep = prepare_v13_corpus_vlm_and_teacher(
        st_base=st,
        e2e_layers=e2e_layers,
        perm_pi=perm_pi,
        H256_GPU=H256_GPU,
        rmsn_gpu=rmsn_gpu,
        apply_rope=apply_rope,
        rope_cs_s=rope_cs_s,
        rope_sn_s=rope_sn_s,
        rope_cs_g=rope_cs_g,
        rope_sn_g=rope_sn_g,
        device=device,
        compute_dtype=compute_dtype,
        gpu_vram_gb=gpu_vram_gb,
        max_text_seq=1280,
        max_vlm_seq=160,
        fit_als_lr=fit_als,
        lr_rank=lr_rank,
        anchor_bundle=anchor_bundle,
    )
    del emb_perm_teach, anchor_bundle
    st.pop("emb_raw", None)
    gc.collect()
    torch.cuda.empty_cache()

    all_seq_ids: np.ndarray = prep["all_seq_ids"]  # type: ignore[assignment]
    all_seq_nxt: np.ndarray = prep["all_seq_nxt"]  # type: ignore[assignment]
    all_ans_mask: np.ndarray = prep["all_ans_mask"]  # type: ignore[assignment]
    N_TEXT_SEQ = int(prep["N_TEXT_SEQ"])
    N_VLM_SEQ = int(prep["N_VLM_SEQ"])
    N_ANCHOR_SEQ = int(prep["N_ANCHOR_SEQ"])
    N_TRAIN_POOL = N_TEXT_SEQ + N_VLM_SEQ
    N_SEQ = int(prep["N_SEQ"])
    X_teach_perm: torch.Tensor = prep["X_teach_perm"]  # type: ignore[assignment]
    X_teach_l59: torch.Tensor = prep["X_teach_l59"]  # type: ignore[assignment]
    top_ids_cpu: torch.Tensor = prep["top_ids_cpu"]  # type: ignore[assignment]
    top_probs_cpu: torch.Tensor = prep["top_probs_cpu"]  # type: ignore[assignment]
    wo_head_norms: List[torch.Tensor] = prep["wo_head_norms"]  # type: ignore[assignment]
    teach_mod_sal_list: List[torch.Tensor] = prep["teach_mod_sal_list"]  # type: ignore[assignment]
    vis_pre_proj_all: torch.Tensor = prep["vis_pre_proj_all"]  # type: ignore[assignment]
    vlm_slot_indices: torch.Tensor = prep["vlm_slot_indices"]  # type: ignore[assignment]
    vis_proj_bf16_perm: torch.Tensor = prep["vis_proj_bf16_perm"]  # type: ignore[assignment]

    X_stud_0 = (emb_eff[torch.from_numpy(all_seq_ids)] * ESCALE).to(torch.float16)
    for si in range(N_TEXT_SEQ, N_TRAIN_POOL):
        pm = torch.from_numpy(all_seq_ids[si] == soft_tok)
        X_stud_0[si, pm] = X_teach_perm[si, pm]
    if N_ANCHOR_SEQ > 0:
        for si in range(N_TRAIN_POOL, N_SEQ):
            pm = torch.from_numpy(all_seq_ids[si] == soft_tok)
            if pm.any():
                X_stud_0[si, pm] = X_teach_perm[si, pm]

    va_seq_ids = torch.arange(15, N_TRAIN_POOL, 16, device="cpu", dtype=torch.long)
    tr_seq_ids = torch.tensor([i for i in range(N_TRAIN_POOL) if i % 16 != 15], device="cpu", dtype=torch.long)
    anchor_seq_ids = torch.arange(N_TRAIN_POOL, N_SEQ, device="cpu", dtype=torch.long) if N_ANCHOR_SEQ > 0 else None

    e2e_metrics = run_stage2_5_v13_e2e_bitplane(
        e2e_layers=e2e_layers,
        X_stud_0=X_stud_0,
        X_teach_l59=X_teach_l59,
        top_ids_cpu=top_ids_cpu,
        top_probs_cpu=top_probs_cpu,
        all_seq_nxt=all_seq_nxt,
        ans_mask_np=all_ans_mask,
        emb_eff=emb_eff,
        fn_param=fn_param,
        early_fn_param=early_fn_param,
        tr_seq_ids=tr_seq_ids,
        va_seq_ids=va_seq_ids,
        ctx=dict(st),
        rmsn_gpu=rmsn_gpu,
        apply_rope=apply_rope,
        rope_cs_s=rope_cs_s,
        rope_sn_s=rope_sn_s,
        rope_cs_g=rope_cs_g,
        rope_sn_g=rope_sn_g,
        H256_GPU=H256_GPU,
        device=device,
        gpu_vram_gb=gpu_vram_gb,
        e2e_steps=e2e_steps,
        micro_bs=micro_bs,
        grad_accum=grad_accum,
        lr_base=lr_base,
        ce_target=ce_target,
        ce_weight=ce_weight,
        anchor_seq_ids=anchor_seq_ids,
        enable_bitplane_ste=enable_bitplane_ste,
    )

    # Unpack existing quantized `embed_vision` as init (fallback to BF16 permuted if absent)
    vis_init_perm = vis_proj_bf16_perm
    for rec_v in vision_mat_recs:
        if rec_v[0] == "model.embed_vision.embedding_projection.weight":
            h64_tmp = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(device=device, dtype=torch.float32)
            u_v, sc_v, bi_v = v90.unpack_tile16_headers_and_units(rec_v[7], rec_v[1], rec_v[2], 64, 6, h64_tmp)
            vis_init_perm = v90.reconstruct_from_headers(u_v, sc_v, bi_v, None, h64_tmp).cpu()
            del h64_tmp, u_v, sc_v, bi_v
            break

    vision_metrics = run_stage3b_vision_grounding_qat(
        e2e_layers=e2e_layers,
        vis_mat_recs=vision_mat_recs,
        vis_pre_proj_all=vis_pre_proj_all,
        vlm_slot_indices=vlm_slot_indices,
        vis_proj_init_perm=vis_init_perm,
        all_seq_ids=all_seq_ids,
        all_seq_nxt=all_seq_nxt,
        all_ans_mask=all_ans_mask,
        N_TEXT_SEQ=N_TEXT_SEQ,
        N_VLM_SEQ=N_VLM_SEQ,
        X_teach_l59=X_teach_l59,
        top_ids_cpu=top_ids_cpu,
        top_probs_cpu=top_probs_cpu,
        emb_eff=emb_eff,
        fn_param=fn_param,
        ctx=dict(st),
        rmsn_gpu=rmsn_gpu,
        apply_rope=apply_rope,
        rope_cs_s=rope_cs_s,
        rope_sn_s=rope_sn_s,
        rope_cs_g=rope_cs_g,
        rope_sn_g=rope_sn_g,
        H256_GPU=H256_GPU,
        lib_fq=lib_fq,
        device=device,
        gpu_vram_gb=gpu_vram_gb,
        vis_steps=vis_steps,
    )
    if vision_metrics.get("embed_vision_updated"):
        h64_tmp = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(device=device, dtype=torch.float32)
        for rec_v in vision_mat_recs:
            if rec_v[0] == "model.embed_vision.embedding_projection.weight":
                u_v, sc_v, bi_v = v90.unpack_tile16_headers_and_units(rec_v[7], rec_v[1], rec_v[2], 64, 6, h64_tmp)
                w_vis_q = v90.reconstruct_from_headers(u_v, sc_v, bi_v, None, h64_tmp)
                with torch.no_grad():
                    for vi in range(N_VLM_SEQ):
                        si = N_TEXT_SEQ + vi
                        slots_v = vlm_slot_indices[vi]
                        valid_v = slots_v >= 0
                        if valid_v.any():
                            X_stud_0[si, slots_v[valid_v]] = F.linear(
                                vis_pre_proj_all[vi, valid_v].to(device=device, dtype=torch.float32), w_vis_q
                            ).to(torch.float16).cpu()
                del u_v, sc_v, bi_v, w_vis_q
                break
        del h64_tmp

    _offload_e2e_layers_cpu(e2e_layers)
    del top_ids_cpu, top_probs_cpu, vis_pre_proj_all, vlm_slot_indices, vis_proj_bf16_perm, vis_init_perm
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 4: Full Replay + Pack V13 T16C + Upgraded CRTR/HeadCRTR + Longer C8DB + Full-Pool 4-Step Assistant
    all_norms: List[Tuple[str, np.ndarray]] = [
        ("model.language_model.norm.weight", fn_param.detach().cpu().numpy().astype(np.float32)),
        ("model.language_model.early_exit_l29_norm.weight", early_fn_param.detach().cpu().numpy().astype(np.float32)),
    ]
    for li, lyr in enumerate(e2e_layers):
        pfx = f"model.language_model.layers.{li}"
        for nk, lk in (
            ("input_layernorm.weight", "g_in"),
            ("post_attention_layernorm.weight", "g_pa"),
            ("pre_feedforward_layernorm.weight", "g_pf"),
            ("post_feedforward_layernorm.weight", "g_pff"),
            ("self_attn.q_norm.weight", "g_qn"),
            ("self_attn.k_norm.weight", "g_kn"),
            ("layer_scalar", "layer_scalar"),
        ):
            all_norms.append((f"{pfx}.{nk}", lyr[lk].detach().cpu().numpy().astype(np.float32)))
    all_norms.extend(vision_norm_recs)

    total_mats = 1 + sum(len(l["projs"]) for l in e2e_layers) + len(vision_mat_recs)
    tmp_t16c = OUT_DIR / (OUT_T16C.name + ".tmp")
    MB_FWD = 32 if gpu_vram_gb >= 20.0 else 16
    ast_seqs = list(range(N_TRAIN_POOL))
    ast_set = set(ast_seqs)
    cap_kv58 = (
        {"k_rope": torch.zeros((N_TRAIN_POOL, NKV_S, v90.V9_SEQ_LEN, HD_S), dtype=torch.float16), "v_norm": torch.zeros((N_TRAIN_POOL, NKV_S, v90.V9_SEQ_LEN, HD_S), dtype=torch.float16)}
        if ast_steps > 0
        else None
    )
    cap_kv59 = (
        {"k_rope": torch.zeros((N_TRAIN_POOL, NKV_F, v90.V9_SEQ_LEN, HD_F), dtype=torch.float16), "v_norm": torch.zeros((N_TRAIN_POOL, NKV_F, v90.V9_SEQ_LEN, HD_F), dtype=torch.float16)}
        if ast_steps > 0
        else None
    )
    crtr_layers, head_crtr_layers, layer_logs = [], [], []
    X_replay = X_stud_0.clone()

    with (open(tmp_t16c, "wb") if write_t16c else nullcontext()) as fp:
        pos = 24
        if fp is not None:
            fp.write(struct.pack("<4s5I", p3.T16C_MAGIC, p3.T16C_VERSION, p3.ARCH_FLAGS, len(all_norms), total_mats, 0))
            for nname, narr in all_norms:
                nb = nname.encode("utf-8")
                a32 = np.ascontiguousarray(narr, dtype="<f4").ravel()
                fp.write(struct.pack("<H", len(nb)) + nb + struct.pack("<I", a32.size) + a32.tobytes())
                pos += 2 + len(nb) + 4 + a32.size * 4
            pos = p3._write_mat_record(fp, pos, "model.language_model.embed_tokens.weight", vocab_sz, D_MOD, V13_BLOCK_SIZE, 3 | p3.T16C_GAUSS_BIT, False, True, emb_pb, None, None)
        del emb_pb

        for l_idx, lyr in enumerate(e2e_layers):
            pfx = f"model.language_model.layers.{l_idx}"
            is_f = LAYER_TYPES[l_idx] == "full_attention"
            nkv, hd = (NKV_F, HD_F) if is_f else (NKV_S, HD_S)
            rot_d = int(round(hd * (PART_G if is_f else PART_L)))
            cs_r, sn_r = (rope_cs_g, rope_sn_g) if is_f else (rope_cs_s, rope_sn_s)
            rep = NH // nkv
            wo_head_norm = wo_head_norms[l_idx].to(device)
            mod_sal_cpu = teach_mod_sal_list[l_idx].float()

            w_stud: Dict[str, torch.Tensor] = {}
            for pn, prec in lyr["projs"].items():
                do, di, bsz_p, mode_p = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
                nb_m, asym_m = p3.MODE_TO_T16C[mode_p]
                n_tiles, n_blks, tblk_b = (do + 15) // 16, di // bsz_p, p3.tile16_blk_bytes(bsz_p, nb_m, asym_m)
                hdr_b = 64 if asym_m else 32
                arr_pb = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
                arr_pb[:, :, hdr_b:] = prec["planes_u8"].numpy().reshape(n_tiles, n_blks, tblk_b - hdr_b)
                pb_flat = arr_pb.reshape(-1)
                v90._c_update_t16c_headers(lib_fq, pb_flat, do, di, bsz_p, mode_p, prec["sc"], prec["bi"])
                lr_t = v93.quant_lr_int8_tuple(prec["u_lr"], prec["v_lr"]) if prec["u_lr"] is not None else None
                if fp is not None:
                    hdr_bits, out_pb = v90.finalize_t16c_payload(pb_flat, do, di, bsz_p, mode_p, prec["is_rm"], prec["is_cb"])
                    inv_np = prec["inv_s"].detach().float().cpu().numpy().astype("<f4") if prec["inv_s"] is not None else None
                    pos = p3._write_mat_record(fp, pos, f"{pfx}.{pn}.weight", do, di, bsz_p, hdr_bits, asym_m, True, out_pb, inv_np, lr_t)

                u_g, sc_g, bi_g = v90.unpack_tile16_headers_and_units(pb_flat, do, di, bsz_p, mode_p, H256_GPU)
                inv_g = prec["inv_s"].to(device, dtype=torch.float32) if prec["inv_s"] is not None else None
                w_eff = v90.reconstruct_from_headers(u_g, sc_g, bi_g, inv_g, H256_GPU)
                lrd = v90._lr_tuple_to_dense(lr_t, device)
                if lrd is not None:
                    w_eff = w_eff + lrd
                w_stud[pn] = w_eff

            g_in_s, g_pa_s = lyr["g_in"].to(device, dtype=torch.float32), lyr["g_pa"].to(device, dtype=torch.float32)
            g_pf_s, g_pff_s = lyr["g_pf"].to(device, dtype=torch.float32), lyr["g_pff"].to(device, dtype=torch.float32)
            g_qn_s, g_kn_s = lyr["g_qn"].to(device, dtype=torch.float32), lyr["g_kn"].to(device, dtype=torch.float32)
            lsc_s = float(lyr["layer_scalar"].item())

            xn_cpu, xf_cpu = torch.empty_like(X_replay), torch.empty_like(X_replay)
            head_e_cpu = torch.empty((N_SEQ * v90.V9_SEQ_LEN, NH), dtype=torch.float32)
            blk_e_cpu = torch.empty((N_SEQ * v90.V9_SEQ_LEN, v12.V12_MLP_BLOCKS), dtype=torch.float32)
            wq_s, wk_s = w_stud["self_attn.q_proj"], w_stud["self_attn.k_proj"]
            wv_s = wk_s if (is_f and K_EQ_V) else w_stud["self_attn.v_proj"]
            wo_s = w_stud["self_attn.o_proj"]
            wg_s, wu_s, wd_s = w_stud["mlp.gate_proj"], w_stud["mlp.up_proj"], w_stud["mlp.down_proj"]

            with torch.no_grad():
                for b0 in range(0, N_SEQ, MB_FWD):
                    b1 = min(b0 + MB_FWD, N_SEQ)
                    xb = X_replay[b0:b1].to(device, dtype=torch.float32)
                    xn = rmsn_gpu(xb, g_in_s)
                    xn_cpu[b0:b1] = xn.to(torch.float16).cpu()
                    q = apply_rope(rmsn_gpu(F.linear(xn, wq_s).view(b1 - b0, v90.V9_SEQ_LEN, NH, hd), g_qn_s), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                    k = apply_rope(rmsn_gpu(F.linear(xn, wk_s).view(b1 - b0, v90.V9_SEQ_LEN, nkv, hd), g_kn_s), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                    v = rmsn_gpu(F.linear(xn, wv_s).view(b1 - b0, v90.V9_SEQ_LEN, nkv, hd), None).transpose(1, 2)
                    if ast_steps > 0 and l_idx in (58, 59):
                        cap = cap_kv58 if l_idx == 58 else cap_kv59
                        assert cap is not None
                        for gi in range(b0, b1):
                            if gi in ast_set:
                                cap["k_rope"][gi] = k[gi - b0].to(torch.float16).cpu()
                                cap["v_norm"][gi] = v[gi - b0].to(torch.float16).cpu()
                    ctx_s = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0).transpose(1, 2).contiguous()
                    head_e_cpu[b0 * v90.V9_SEQ_LEN : b1 * v90.V9_SEQ_LEN] = (ctx_s.pow(2).sum(dim=-1).sqrt() * wo_head_norm.view(1, 1, NH)).reshape(-1, NH).cpu()
                    xm = xb + rmsn_gpu(F.linear(ctx_s.view(b1 - b0, v90.V9_SEQ_LEN, NH * hd), wo_s), g_pa_s)
                    xf = rmsn_gpu(xm, g_pf_s)
                    xf_cpu[b0:b1] = xf.to(torch.float16).cpu()
                    act_q = F.gelu(F.linear(xf, wg_s), approximate="tanh") * F.linear(xf, wu_s)
                    blk_e_cpu[b0 * v90.V9_SEQ_LEN : b1 * v90.V9_SEQ_LEN] = act_q.reshape(-1, v12.V12_MLP_BLOCKS, V13_BLOCK_SIZE).pow(2).sum(dim=-1).cpu()
                    X_replay[b0:b1] = ((xm + rmsn_gpu(F.linear(act_q, wd_s), g_pff_s)) * lsc_s).to(torch.float16).cpu()

            # Train routers strictly on N_TRAIN_POOL tokens (exclude anchor_seq_ids)
            train_tok_n = N_TRAIN_POOL * v90.V9_SEQ_LEN
            tok_stride = max(1, train_tok_n // 65536)
            xn_f = xn_cpu[:N_TRAIN_POOL].reshape(-1, D_MOD)[::tok_stride]
            he_f = head_e_cpu[:train_tok_n][::tok_stride]
            ntr_h = (xn_f.shape[0] * 9) // 10
            hr_net, hr_met = crtr.train_layer_router(
                xn_f[:ntr_h], he_f[:ntr_h], xn_f[ntr_h:], he_f[ntr_h:],
                top_p=float(v12.V12_HEAD_ROUTED) / float(NH), rank=v90.V9_HEAD_CRTR_RANK,
                steps=200, lr=3e-3, device=str(device), seed=300 + l_idx,
            )
            head_crtr_layers.append(crtr.quantize_layer_for_crtr(hr_net, V13_BLOCK_SIZE))

            xf_f = xf_cpu[:N_TRAIN_POOL].reshape(-1, D_MOD)[::tok_stride]
            be_f = blk_e_cpu[:train_tok_n][::tok_stride]
            ms_pool = mod_sal_cpu[:train_tok_n]
            my_f = (ms_pool[::tok_stride] > float(torch.quantile(ms_pool, 0.35).item())).float()
            ntr_r = (xf_f.shape[0] * 9) // 10
            r_net, r_met = crtr.train_layer_router(
                xf_f[:ntr_r], be_f[:ntr_r], xf_f[ntr_r:], be_f[ntr_r:],
                top_p=float(v12.V12_CRTR_TOP_BLOCKS) / float(v12.V12_MLP_BLOCKS), rank=v90.V9_CRTR_RANK,
                steps=240, lr=3e-3, mod_targets_tr=my_f[:ntr_r], mod_targets_va=my_f[ntr_r:],
                device=str(device), seed=100 + l_idx,
            )
            crtr_layers.append(crtr.quantize_layer_for_crtr(r_net, V13_BLOCK_SIZE))

            layer_logs.append({"l": l_idx, "crtr_recall": r_met["val_recall_after"], "head_crtr_recall": hr_met["val_recall_after"]})
            if (l_idx + 1) % 10 == 0 or l_idx in (0, V13_EARLY_LAYER, 59):
                print(f"  [V13 Replay L{l_idx:02d}/59] crtr12_rec={r_met['val_recall_after']:.3f} hr8_rec={hr_met['val_recall_after']:.3f}", flush=True)
            del w_stud, xn_cpu, xf_cpu, head_e_cpu, blk_e_cpu, mod_sal_cpu

        if fp is not None:
            for rec_v in vision_mat_recs:
                pos = p3._write_mat_record(fp, pos, *rec_v)

    if write_t16c:
        os.replace(tmp_t16c, OUT_T16C)
        vm_c, ve_c = v70.verify_t16c_integrity(OUT_T16C)
        assert vm_c == total_mats and ve_c == OUT_T16C.stat().st_size, f"Bad V13 T16C {vm_c}/{total_mats}"
        assert OUT_T16C.stat().st_size <= MAX_V13_T16C_BYTES, f"V13 .t16c size {OUT_T16C.stat().st_size} > {MAX_V13_T16C_BYTES}"
        cb_cnt = sdc.verify_t16c_file(OUT_T16C)["colblock_mats"]
    else:
        cb_cnt = 0
    l59_cos_final = float(F.cosine_similarity(X_replay[:N_TRAIN_POOL][-32:].reshape(-1, D_MOD).float(), X_teach_l59[:N_TRAIN_POOL][-32:].reshape(-1, D_MOD).float(), dim=-1).mean().item())
    assert l59_cos_final >= 0.72, f"Stage 4 Replay final L59 cosine failed gate: {l59_cos_final:.5f} < 0.72"

    crtr.export_crtr(crtr_layers, OUT_CRTR)
    crtr.export_crtr(head_crtr_layers, OUT_HEAD_CRTR)
    fn_eff_g = fn_param.detach().to(device=device, dtype=torch.float32)

    # Longer 500-step C8DB post_cell60 strictly on N_TRAIN_POOL (kept ONLY if quantized delta improves val KL)
    c8db_entries: List[dict] = []
    emb_g = emb_eff.to(device=device, dtype=compute_dtype)
    ans_flat = torch.nonzero(torch.from_numpy(all_ans_mask[:N_TRAIN_POOL].reshape(-1)), as_tuple=False).squeeze(1)
    sel_ans = ans_flat[torch.linspace(0, ans_flat.numel() - 1, min(32768, ans_flat.numel())).long()]
    s_t, t_t = sel_ans // v90.V9_SEQ_LEN, sel_ans % v90.V9_SEQ_LEN
    hs_ans = rmsn_gpu(X_replay[s_t, t_t].to(device).unsqueeze(1), fn_eff_g).squeeze(1).float()
    ht_ans = rmsn_gpu(X_teach_l59[s_t, t_t].to(device).unsqueeze(1), fn_eff_g).squeeze(1).float()
    nxt_ans = torch.from_numpy(all_seq_nxt[s_t.numpy(), t_t.numpy()]).to(device, dtype=torch.long)
    iv_fn = torch.arange(hs_ans.shape[0], device=device) % 10 == 0
    tr_idx60 = torch.nonzero(~iv_fn, as_tuple=False).squeeze(1)
    va_idx60 = torch.nonzero(iv_fn, as_tuple=False).squeeze(1)
    with torch.no_grad():
        top_ids_c = [torch.topk((ht_ans[i0 : min(i0 + 512, ht_ans.shape[0])] @ emb_g.float().T), 16, dim=-1).indices.reshape(-1) for i0 in range(0, min(8192, ht_ans.shape[0]), 512)]
        uniq_c, cnt_c = torch.unique(torch.cat(top_ids_c), return_counts=True)
        cand_c60 = torch.unique(torch.cat([uniq_c[torch.topk(cnt_c, min(4096, uniq_c.numel())).indices], nxt_ans]))
        W_c60 = emb_g[cand_c60].float()
    m60 = c8d.Cuneiform8DPatternAdapter(d_out=D_MOD, d_in=D_MOD, rank=32, n_experts=8, top_k=2, temperature=0.5, gate_scale=1.0).to(device)
    o60 = torch.optim.AdamW(m60.parameters(), lr=2.5e-3, weight_decay=2e-2)
    s60 = torch.optim.lr_scheduler.CosineAnnealingLR(o60, T_max=500, eta_min=1e-4)
    best_kl60, best_sd60 = 1e9, None
    for st60 in range(500):
        o60.zero_grad()
        pb60 = tr_idx60[torch.randint(0, tr_idx60.numel(), (min(1024, tr_idx60.numel()),), device=device)]
        da60, _, lb60 = m60(hs_ans[pb60])
        hp60 = hs_ans[pb60] + da60
        with torch.no_grad():
            pt_b = F.softmax(SOFTCAP * torch.tanh((ht_ans[pb60] @ W_c60.T) / SOFTCAP), dim=-1)
        ls_b = SOFTCAP * torch.tanh((hp60 @ W_c60.T) / SOFTCAP)
        loss60 = (pt_b * (torch.log(pt_b.clamp(min=1e-12)) - F.log_softmax(ls_b, dim=-1))).sum(dim=-1).mean() + 2.0 * F.mse_loss(hp60, ht_ans[pb60]) + 0.5 * (1.0 - F.cosine_similarity(hp60, ht_ans[pb60], dim=-1).mean()) + 0.005 * lb60
        loss60.backward()
        torch.nn.utils.clip_grad_norm_(m60.parameters(), 1.0)
        o60.step(); s60.step()
        if (st60 + 1) % 100 == 0:
            with torch.no_grad():
                lp_v = F.log_softmax(SOFTCAP * torch.tanh(((hs_ans[va_idx60] + m60(hs_ans[va_idx60])[0]) @ W_c60.T) / SOFTCAP), dim=-1)
                pt_v = F.softmax(SOFTCAP * torch.tanh((ht_ans[va_idx60] @ W_c60.T) / SOFTCAP), dim=-1)
                klv = float((pt_v * (torch.log(pt_v.clamp(min=1e-12)) - lp_v)).sum(dim=-1).mean().item())
                if klv < best_kl60:
                    best_kl60, best_sd60 = klv, {k: v.detach().cpu().clone() for k, v in m60.state_dict().items()}
    mc60 = m60.cpu()
    if best_sd60 is not None:
        mc60.load_state_dict(best_sd60)
    cents60, experts60 = mc60.export_quantized_arrays()
    with torch.no_grad():
        lp_0 = F.log_softmax(SOFTCAP * torch.tanh((hs_ans[va_idx60] @ W_c60.T) / SOFTCAP), dim=-1)
        lp_q = F.log_softmax(SOFTCAP * torch.tanh(((hs_ans[va_idx60] + v90._eval_c8d_gpu(hs_ans[va_idx60], cents60, experts60, H8_GPU)) @ W_c60.T) / SOFTCAP), dim=-1)
        pt_v = F.softmax(SOFTCAP * torch.tanh((ht_ans[va_idx60] @ W_c60.T) / SOFTCAP), dim=-1)
        kl60_0 = float((pt_v * (torch.log(pt_v.clamp(min=1e-12)) - lp_0)).sum(dim=-1).mean().item())
        kl60_q = float((pt_v * (torch.log(pt_v.clamp(min=1e-12)) - lp_q)).sum(dim=-1).mean().item())
    keep_c60 = kl60_q < kl60_0
    if keep_c60:
        exp_r60 = [c8d._c6d_radicals("general", "vector", "compute", "native", "layer", "positive", e) for e in range(8)]
        c8db_entries.append({"name": "model.language_model.norm.post_cell60", "d_out": D_MOD, "d_in": D_MOD, "rank": 32, "top_k": 2, "c6d": exp_r60[0], "temperature": 0.5, "gate_scale": 1.0, "centroids": cents60, "expert_radicals": exp_r60, "experts": experts60})
    c8d.write_c8db_file(OUT_C8D, [], c8db_entries)
    print(f"[V13 C8DB post_cell60] val_kl={kl60_0:.4f}->{kl60_q:.4f} | kept={keep_c60}", flush=True)
    del m60, mc60, o60, s60, hs_ans, ht_ans, W_c60, cand_c60
    torch.cuda.empty_cache()

    # Full-Pool 4-Step Rollout Target-Shared Assistant (skipped in `e2e-only` mode)
    ast_metrics: Dict[str, object] = {"skipped": True, "steps": 0}
    bh_metrics: Dict[str, object] = {"skipped": True, "steps": 0}
    if ast_steps > 0:
        assert cap_kv58 is not None and cap_kv59 is not None
        hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
        ast_dir = Path(snapshot_download("google/gemma-4-31B-it-assistant", local_dir="/tmp/gemma4_ast", token=hf_tok, ignore_patterns=["*.bin", "*.pt"]))
        ast_sd_raw: Dict[str, torch.Tensor] = {}
        with safe_open(ast_dir / "model.safetensors", framework="pt", device="cpu") as sf_a:
            for k in sf_a.keys():
                ast_sd_raw[k] = sf_a.get_tensor(k)
        ast_sd = v10.permute_assistant_state_dict(ast_sd_raw, perm_pi, D_MOD)
        del ast_sd_raw

        ast_dtype = compute_dtype if compute_dtype == torch.bfloat16 else torch.float32
        ast_mod = v90.Gemma4AssistantTrain(
            ast_sd, d_mod=D_MOD, nh=NH, nkv_s=NKV_S, nkv_f=NKV_F, hd_s=HD_S, hd_f=HD_F,
            theta_l=THETA_L, part_l=PART_L, theta_g=THETA_G, part_g=PART_G, seq_len=v90.V9_SEQ_LEN, eps=EPS, compute_dtype=ast_dtype,
        ).to(device)
        with torch.no_grad():
            ast_h_final = torch.empty((len(ast_seqs), v90.V9_SEQ_LEN, D_MOD), dtype=torch.float16)
            for ai, gi in enumerate(ast_seqs):
                hf_ai = rmsn_gpu(X_replay[gi].to(device), fn_eff_g).float()
                if keep_c60:
                    hf_ai = hf_ai + v90._eval_c8d_gpu(hf_ai, cents60, experts60, H8_GPU)
                ast_h_final[ai] = hf_ai.to(torch.float16).cpu()
            nxt_ast = torch.from_numpy(all_seq_nxt[ast_seqs].reshape(-1)).long()
            uniq_a, cnts_a = torch.unique(nxt_ast, return_counts=True)
            cand_ids = uniq_a[torch.topk(cnts_a, min(16384, uniq_a.numel())).indices].to(device)
            W_cand_g = emb_g[cand_ids].float()

        n_ast_tr = max(1, (len(ast_seqs) * 7) // 8)
        TAU_AST = 1.5

        def eval_ast() -> Tuple[float, float]:
            with torch.no_grad():
                agrs = kls = 0.0
                cnt = 0
                for ai in range(n_ast_tr, len(ast_seqs)):
                    gi = ast_seqs[ai]
                    te = (emb_g[torch.from_numpy(all_seq_ids[gi, 1:]).long().to(device)].float() * ESCALE).unsqueeze(0)
                    ha = ast_mod.forward_seq(
                        te, ast_h_final[ai : ai + 1, :-1].to(device).float(),
                        cap_kv58["k_rope"][gi].unsqueeze(0).to(device), cap_kv58["v_norm"][gi].unsqueeze(0).to(device),
                        cap_kv59["k_rope"][gi].unsqueeze(0).to(device), cap_kv59["v_norm"][gi].unsqueeze(0).to(device),
                    ).squeeze(0)
                    hpost_n = rmsn_gpu(F.linear(ha.to(ast_dtype), ast_mod.post.to(ast_dtype)).float(), fn_eff_g)
                    zs = SOFTCAP * torch.tanh((ast_h_final[ai, 1:].to(device).float() @ W_cand_g.T) / SOFTCAP)
                    za = SOFTCAP * torch.tanh((hpost_n @ W_cand_g.T) / SOFTCAP)
                    ps = F.softmax(zs / TAU_AST, dim=-1)
                    kls += float(((ps * (torch.log(ps.clamp(min=1e-12)) - F.log_softmax(za / TAU_AST, dim=-1))).sum(dim=-1) * (TAU_AST * TAU_AST)).sum().item())
                    agrs += float((za.argmax(dim=-1) == zs.argmax(dim=-1)).float().sum().item())
                    cnt += ha.shape[0]
                return kls / max(cnt, 1), agrs / max(cnt, 1)

        akl0, aagr0 = eval_ast()
        opt_a = torch.optim.AdamW(ast_mod.parameters(), lr=3.0e-4, weight_decay=1e-4)
        sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=ast_steps, eta_min=1.5e-5)
        best_aagr, best_asd = aagr0, {k: v.detach().cpu().clone() for k, v in ast_mod.state_dict().items()}
        ast_bs = 8 if gpu_vram_gb >= 20.0 else 4
        rng_a = np.random.default_rng(1313)
        for st_a in range(ast_steps):
            opt_a.zero_grad()
            bais = rng_a.choice(n_ast_tr, size=min(ast_bs, n_ast_tr), replace=False).tolist()
            te_l, bh_l, k58_l, v58_l, k59_l, v59_l, ht_l = [], [], [], [], [], [], []
            for ai in bais:
                gi = ast_seqs[ai]
                te_l.append(emb_g[torch.from_numpy(all_seq_ids[gi, 1:]).long().to(device)].float() * ESCALE)
                bh_l.append(ast_h_final[ai, :-1].to(device).float())
                k58_l.append(cap_kv58["k_rope"][gi].to(device))
                v58_l.append(cap_kv58["v_norm"][gi].to(device))
                k59_l.append(cap_kv59["k_rope"][gi].to(device))
                v59_l.append(cap_kv59["v_norm"][gi].to(device))
                ht_l.append(ast_h_final[ai, 1:].to(device).float())
            te_s, bh_s = torch.stack(te_l), torch.stack(bh_l)
            k58_s, v58_s, k59_s, v59_s = torch.stack(k58_l), torch.stack(v58_l), torch.stack(k59_l), torch.stack(v59_l)
            hst = torch.stack(ht_l)

            with torch.no_grad():
                zs = SOFTCAP * torch.tanh((hst.reshape(-1, D_MOD) @ W_cand_g.T) / SOFTCAP)
                ps, ys_t1 = F.softmax(zs / TAU_AST, dim=-1), zs.argmax(dim=-1)

            ha1 = ast_mod.forward_seq(te_s, bh_s, k58_s, v58_s, k59_s, v59_s)
            hp1 = rmsn_gpu(F.linear(ha1.to(ast_dtype), ast_mod.post.to(ast_dtype)).float(), fn_eff_g)
            za1 = SOFTCAP * torch.tanh((hp1.reshape(-1, D_MOD) @ W_cand_g.T) / SOFTCAP)

            bh2 = torch.cat([bh_s[:, :1], hp1[:, :-1]], dim=1)
            ha2 = ast_mod.forward_seq(te_s, bh2, k58_s, v58_s, k59_s, v59_s)
            hp2 = rmsn_gpu(F.linear(ha2.to(ast_dtype), ast_mod.post.to(ast_dtype)).float(), fn_eff_g)

            bh3 = torch.cat([bh_s[:, :1], hp2[:, :-1]], dim=1)
            ha3 = ast_mod.forward_seq(te_s, bh3, k58_s, v58_s, k59_s, v59_s)
            hp3 = rmsn_gpu(F.linear(ha3.to(ast_dtype), ast_mod.post.to(ast_dtype)).float(), fn_eff_g)

            bh4 = torch.cat([bh_s[:, :1], hp3[:, :-1]], dim=1)
            ha4 = ast_mod.forward_seq(te_s, bh4, k58_s, v58_s, k59_s, v59_s)
            hp4 = rmsn_gpu(F.linear(ha4.to(ast_dtype), ast_mod.post.to(ast_dtype)).float(), fn_eff_g)

            loss_a = (
                ((ps * (torch.log(ps.clamp(min=1e-12)) - F.log_softmax(za1 / TAU_AST, dim=-1))).sum(dim=-1) * (TAU_AST * TAU_AST)).mean()
                + 0.45 * F.cross_entropy(za1, ys_t1)
                + 0.40 * (F.mse_loss(hp1, hst) / (hst.var() + 1e-5))
                + 0.30 * (1.0 - F.cosine_similarity(hp2[:, 1:], hst[:, 1:], dim=-1).mean())
                + 0.25 * (1.0 - F.cosine_similarity(hp3[:, 2:], hst[:, 2:], dim=-1).mean())
                + 0.20 * (1.0 - F.cosine_similarity(hp4[:, 3:], hst[:, 3:], dim=-1).mean())
            )
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(ast_mod.parameters(), 1.0)
            opt_a.step()
            sch_a.step()
            if (st_a + 1) % 200 == 0 or (st_a + 1) == ast_steps:
                klv, agrv = eval_ast()
                print(f"    [V13 Ast step {st_a+1:04d}/{ast_steps}] Val KL={klv:.4f} TargetSharedTop1={agrv*100:.1f}%", flush=True)
                if agrv > best_aagr:
                    best_aagr, best_asd = agrv, {k: v.detach().cpu().clone() for k, v in ast_mod.state_dict().items()}

        ast_mod.load_state_dict({k: v.to(device) for k, v in best_asd.items()})
        akl1, aagr1 = eval_ast()
        print(f"  [V13 Target-Shared Assistant (4-step, pool={len(ast_seqs)})] Val KL={akl0:.4f}->{akl1:.4f} | Top1Agree={aagr0*100:.1f}%->{aagr1*100:.1f}%", flush=True)

        ast_sd["pre_projection.weight"] = ast_mod.pre.detach().to(torch.bfloat16).cpu()
        ast_sd["post_projection.weight"] = ast_mod.post.detach().to(torch.bfloat16).cpu()
        ast_sd["model.norm.weight"] = ast_mod.fn.detach().to(torch.bfloat16).cpu()
        for la, m in enumerate(ast_mod.layers):
            pa_k = f"model.layers.{la}."
            for k_s, par in [
                ("self_attn.q_proj.weight", m.q_proj), ("self_attn.o_proj.weight", m.o_proj),
                ("mlp.gate_proj.weight", m.gate), ("mlp.up_proj.weight", m.up), ("mlp.down_proj.weight", m.down),
                ("input_layernorm.weight", m.n_in), ("self_attn.q_norm.weight", m.n_qn),
                ("post_attention_layernorm.weight", m.n_pa), ("pre_feedforward_layernorm.weight", m.n_pf),
                ("post_feedforward_layernorm.weight", m.n_pff),
            ]:
                ast_sd[pa_k + k_s] = par.detach().to(torch.bfloat16).cpu()
            ast_sd[pa_k + "layer_scalar"] = m.lsc.detach().to(torch.bfloat16).cpu().reshape(ast_sd[pa_k + "layer_scalar"].shape)
        ast_sf = OUT_DIR / "assistant_v13_permuted.safetensors"
        st_save_file(ast_sd, str(ast_sf))
        bhmod.pack_assistant_body_from_safetensors(ast_sf, OUT_AST_Q2, body_bits=2, block_size=64, has_fwht=True)
        bhmod.pack_assistant_body_from_safetensors(ast_sf, OUT_AST_Q4, body_bits=4, block_size=64, has_fwht=True)
        ast_sf.unlink(missing_ok=True)
        del opt_a, sch_a, ast_sd, best_asd, W_cand_g
        ast_metrics = {"kl_before": round(akl0, 4), "kl_after": round(akl1, 4), "top1_before": round(aagr0, 4), "top1_after": round(aagr1, 4), "steps": ast_steps, "rollout_k": 4, "pool_seqs": len(ast_seqs)}

        trie = bhmod.BpePrefixTrie.from_tokenizer_json(tok_path)
        h_ast_chunks = []
        with torch.no_grad():
            for b0 in range(0, len(ast_seqs), 32):
                bais = list(range(b0, min(b0 + 32, len(ast_seqs))))
                gis = [ast_seqs[ai] for ai in bais]
                te_s = torch.stack([emb_g[torch.from_numpy(all_seq_ids[gi, 1:]).long().to(device)].float() * ESCALE for gi in gis])
                bh_s = ast_h_final[b0 : b0 + len(bais), :-1].to(device).float()
                k58_s = torch.stack([cap_kv58["k_rope"][gi].to(device) for gi in gis])
                v58_s = torch.stack([cap_kv58["v_norm"][gi].to(device) for gi in gis])
                k59_s = torch.stack([cap_kv59["k_rope"][gi].to(device) for gi in gis])
                v59_s = torch.stack([cap_kv59["v_norm"][gi].to(device) for gi in gis])
                h_ast_chunks.append(ast_mod.forward_seq(te_s, bh_s, k58_s, v58_s, k59_s, v59_s).cpu())
        ast_post_g = ast_mod.post.detach().to(device=device, dtype=ast_dtype)
        del ast_mod, cap_kv58, cap_kv59
        torch.cuda.empty_cache()

        H_ast_all = torch.cat(h_ast_chunks, dim=0).reshape(-1, 1024)
        H_stud_tgt = ast_h_final[:, 1:, :].reshape(-1, D_MOD)
        top_ids_t = torch.empty((H_stud_tgt.shape[0], 64), dtype=torch.int32)
        top_probs_t = torch.empty((H_stud_tgt.shape[0], 64), dtype=torch.float32)
        with torch.no_grad():
            for i0 in range(0, H_stud_tgt.shape[0], 512):
                i1 = min(i0 + 512, H_stud_tgt.shape[0])
                hp_b = rmsn_gpu(F.linear(H_ast_all[i0:i1].to(device, dtype=ast_dtype), ast_post_g).float(), fn_eff_g)
                h_blend = (0.60 * hp_b + 0.40 * H_stud_tgt[i0:i1].to(device, dtype=torch.float32)).clamp(-65000.0, 65000.0).to(compute_dtype)
                lg_b = SOFTCAP * torch.tanh((h_blend @ emb_g.T).float() / SOFTCAP)
                tv, ti = torch.topk(lg_b, k=64, dim=-1)
                top_probs_t[i0:i1] = F.softmax(tv / 0.5, dim=-1).cpu()
                top_ids_t[i0:i1] = ti.to(torch.int32).cpu()
        del emb_g, ast_post_g, H_stud_tgt, ast_h_final
        student_argmax_ids = torch.tensor(v70.select_first_valid_trie_ids(top_ids_t, trie), dtype=torch.long)
        act_bundle = OUT_DIR / "v13_bhdr_acts.pt"
        torch.save({"h_final": H_ast_all.half(), "gold_ids": student_argmax_ids, "top_ids": top_ids_t, "top_probs": top_probs_t}, act_bundle)
        bh_rpt = bhmod.train_from_activations(act_bundle, tok_path, OUT_BHDR, d_byte=256, max_bytes=48, steps=bhdr_steps, batch_size=256, lr=3e-3, device=str(device))
        act_bundle.unlink(missing_ok=True)
        bh_loaded = bhmod.load_bhdr_v1(OUT_BHDR)
        beam_hits = sum(1 for hv, gv in zip(H_ast_all[-256:].numpy().astype(np.float32), student_argmax_ids[-256:].tolist()) if bhmod.decode_bhdr_np_beam(bh_loaded, trie, hv, beam_width=2)[0] == gv)
        bh_metrics = {**bh_rpt["metrics"], "heldout_beam_top1_acc": round(beam_hits / 256.0, 4), "steps": bhdr_steps}
        assert bh_metrics["heldout_beam_top1_acc"] >= 0.20, f"BHDR-256 heldout_beam_top1_acc failed gate: {bh_metrics['heldout_beam_top1_acc']}"
        del H_ast_all, student_argmax_ids, top_ids_t, top_probs_t

    artifact_list: List[Path] = [OUT_CRTR, OUT_HEAD_CRTR, OUT_C8D]
    if write_t16c:
        artifact_list.insert(0, OUT_T16C)
    if ast_steps > 0:
        artifact_list.extend([OUT_AST_Q2, OUT_AST_Q4, OUT_BHDR])
    artifacts = {}
    for fp_out in artifact_list:
        sz_b = fp_out.stat().st_size
        hx_b = v90._sha256_file(fp_out)
        if DRIVE_DIR is not None:
            v90._drive_safe_copy(fp_out, DRIVE_DIR / fp_out.name)
        artifacts[fp_out.name] = {"bytes": sz_b, "sha256": hx_b}

    rpt = {
        "version": "V13-FRONTIER-QAT-BITPLANE-STE-VISION",
        "revision": V13_PIPELINE_REVISION,
        "mode": mode,
        "init_t16c": str(init_t16c),
        "gpu": gpu_name,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "t16c_bytes": OUT_T16C.stat().st_size if write_t16c else None,
        "t16c_gib": round(OUT_T16C.stat().st_size / (1024**3), 4) if write_t16c else None,
        "budget": bgt,
        "colblock_mats": cb_cnt,
        "l59_cos": round(l59_cos_final, 5),
        "corpus": {"n_text_seq": N_TEXT_SEQ, "n_vlm_seq": N_VLM_SEQ, "n_anchor_seq": N_ANCHOR_SEQ, "domains": prep["domain_counts"], "als_fitted": prep["als_fitted"], "als_zero_fallback": prep["als_zero_fallback"]},
        "e2e_stage2_5": e2e_metrics,
        "vision_grounding": vision_metrics,
        "crtr_mean_recall": round(float(np.mean([r["crtr_recall"] for r in layer_logs])), 5),
        "head_crtr_mean_recall": round(float(np.mean([r["head_crtr_recall"] for r in layer_logs])), 5),
        "c8db_post_cell60": {"kl_before": round(kl60_0, 4), "kl_after": round(kl60_q, 4), "kept": keep_c60},
        "assistant_target_shared": ast_metrics,
        "bhdr256": bh_metrics,
        "artifacts": artifacts,
    }
    OUT_REPORT.write_text(json.dumps(rpt, indent=2) + "\n", encoding="utf-8")
    sums_v13 = OUT_DIR / "SHA256SUMS_V13.txt"
    sums_v13.write_text("".join(f"{v['sha256']}  {k}\n" for k, v in artifacts.items()), encoding="utf-8")
    if DRIVE_DIR is not None:
        v90._drive_safe_copy(OUT_REPORT, DRIVE_DIR / OUT_REPORT.name)
        v90._drive_safe_copy(sums_v13, DRIVE_DIR / sums_v13.name)
        shutil.rmtree(CKPT_DIR, ignore_errors=True)
        expected_sha = {k: v["sha256"] for k, v in artifacts.items()}
        expected_sha[OUT_REPORT.name] = v90._sha256_file(OUT_REPORT)
        expected_sha[sums_v13.name] = v90._sha256_file(sums_v13)
        v90._verify_drive_sha256(DRIVE_DIR, expected_sha)

    dkl_s = f"{e2e_metrics['val_kl_after']:.4f}" if "val_kl_after" in e2e_metrics else "skipped"
    ckl_s = f"{e2e_metrics['val_cca_tier2_kl_after']:.4f}" if "val_cca_tier2_kl_after" in e2e_metrics else "skipped"
    akl_s = f"{e2e_metrics['anchor_kl_after']:.4f}" if e2e_metrics.get("anchor_kl_after") is not None else "n/a"
    ast_s = f"{float(ast_metrics['top1_after'])*100:.1f}%" if "top1_after" in ast_metrics else "skipped"
    print(
        f"[V13 COMPLETE] mode={mode} elapsed={(time.perf_counter()-t0_all)/60:.1f} min | "
        f"t16c_gib={rpt['t16c_gib']} | dense_kl={dkl_s} cca_tier2_kl={ckl_s} anchor_kl={akl_s} | ast_top1={ast_s}",
        flush=True,
    )
    if os.environ.get("COLAB_AUTO_UNASSIGN", "1") == "1":
        v90._flush_drive_before_unassign()
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as exc:
            print(f"[Auto-Unassign Note] {exc}", flush=True)
    return rpt


def run_selftest() -> int:
    """Mandatory 6-gate fail-closed CPU verification battery for V13 Frontier QAT."""
    failures = 0

    def gate(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        if not ok:
            failures += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    # Gate 1: Bit-exact unpack_planes_to_units <-> pack_units_to_planes across modes (0, 5, 4, 6) & padded d_out
    rng = np.random.default_rng(13)
    bits_tbl, lv_tbls = v93.make_unpack_tables(torch.device("cpu"), dtype=torch.float32)
    g1_ok = True
    for mode_i in (0, 5, 4, 6):
        do, di, bsz = (20 if mode_i == 0 else 32), 512, 256
        nb_m, _ = p3.MODE_TO_T16C[mode_i]
        eff_b = nb_m & 0x1F
        pl_orig = torch.from_numpy(rng.integers(0, 256, size=((do + 15) // 16, di // bsz, eff_b, bsz // 8, 16), dtype=np.uint8))
        qi = unpack_planes_to_indices(pl_orig, mode_i, do, di, bsz, bits_tbl)
        pl_rec = pack_units_to_planes(qi, mode_i, do, di, bsz)
        u_orig = v93.unpack_planes_to_units(pl_orig, mode_i, do, di, bsz, bits_tbl, lv_tbls[mode_i])
        u_rec = v93.unpack_planes_to_units(pl_rec, mode_i, do, di, bsz, bits_tbl, lv_tbls[mode_i])
        if not torch.equal(u_orig, u_rec):
            g1_ok = False
    gate("Gate 1: Vectorized Bitplane Pack <-> Unpack Exact Parity (1b/2b/3b + padded tiles)", g1_ok)

    # Gate 2: V13 budget checks (r=0 Pi4-safe zero delta AND r=4 Core/Early Down LR < V10) + ALS fit
    bgt0 = compute_v13_budget_bytes(lr_rank=0)
    bgt = compute_v13_budget_bytes(lr_rank=V13_CORE_LR_RANK)
    v10_b = int(v10.compute_v10_budget_bytes()["total_t16c_bytes"])
    als_x = torch.randn(48, 64)
    als_w = torch.randn(32, 4) @ torch.randn(4, 64) * 0.25
    als_t, _ = v10.fit_v10_als_lr_int8(als_w, torch.zeros_like(als_w), als_x, V13_CORE_LR_RANK)
    g2_ok = (
        float(bgt0["delta_vs_v12_mib"]) == 0.0
        and int(bgt["total_t16c_bytes"]) < v10_b
        and int(bgt["total_t16c_bytes"]) <= MAX_V13_T16C_BYTES
        and float(bgt["delta_vs_v12_mib"]) <= 2.25
        and int(bgt["added_core_down_lr_count"]) == len(V13_ALS_DOWN_LAYERS)
        and len(bgt["unprotected_cores"]) == 0
        and als_t is not None
    )
    gate("Gate 2: V13 r=0 (+0.00 MiB) & r=4 (+2.09 MiB < V12 Margin) Budgets + 17 Core LR", g2_ok, f"r0={bgt0['total_t16c_gib']} GiB, r4={bgt['total_t16c_gib']} GiB, delta_v12={bgt['delta_vs_v12_mib']} MiB")

    # Gate 3: Discrete Bitplane Hysteresis Vote STE reduces real loss via bit flips + rollback safety
    torch.manual_seed(13)
    do, di, bsz = 64, 64, 64
    h64 = torch.from_numpy(pa.make_sylvester_hadamard(bsz)).float()
    lv64 = v93.make_unpack_tables(torch.device("cpu"), dtype=torch.float32)[1]
    x_s = torch.randn(16, di)
    w_tgt = torch.randn(do, di) * 0.20
    y_tgt = x_s @ w_tgt.T
    pl_init = torch.from_numpy(rng.integers(0, 256, size=(do // 16, di // bsz, 1, bsz // 8, 16), dtype=np.uint8))
    proj_toy = {
        "do": do, "di": di, "bsize": bsz, "mode_i": 0, "is_rm": True, "is_cb": True,
        "planes_u8": pl_init.clone(), "sc": nn.Parameter(torch.full((do, 1), 0.15)), "bi": nn.Parameter(torch.zeros((do, 1))),
        "inv_s": None, "u_lr": None, "v_lr": None, "flip_votes": torch.zeros((do, 1, bsz), dtype=torch.int8),
    }
    toy_layers = [{"projs": {"mlp.down_proj": proj_toy}}]
    with torch.no_grad():
        loss0 = float(F.mse_loss(bitserial_linear_v13(x_s, proj_toy, bits_tbl, lv64, h64, False, False), y_tgt).item())
    opt_toy = torch.optim.AdamW([proj_toy["sc"], proj_toy["bi"]], lr=5e-3)
    for _ in range(16):
        opt_toy.zero_grad()
        l_t = F.mse_loss(bitserial_linear_v13(x_s, proj_toy, bits_tbl, lv64, h64, False, True), y_tgt)
        l_t.backward()
        opt_toy.step()
    n_fl, _, bkp = apply_bitplane_hysteresis_flips(toy_layers, bits_tbl, lv64, vote_thresh=20, max_flip_frac=0.10)
    with torch.no_grad():
        loss1 = float(F.mse_loss(bitserial_linear_v13(x_s, proj_toy, bits_tbl, lv64, h64, False, False), y_tgt).item())
    _revert_bitplane_backup(toy_layers, bkp)
    reverted_ok = torch.equal(proj_toy["planes_u8"], pl_init)
    gate("Gate 3: Discrete Bitplane Hysteresis Vote STE Flips Bits, Drops MSE & Reverts Cleanly", (n_fl > 0) and (loss1 < loss0 * 0.85) and reverted_ok, f"flips={n_fl}, mse {loss0:.3f}->{loss1:.3f}")

    # Gate 4: Rule 2 Decontamination on fresh domain builder & fail-closed leak rejection
    class _MockTk:
        def token_to_id(self, _s: str) -> int:
            return 2

        def encode(self, txt: str, add_special_tokens: bool = False):
            ids = [((ord(c) % 200) + 10) for c in txt[:48]]
            return type("E", (), {"ids": ids})()

    syn_rows = [("arc_science", f"Question {i}: what happens when ice melts cleanly?", f"It changes from solid to liquid phase cleanly ({i}).") for i in range(20)]
    syn_rows.append(("arc_science", "If 5x + 3 = 38, what is the value of 2x - 1?", "Leak test"))
    ids_c, nxt_c, m_c, dom_c = build_v13_fresh_decontaminated_text_corpus(_MockTk(), max_text_seq=16, seq_len=32, hf_rows_override=syn_rows)
    leak_caught = False
    try:
        v90.verify_corpus_decontaminated(["If 5x + 3 = 38, what is the value of 2x - 1?"])
    except ValueError:
        leak_caught = True
    gate("Gate 4: Fresh Corpus Domain Screening & Fail-Closed Holdout Rejection", ids_c.shape == (16, 32) and dom_c.get("arc_science") == 16 and leak_caught)

    # Gate 5: Joint Vision 3-bit Gaussian + H64 STE gradient flow through frozen Student LM layer
    torch.manual_seed(55)
    lv3 = torch.tensor(_GAUSS3_LV, dtype=torch.float32)
    mid3 = torch.tensor(_GAUSS3_MID, dtype=torch.float32)
    w_v_p = nn.Parameter(torch.randn(64, 64) * 0.08)
    vis_in = torch.randn(4, 64)
    sc_f = nn.Parameter(torch.full((64, 1), 0.12), requires_grad=False)
    proj_lm_f = {"do": 64, "di": 64, "bsize": 64, "mode_i": 5, "planes_u8": torch.from_numpy(rng.integers(0, 256, size=(4, 1, 2, 8, 16), dtype=np.uint8)), "sc": sc_f, "bi": None, "inv_s": None, "u_lr": None, "v_lr": None}
    vis_tgt = torch.randn(4, 64)
    opt_vg = torch.optim.AdamW([w_v_p], lr=5e-2)
    vl0 = vl1 = 0.0
    for iv in range(12):
        opt_vg.zero_grad()
        x_v_emb = F.linear(vis_in, _vis_proj_3bit_ste(w_v_p, h64, lv3, mid3))
        y_lm = bitserial_linear_v13(x_v_emb, proj_lm_f, bits_tbl, lv64, h64, False, False)
        lv = F.mse_loss(y_lm, vis_tgt)
        if iv == 0:
            vl0 = float(lv.item())
        lv.backward()
        assert w_v_p.grad is not None and torch.isfinite(w_v_p.grad).all()
        opt_vg.step()
        vl1 = float(lv.item())
    gate("Gate 5: Joint Vision 3b-H64 STE Backprop Through Frozen LM Weight", vl1 < vl0 * 0.70, f"mse {vl0:.4f}->{vl1:.4f}")

    # Gate 6: 4-step Assistant Rollout backprop convergence & fail-closed FileNotFoundError on missing --init-t16c
    ast_t = v90.Gemma4AssistantRolloutNet(d_backbone=32, d_ast=32, n_layers=2, ff_ast=64)
    emb_s = torch.randn(4, 10, 32)
    h_s = torch.tanh(emb_s * 0.7 + 0.1 * torch.roll(emb_s, 1, dims=1))
    opt_as = torch.optim.AdamW(ast_t.parameters(), lr=2e-2)
    with torch.no_grad():
        ar0, _ = v90.assistant_rollout_loss(ast_t, emb_s, h_s, rollout_steps=4)
    for _ in range(20):
        opt_as.zero_grad()
        ar, _ = v90.assistant_rollout_loss(ast_t, emb_s, h_s, rollout_steps=4)
        ar.backward()
        opt_as.step()
    with torch.no_grad():
        ar1, _ = v90.assistant_rollout_loss(ast_t, emb_s, h_s, rollout_steps=4)
    miss_ok = False
    with tempfile.TemporaryDirectory() as tds:
        try:
            run_v13_pipeline(init_t16c=Path(tds) / "missing_v12_5.t16c")
        except FileNotFoundError:
            miss_ok = True
    gate("Gate 6: 4-Step Assistant Rollout Converges & Fail-Closed Missing Checkpoint", float(ar1.item()) < float(ar0.item()) * 0.80 and miss_ok, f"loss {float(ar0.item()):.4f}->{float(ar1.item()):.4f}")

    print(f"V13_SELFTEST_PASSED: {6 - failures}/6", flush=True)
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Language-U V13 Frontier QAT Pipeline")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--mode", choices=("full", "assistant-only", "e2e-only"), default="full")
    ap.add_argument("--init-t16c", type=Path, default=DEFAULT_INIT_T16C)
    ap.add_argument("--e2e-steps", type=int, default=180)
    ap.add_argument("--vis-steps", type=int, default=0)
    ap.add_argument("--ast-steps", type=int, default=1600)
    ap.add_argument("--bhdr-steps", type=int, default=5000)
    ap.add_argument("--micro-bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-base", type=float, default=3.5e-5)
    ap.add_argument("--lr-rank", type=int, default=0)
    ap.add_argument("--ce-target", choices=("teacher_top1", "dataset"), default="teacher_top1")
    ap.add_argument("--ce-weight", type=float, default=0.08)
    ap.add_argument("--enable-bitplane-ste", action="store_true", default=False)
    args = ap.parse_args()
    if args.selftest or (not args.run and not torch.cuda.is_available()):
        return run_selftest()
    run_v13_pipeline(
        mode=args.mode,
        init_t16c=args.init_t16c,
        e2e_steps=args.e2e_steps,
        vis_steps=args.vis_steps,
        ast_steps=args.ast_steps,
        bhdr_steps=args.bhdr_steps,
        micro_bs=args.micro_bs,
        grad_accum=args.grad_accum,
        lr_base=args.lr_base,
        lr_rank=args.lr_rank,
        ce_target=args.ce_target,
        ce_weight=args.ce_weight,
        enable_bitplane_ste=args.enable_bitplane_ste,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
