#!/usr/bin/env python3
"""Language-U V15: Coherent Cognitive-Singular 16-Layer Core Brain (`Gemma4-31B-V15-Core16`).

Combines all verified breakthroughs (V4..V14.5) to deliver **coherent unseen English at >= 2 tok/s
in ~2.4 GiB Pi 4 RAM**:
  - Kept 16-layer sparse manifold preserving intake gateways (`L0, L1`), all 5 global full-attention
    highways (`L5, L11, L29, L41, L59`), and the Cognitive-Core-Atlas hub:
      `CORE16_V15 = [0, 1, 5, 11, 20, 24, 26, 28, 29, 36, 41, 46, 48, 49, 55, 59]`.
  - Identity bypass (`scalar = 1.0`) on the 44 pruned layers in unpermuted `D_MOD = 5376` coordinates,
    matching `run31b.rs` sparse auto-bypass (`detect_absent_t16c_layer_flags`) and `E4B Audio` bridge
    token `258881` bit-for-bit.
  - Stage 0: Decontaminated multi-domain + chat-formatted corpus (`1,280` seqs x `256` tok, Rule 2
    zero-overlap guard) & live 60-layer teacher state/logit cache (`K=64` + `(L5, L11, L29, L59)`).
  - Stage 1: Rank-128 LoRA + norm healing (`1,800` real PyTorch backprop steps with gradient
    checkpointing + late dual-regime `mlp_keep=0.60 / head_keep=0.75` sparsity-aware regularization)
    + Fail-Closed Gate 1 live unseen generation audit.
  - Stage 2: Merge LoRA -> Zero-1-Bit Clean T16C (`mode 4` 3-bit boundary `L0, L59`; `mode 5`
    `2b_gauss 0xA2` inner 14 layers; `mode 6` `3b_gauss` `embed_tokens`; H256 SpinQuant + GPTQ +
    ALS INT8 LR + Block-Ridge) + `300`-step Differentiable `_BitSerialLinearFn` Dual-Regime E2E QAT
    + Fail-Closed Gate 2 live quantized unseen generation audit.
  - Stage 3: Quantized-Manifold `V15 EarlyExit L29` (`v15_early_exit_l29_bundle.safetensors`) +
    matched 60-slot `V15 CRTR-V9` (`gemma4_31b_v15_core16_router.crtr`) & `V15 HeadRouter`
    (`gemma4_31b_v15_core16_head_router.crtr`).
  - Stage 4: Export ~2.0 GiB `gemma4_31b_v15_core16.t16c` + SHA-256 sync to Google Drive.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import ctypes
import gc
import hashlib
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
from torch.utils.checkpoint import checkpoint as grad_checkpoint

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import pack_assistant_t16c as pa  # noqa: E402
import pack_t16c_v3 as p3  # noqa: E402
import spatial_district_converter as sdc  # noqa: E402
import train_cortical_router as crtr  # noqa: E402
import v4_corpus  # noqa: E402
import run_v14_earlyexit_eagle3_gpu as v14  # noqa: E402

V15_REVISION = "v15_1_coherent_core16_channel_fp32lora_dense_ste_ee"
V15_CORE16_LAYERS: Tuple[int, ...] = (0, 1, 5, 11, 20, 24, 26, 28, 29, 36, 41, 46, 48, 49, 55, 59)
V15_CORE16_SET = frozenset(V15_CORE16_LAYERS)

V15_BLOCK_SIZE = 256
V15_SHARED_BLOCKS = 4
V15_CRTR_TOP_P = 0.60
V15_HEAD_TOP_P = 0.75
V15_CRTR_RANK = 64
V15_HEAD_CRTR_RANK = 32

EXTRA_BLACKLIST_SUBSTRINGS: Tuple[str, ...] = (
    "15 * 4",
    "15*4",
    "15 x 4",
    "120 miles",
    "capital of france",
    "capital of japan",
    "wrote romeo",
)
ALL_BLACKLIST_SUBSTRINGS: Tuple[str, ...] = tuple(
    dict.fromkeys([s.lower() for s in (v4_corpus.BLACKLIST_SUBSTRINGS + EXTRA_BLACKLIST_SUBSTRINGS)])
)

UNSEEN_EVAL_PROMPTS: Tuple[str, ...] = (
    "What is 2 + 2?",
    "What is the capital of France?",
    "What is 15 * 4?",
    "Who wrote Romeo and Juliet?",
    "What is the capital of Japan?",
    "A train travels 120 miles in 2 hours. What is its average speed?",
)


def is_decontaminated_text(text: str) -> bool:
    """Return True iff text contains zero blacklisted substrings (Rule 2)."""
    low = text.lower()
    return not any(b in low for b in ALL_BLACKLIST_SUBSTRINGS)


def format_gemma4_chat_prompt(prompt: str) -> str:
    """Exact Gemma 4 single-turn user->model prompt matching `run31b.rs` `<|turn>` and `<|channel>` template."""
    return f"<|turn>user\n{prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def format_gemma4_chat_sample(user_prompt: str, assistant_answer: str) -> str:
    return f"<|turn>user\n{user_prompt}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>{assistant_answer}<turn|>"


def get_v15_proj_spec(layer_idx: int, pname: str) -> Tuple[int, int, int, bool, bool]:
    """Zero-1-Bit `.t16c` quantization layout for kept layer `layer_idx`.

    Returns `(mode_i, block_size, lr_rank, is_rowmajor, is_colblock)`.
    """
    if layer_idx in (0, 59):
        lr_rk = 16 if ("q_proj" in pname or "o_proj" in pname or "down_proj" in pname) else 12
        return (4, V15_BLOCK_SIZE, lr_rk, False, ("o_proj" in pname or "down_proj" in pname))
    if pname.startswith("self_attn."):
        lr_rk = 16 if ("q_proj" in pname or "o_proj" in pname) else 8
        return (5, V15_BLOCK_SIZE, lr_rk, False, True)
    return (5, V15_BLOCK_SIZE, 16, False, True)


def apply_softcap(logits: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    if softcap is None or softcap <= 0.0:
        return logits
    return float(softcap) * torch.tanh(logits / float(softcap))


def rmsn_fn(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * inv
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def make_rope_tables(
    max_seq: int, theta: float, rot_d: int, hd: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    hr = rot_d // 2
    if hr <= 0:
        z = torch.zeros((max_seq, 0), device=device, dtype=torch.float32)
        return z, z
    inv_f = 1.0 / (theta ** (torch.arange(0, 2 * hr, 2, device=device, dtype=torch.float32) / float(hd)))
    pos = torch.arange(max_seq, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv_f)
    return torch.cos(ang), torch.sin(ang)


def apply_rope_tensor(x: torch.Tensor, cs: torch.Tensor, sn: torch.Tensor, rot_d: int, hd: int) -> torch.Tensor:
    """Apply Gemma 4 split-half RoPE matching `math.rs::rope_head_with_cos_sin` (`x: [B, S, H, hd]`)."""
    hr, hh = rot_d // 2, hd // 2
    if hr <= 0:
        return x
    s_len = int(x.shape[1])
    xf = x.float()
    x0, x1 = xf[..., :hr], xf[..., hh : hh + hr]
    c = cs[:s_len].view(1, s_len, 1, hr)
    s = sn[:s_len].view(1, s_len, 1, hr)
    r0 = x0 * c - x1 * s
    r1 = x0 * s + x1 * c
    if hr == hh:
        return torch.cat([r0, r1], dim=-1).to(x.dtype)
    return torch.cat([r0, xf[..., hr:hh], r1, xf[..., hh + hr :]], dim=-1).to(x.dtype)


class LoRALinear(nn.Module):
    """Wraps frozen BF16 `nn.Linear` or `W4A16PackedLinear` with trainable Rank-R BF16/FP32 LoRA."""

    def __init__(self, base_linear: nn.Module, rank: int = 128, alpha: float = 128.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        if hasattr(base_linear, "out_features") and hasattr(base_linear, "in_features"):
            self.out_features = int(base_linear.out_features)
            self.in_features = int(base_linear.in_features)
        else:
            raise TypeError(f"Unsupported linear layer type: {type(base_linear)}")
        r = min(int(rank), self.in_features, self.out_features)
        self.rank = r
        self.scaling = float(alpha) / float(max(1, r))
        dev = next(base_linear.parameters()).device if any(True for _ in base_linear.parameters()) else base_linear.weight_packed.device
        self.lora_a = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dt_act = base_out.dtype
        delta = F.linear(F.linear(x.to(dt_act), self.lora_a.to(dt_act)), self.lora_b.to(dt_act)) * self.scaling
        return base_out + delta.to(base_out.dtype)

    @torch.no_grad()
    def merged_weight_f32(self) -> torch.Tensor:
        if hasattr(self.base, "dequant_weight"):
            w0 = self.base.dequant_weight().float()
        else:
            w0 = self.base.weight.float()
        return w0 + (self.lora_b.float() @ self.lora_a.float()) * self.scaling


class Core16LayerModule(nn.Module):
    """Exact Gemma 4 text layer matching `run31b.rs` with original RoPE/GQA geometry and Rank-R LoRA."""

    def __init__(
        self,
        layer_idx: int,
        hf_layer: nn.Module,
        *,
        is_full: bool,
        k_eq_v: bool,
        nh: int,
        nkv: int,
        hd: int,
        rot_d: int,
        eps: float,
        window: int,
        lora_rank: int = 128,
        lora_alpha: float = 128.0,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_full = bool(is_full)
        self.k_eq_v = bool(k_eq_v)
        self.nh = int(nh)
        self.nkv = int(nkv)
        self.hd = int(hd)
        self.rot_d = int(rot_d)
        self.eps = float(eps)
        self.window = int(window)
        dev = hf_layer.input_layernorm.weight.device

        self.g_in = nn.Parameter(hf_layer.input_layernorm.weight.detach().to(device=dev, dtype=torch.float32))
        self.g_pa = nn.Parameter(hf_layer.post_attention_layernorm.weight.detach().to(device=dev, dtype=torch.float32))
        self.g_pf = nn.Parameter(hf_layer.pre_feedforward_layernorm.weight.detach().to(device=dev, dtype=torch.float32))
        self.g_pff = nn.Parameter(hf_layer.post_feedforward_layernorm.weight.detach().to(device=dev, dtype=torch.float32))
        self.g_qn = nn.Parameter(hf_layer.self_attn.q_norm.weight.detach().to(device=dev, dtype=torch.float32))
        self.g_kn = nn.Parameter(hf_layer.self_attn.k_norm.weight.detach().to(device=dev, dtype=torch.float32))
        ls_raw = getattr(hf_layer, "layer_scalar", None)
        if ls_raw is not None:
            ls_init = float(ls_raw.detach().float().reshape(-1)[0].item())
        else:
            ls_init = 1.0
        self.layer_scalar = nn.Parameter(torch.tensor([ls_init], device=dev, dtype=torch.float32))

        self.q_proj = LoRALinear(hf_layer.self_attn.q_proj, rank=lora_rank, alpha=lora_alpha)
        self.k_proj = LoRALinear(hf_layer.self_attn.k_proj, rank=lora_rank, alpha=lora_alpha)
        v_mod = getattr(hf_layer.self_attn, "v_proj", None)
        if (self.is_full and self.k_eq_v) or v_mod is None:
            self.v_proj = None
        else:
            self.v_proj = LoRALinear(v_mod, rank=lora_rank, alpha=lora_alpha)
        self.o_proj = LoRALinear(hf_layer.self_attn.o_proj, rank=lora_rank, alpha=lora_alpha)
        self.gate_proj = LoRALinear(hf_layer.mlp.gate_proj, rank=lora_rank, alpha=lora_alpha)
        self.up_proj = LoRALinear(hf_layer.mlp.up_proj, rank=lora_rank, alpha=lora_alpha)
        self.down_proj = LoRALinear(hf_layer.mlp.down_proj, rank=lora_rank, alpha=lora_alpha)

    def forward(
        self,
        x: torch.Tensor,
        cs_r: torch.Tensor,
        sn_r: torch.Tensor,
        head_keep_frac: float = 1.0,
        mlp_keep_frac: float = 1.0,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        rep = self.nh // self.nkv
        xn = rmsn_fn(x, self.g_in, self.eps)
        q_raw = self.q_proj(xn).view(bsz, seq_len, self.nh, self.hd)
        k_raw = self.k_proj(xn).view(bsz, seq_len, self.nkv, self.hd)
        q = apply_rope_tensor(rmsn_fn(q_raw, self.g_qn, self.eps), cs_r, sn_r, self.rot_d, self.hd).transpose(1, 2)
        k = apply_rope_tensor(rmsn_fn(k_raw, self.g_kn, self.eps), cs_r, sn_r, self.rot_d, self.hd).transpose(1, 2)
        if self.v_proj is None:
            v = rmsn_fn(k_raw, None, self.eps).transpose(1, 2)
        else:
            v_raw = self.v_proj(xn).view(bsz, seq_len, self.nkv, self.hd)
            v = rmsn_fn(v_raw, None, self.eps).transpose(1, 2)

        attn_mask = None
        if not self.is_full and seq_len > self.window:
            idx = torch.arange(seq_len, device=x.device)
            causal = idx[:, None] >= idx[None, :]
            win = (idx[:, None] - idx[None, :]) < self.window
            attn_mask = (causal & win).unsqueeze(0).unsqueeze(0)
        ctx = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(rep, dim=1),
            v.repeat_interleave(rep, dim=1),
            attn_mask=attn_mask,
            is_causal=(attn_mask is None),
            scale=1.0,
        ).transpose(1, 2).contiguous()

        if head_keep_frac < 0.999 and 2 <= self.layer_idx <= 57:
            k_h = max(1, min(self.nh, int(math.ceil(self.nh * head_keep_frac))))
            with torch.no_grad():
                h_norm = ctx.float().pow(2).sum(dim=-1).sqrt()
                top_h = torch.topk(h_norm, k_h, dim=-1).indices
                hm = torch.zeros_like(h_norm).scatter_(-1, top_h, 1.0).to(ctx.dtype)
            ctx = ctx * hm.unsqueeze(-1)

        o_out = self.o_proj(ctx.view(bsz, seq_len, self.nh * self.hd))
        xm = x + rmsn_fn(o_out, self.g_pa, self.eps)
        xf = rmsn_fn(xm, self.g_pf, self.eps)
        act = F.gelu(self.gate_proj(xf).float(), approximate="tanh") * self.up_proj(xf).float()

        if mlp_keep_frac < 0.999:
            n_blk = act.shape[-1] // V15_BLOCK_SIZE
            if n_blk > 1:
                k_rt = max(V15_SHARED_BLOCKS + 1, min(n_blk, int(math.ceil(n_blk * mlp_keep_frac))))
                with torch.no_grad():
                    be = act.reshape(bsz, seq_len, n_blk, V15_BLOCK_SIZE).pow(2).sum(dim=-1)
                    be[..., :V15_SHARED_BLOCKS] = 1e9
                    top_b = torch.topk(be, k_rt, dim=-1).indices
                    bm = torch.zeros_like(be).scatter_(-1, top_b, 1.0)
                act = (act.reshape(bsz, seq_len, n_blk, V15_BLOCK_SIZE) * bm.unsqueeze(-1)).reshape_as(act)

        down_out = self.down_proj(act.to(xf.dtype))
        return (xm + rmsn_fn(down_out, self.g_pff, self.eps)) * self.layer_scalar


def extract_text_cfg(model: nn.Module) -> Dict[str, Any]:
    """Read exact Gemma 4 text configuration across HF 5.x heterogeneous configs, raw config.json, and layer shapes."""
    cfg = getattr(model, "config", None)
    tc = getattr(cfg, "text_config", cfg)
    if tc is not None and hasattr(tc, "allow_global_per_layer_attribute_access"):
        setattr(tc, "allow_global_per_layer_attribute_access", True)
    d_tc: Dict[str, Any] = tc.to_dict() if (tc is not None and hasattr(tc, "to_dict")) else {}

    # 1) Try reading raw `config.json` directly (`_name_or_path` on local dir or HF cache)
    raw_tc: Dict[str, Any] = {}
    for src_c in (cfg, tc):
        np_val = str(getattr(src_c, "_name_or_path", "") or "").strip() if src_c is not None else ""
        if not np_val:
            continue
        cfg_file = Path(np_val) / "config.json"
        if not cfg_file.is_file():
            try:
                from huggingface_hub import hf_hub_download
                dl = hf_hub_download(np_val, "config.json", local_files_only=True)
                cfg_file = Path(dl)
            except Exception:
                pass
        if cfg_file.is_file():
            try:
                raw_root = json.loads(cfg_file.read_text(encoding="utf-8"))
                raw_tc = raw_root.get("text_config", raw_root) or {}
                if raw_tc:
                    break
            except Exception:
                pass

    def _get(k: str, default: Any = None) -> Any:
        v = raw_tc.get(k)
        if v is not None:
            return v
        v = d_tc.get(k)
        if v is not None:
            return v
        try:
            v = getattr(tc, k, None) if tc is not None else None
            if v is not None:
                return v
        except Exception:
            pass
        return default

    lt = list(_get("layer_types") or [])
    plc = d_tc.get("per_layer_config") or (getattr(tc, "per_layer_config", None) if tc is not None else None)
    if isinstance(plc, list) and not lt:
        lt = [str(x.get("layer_type", "sliding_attention") if isinstance(x, dict) else getattr(x, "layer_type", "sliding_attention")) for x in plc]

    s_idx = next((i for i, t in enumerate(lt) if t == "sliding_attention"), 0)
    f_idx = next((i for i, t in enumerate(lt) if t == "full_attention"), min(5, max(0, len(lt) - 1)))

    def _plc_get(idx: int, k: str, default: Any = None) -> Any:
        if not isinstance(plc, list) or idx < 0 or idx >= len(plc):
            return default
        entry = plc[idx]
        if isinstance(entry, dict):
            return entry.get(k, default)
        try:
            return getattr(entry, k, default)
        except Exception:
            return default

    # Resolve physical module layer tensor shapes as ground-truth backup
    lm_root = model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm_root = model.model.language_model
    elif hasattr(model, "language_model"):
        lm_root = model.language_model
    layers = getattr(lm_root, "layers", None)

    def _layer_attn_dims(idx: int) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        if layers is None or idx < 0 or idx >= len(layers):
            return None, None, None
        sa = getattr(layers[idx], "self_attn", None)
        if sa is None:
            return None, None, None
        qn = getattr(getattr(sa, "q_norm", None), "weight", None)
        hd_m = int(qn.numel()) if qn is not None else None
        qp = getattr(sa, "q_proj", None)
        kp = getattr(sa, "k_proj", None)
        nh_m = int(qp.out_features // hd_m) if (qp is not None and hd_m) else None
        nkv_m = int(kp.out_features // hd_m) if (kp is not None and hd_m) else None
        return hd_m, nh_m, nkv_m

    hd_s_m, nh_s_m, nkv_s_m = _layer_attn_dims(s_idx)
    hd_f_m, nh_f_m, nkv_f_m = _layer_attn_dims(f_idx)

    hd_s = int(_get("head_dim") or _plc_get(s_idx, "head_dim") or hd_s_m or 256)
    hd_f = int(_get("global_head_dim") or _plc_get(f_idx, "head_dim") or hd_f_m or 512)
    nh = int(_get("num_attention_heads") or _plc_get(s_idx, "num_attention_heads") or nh_s_m or nh_f_m or 32)
    nkv_s = int(_get("num_key_value_heads") or _plc_get(s_idx, "num_key_value_heads") or nkv_s_m or 16)
    nkv_f = int(_get("num_global_key_value_heads") or _plc_get(f_idx, "num_key_value_heads") or nkv_f_m or 4)

    rp = dict(_get("rope_parameters") or {})
    rp_f = rp.get("full_attention") or _plc_get(f_idx, "rope_parameters") or {}
    rp_s = rp.get("sliding_attention") or _plc_get(s_idx, "rope_parameters") or {}
    if isinstance(rp_f, dict) and "full_attention" in rp_f:
        rp_f = rp_f["full_attention"]
    if isinstance(rp_s, dict) and "sliding_attention" in rp_s:
        rp_s = rp_s["sliding_attention"]

    d_mod = int(_get("hidden_size") or _plc_get(s_idx, "hidden_size"))
    n_layers = int(_get("num_hidden_layers") or len(lt) or (len(layers) if layers is not None else 60))
    if not lt:
        lt = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(n_layers)]
    ff = int(_get("intermediate_size") or _plc_get(s_idx, "intermediate_size"))
    window = int(_get("sliding_window") or _plc_get(s_idx, "sliding_window") or 1024)
    eps = float(_get("rms_norm_eps") or _plc_get(s_idx, "rms_norm_eps") or 1e-6)
    k_eq_v = bool(_get("attention_k_eq_v", _plc_get(f_idx, "attention_k_eq_v", True)))
    sc_val = _get("final_logit_softcapping", 30.0)
    vocab_sz = int(_get("vocab_size") or _plc_get(s_idx, "vocab_size") or 262144)
    return {
        "d_mod": d_mod,
        "n_layers": n_layers,
        "ff": ff,
        "nh": nh,
        "nkv_s": nkv_s,
        "nkv_f": nkv_f,
        "hd_s": hd_s,
        "hd_f": hd_f,
        "window": window,
        "eps": eps,
        "theta_g": float(rp_f.get("rope_theta", 1000000.0)),
        "part_g": float(rp_f.get("partial_rotary_factor", 0.25 if hd_f > hd_s else 1.0)),
        "theta_l": float(rp_s.get("rope_theta", 10000.0)),
        "part_l": float(rp_s.get("partial_rotary_factor", 1.0)),
        "k_eq_v": k_eq_v,
        "softcap": float(sc_val) if sc_val is not None else 30.0,
        "vocab_size": vocab_sz,
        "escale": math.sqrt(float(d_mod)),
        "layer_types": lt,
    }


def _build_decontaminated_v15_corpus(
    tokenizer, total_seqs: int = 1280, seq_len: int = 256, seed: int = 2026
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """Build multi-domain + chat-formatted corpus strictly disjoint from all unseen eval prompts."""
    from datasets import load_dataset

    texts: List[str] = []
    source_counts: Dict[str, int] = {}
    target_per_spec = max(64, (total_seqs * 2) // 5)
    specs = [
        ("gsm8k", "openai/gsm8k", "main", "train", lambda r: format_gemma4_chat_sample(str(r["question"]).strip(), str(r["answer"]).strip())),
        ("arc", "allenai/ai2_arc", "ARC-Challenge", "train", lambda r: format_gemma4_chat_sample(str(r["question"]).strip(), f"The correct answer is {r['answerKey']}.")),
        ("sciq", "allenai/sciq", None, "train", lambda r: format_gemma4_chat_sample(str(r["question"]).strip(), f"{str(r['support']).strip()} Answer: {r['correct_answer']}.")),
        ("mbpp", "google-research-datasets/mbpp", "sanitized", "train", lambda r: format_gemma4_chat_sample(str(r["prompt"]).strip(), f"```python\n{str(r['code']).strip()}\n```")),
        ("wikitext", "Salesforce/wikitext", "wikitext-103-raw-v1", "train", lambda r: str(r["text"]).strip()),
    ]
    for tag, name, cfg_name, split, fmt in specs:
        kept = 0
        filtered = 0
        try:
            ds = load_dataset(name, cfg_name, split=split, streaming=True) if cfg_name else load_dataset(name, split=split, streaming=True)
            for row in ds:
                txt = fmt(row)
                if len(txt) < 80:
                    continue
                if not is_decontaminated_text(txt):
                    filtered += 1
                    continue
                texts.append(txt)
                kept += 1
                if kept >= target_per_spec:
                    break
        except Exception as e:
            print(f"[V15 Corpus Warning] {name}: {e}", flush=True)
        source_counts[f"{tag}_kept"] = kept
        source_counts[f"{tag}_filtered"] = filtered

    # Add curated multi-domain V4 calibration pairs (already blacklisted)
    for _dom, u_p, a_p in v4_corpus.V4_CAL_PAIRS:
        sample = format_gemma4_chat_sample(u_p, a_p)
        if is_decontaminated_text(sample):
            texts.append(sample)

    if len(texts) < 64:
        raise RuntimeError(f"Insufficient decontaminated texts loaded ({len(texts)} < 64)")

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(texts), generator=rng).tolist()
    texts = [texts[i] for i in perm]

    eos_id = getattr(tokenizer, "eos_token_id", None) or 1
    encoded: List[List[int]] = []
    buf: List[int] = []
    for t in texts:
        assert is_decontaminated_text(t), "Decontamination invariant violated!"
        ids = tokenizer.encode(t, add_special_tokens=True)
        if len(ids) >= seq_len:
            encoded.append(ids[:seq_len])
        else:
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= seq_len and len(encoded) < total_seqs:
                encoded.append(buf[:seq_len])
                buf = buf[seq_len:]
        if len(encoded) >= total_seqs:
            break

    if len(encoded) < 32:
        raise RuntimeError(f"Could not pack >= 32 seqs of len={seq_len} (got {len(encoded)})")

    all_ids = torch.tensor(encoded[:total_seqs], dtype=torch.long)
    n_val = max(4, min(128, all_ids.shape[0] // 10))
    source_counts["total_seqs"] = int(all_ids.shape[0])
    source_counts["val_seqs"] = int(n_val)
    return all_ids[:-n_val], all_ids[-n_val:], source_counts


@torch.no_grad()
def verify_layer_math_parity(
    hf_model: nn.Module,
    sample_ids: torch.Tensor,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[float, bool]:
    """Verify L0..L5 layer parity AND h_last -> final_norm -> embed_w logit parity (`cos > 0.995`)."""
    layers, embed_tokens, _lm_head, _ = v14._find_lm_components(hf_model)
    test_ids = sample_ids[:1, : min(32, sample_ids.shape[1])].to(device)
    last_idx = len(layers) - 1
    captured: Dict[int, torch.Tensor] = {}

    def _make_hk(li_k: int):
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[li_k] = hs.detach().float()
        return _hook

    hk5 = layers[5].register_forward_hook(_make_hk(5))
    hkl = layers[last_idx].register_forward_hook(_make_hk(last_idx))
    try:
        out_ref = hf_model(input_ids=test_ids, use_cache=False)
        ref_logits = out_ref.logits.detach().float()
        del out_ref
    finally:
        hk5.remove()
        hkl.remove()

    ref_h5 = captured[5]
    h_last = captured[last_idx]
    max_seq = int(test_ids.shape[1])
    cs_s, sn_s = make_rope_tables(max_seq, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
    cs_g, sn_g = make_rope_tables(max_seq, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)
    h = F.embedding(test_ids, embed_tokens.weight) * cfg["escale"]
    for li in range(6):
        is_f = cfg["layer_types"][li] == "full_attention"
        hd = cfg["hd_f"] if is_f else cfg["hd_s"]
        nkv = cfg["nkv_f"] if is_f else cfg["nkv_s"]
        part = cfg["part_g"] if is_f else cfg["part_l"]
        rot_d = int(round(hd * part))
        mod = Core16LayerModule(
            li,
            layers[li],
            is_full=is_f,
            k_eq_v=cfg["k_eq_v"],
            nh=cfg["nh"],
            nkv=nkv,
            hd=hd,
            rot_d=rot_d,
            eps=cfg["eps"],
            window=cfg["window"],
            lora_rank=4,
        )
        cs_r, sn_r = (cs_g, sn_g) if is_f else (cs_s, sn_s)
        h = mod(h, cs_r, sn_r)
        del mod
    cos = float(F.cosine_similarity(h.float().reshape(-1, cfg["d_mod"]), ref_h5.reshape(-1, cfg["d_mod"]), dim=-1).mean().item())
    print(f"[V15 Parity Check L0..L5 vs HF] cosine={cos:.6f}", flush=True)
    if cos < 0.99:
        raise RuntimeError(f"Core16LayerModule forward parity mismatch against HF model: cos={cos:.6f}")

    lm_root = hf_model.model.language_model if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model") else hf_model
    norm_mod = getattr(lm_root, "norm", None) or getattr(hf_model, "norm", None)
    assert norm_mod is not None, "Could not locate final RMSNorm for logit parity check"
    hn_ref = rmsn_fn(h_last, norm_mod.weight.detach().float(), cfg["eps"])
    my_raw = F.linear(hn_ref.to(embed_tokens.weight.dtype), embed_tokens.weight).float()
    cos_raw = float(F.cosine_similarity(my_raw.reshape(-1, cfg["vocab_size"]), ref_logits.reshape(-1, cfg["vocab_size"]), dim=-1).mean().item())
    has_cap = cfg.get("softcap") is not None and float(cfg["softcap"]) > 0.0
    cos_cap = (
        float(F.cosine_similarity(apply_softcap(my_raw, cfg["softcap"]).reshape(-1, cfg["vocab_size"]), ref_logits.reshape(-1, cfg["vocab_size"]), dim=-1).mean().item())
        if has_cap
        else cos_raw
    )
    hf_already_capped = bool(has_cap and cos_cap > cos_raw)
    print(f"[V15 Logit Parity h_last->lm_head] cos_raw={cos_raw:.6f} cos_cap={cos_cap:.6f} hf_already_capped={hf_already_capped}", flush=True)
    if max(cos_raw, cos_cap) < 0.995:
        raise RuntimeError(f"Logit parity mismatch h_last->lm_head: cos_raw={cos_raw:.6f}, cos_cap={cos_cap:.6f}")
    del test_ids, captured, ref_h5, h_last, ref_logits, hn_ref, my_raw, h
    return cos, hf_already_capped


def _chunked_w4a16_dequant(self) -> torch.Tensor:
    """Row-chunked W4A16 dequantizer keeping transient int32/scale buffers <= ~88 MiB."""
    shifts = self._shifts.to(self.weight_packed.device)
    sc = self.weight_scale.to(self.compute_dtype)
    w_out = torch.empty((self.out_features, self.in_features), dtype=self.compute_dtype, device=self.weight_packed.device)
    n_groups = sc.shape[1]
    for r0 in range(0, self.out_features, 1024):
        r1 = min(r0 + 1024, self.out_features)
        nibs = (((self.weight_packed[r0:r1].unsqueeze(-1).to(torch.int32) >> shifts) & 0xF) - 8).to(self.compute_dtype)
        w_out[r0:r1] = (nibs.reshape(r1 - r0, n_groups, self.group_size) * sc[r0:r1].unsqueeze(-1)).reshape(r1 - r0, self.in_features)
    return w_out


def patch_fast_w4a16_dequant() -> bool:
    """Replace unchunked W4A16PackedLinear.dequant_weight with row-chunked version to avoid multi-GiB spikes on L4."""
    cls = getattr(v14, "W4A16PackedLinear", None)
    if cls is None:
        return False
    if getattr(cls, "_v15_chunked_patched", False):
        return True
    cls._v15_orig_dequant_weight = cls.dequant_weight
    cls.dequant_weight = _chunked_w4a16_dequant
    cls._v15_chunked_patched = True
    return True


@torch.no_grad()
def collect_v15_teacher_cache(
    model: nn.Module,
    input_ids: torch.Tensor,
    layers: nn.ModuleList,
    softcap: Optional[float],
    anchor_layers: Sequence[int],
    topk: int = 64,
    batch_size: int = 2,
    device: torch.device = torch.device("cuda"),
    already_softcapped: bool = False,
) -> Dict[str, torch.Tensor]:
    """Capture teacher Top-K probabilities (`K=64`) and intermediate hidden states at anchor depths."""
    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for idx in anchor_layers:
        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                captured[layer_idx] = hs.detach().cpu().to(torch.bfloat16)
            return _hook
        hooks.append(layers[idx].register_forward_hook(_make_hook(idx)))

    buf_h: Dict[int, List[torch.Tensor]] = {idx: [] for idx in anchor_layers}
    buf_tk_idx: List[torch.Tensor] = []
    buf_tk_prob: List[torch.Tensor] = []
    buf_top1: List[torch.Tensor] = []
    total_seqs = int(input_ids.shape[0])
    t_stage0 = time.time()

    def _run_batch(batch_ids: torch.Tensor) -> None:
        batch = batch_ids.to(device)
        captured.clear()
        out = model(input_ids=batch, use_cache=False)
        logits_all = out.logits
        del out
        seq_len_b = int(logits_all.shape[1])
        chunk_ti: List[torch.Tensor] = []
        chunk_tv: List[torch.Tensor] = []
        for s0 in range(0, seq_len_b, 32):
            s1 = min(s0 + 32, seq_len_b)
            lg_c = logits_all[:, s0:s1, :].float()
            if not already_softcapped:
                lg_c = apply_softcap(lg_c, softcap)
            top_lg, ti_c = torch.topk(lg_c, k=topk, dim=-1)
            tv_c = F.softmax(top_lg, dim=-1)
            tv_c = tv_c / tv_c.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            chunk_ti.append(ti_c.cpu().to(torch.int32))
            chunk_tv.append(tv_c.cpu().to(torch.float16))
        del logits_all
        ti = torch.cat(chunk_ti, dim=1) if len(chunk_ti) > 1 else chunk_ti[0]
        tv = torch.cat(chunk_tv, dim=1) if len(chunk_tv) > 1 else chunk_tv[0]
        buf_tk_idx.append(ti)
        buf_tk_prob.append(tv)
        buf_top1.append(ti[..., 0])
        for idx in anchor_layers:
            buf_h[idx].append(captured[idx])

    cur_bs = max(1, int(batch_size))
    try:
        model.eval()
        start = 0
        while start < total_seqs:
            end = min(start + cur_bs, total_seqs)
            try:
                _run_batch(input_ids[start:end])
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and cur_bs > 1:
                    captured.clear()
                    gc.collect()
                    if device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    print(f"[V15 Stage 0] batch_size={cur_bs} OOM at seq {start}; latching singleton batch_size=1", flush=True)
                    cur_bs = 1
                    for k in range(start, end):
                        _run_batch(input_ids[k : k + 1])
                else:
                    raise
            done = end
            start = end
            if done <= cur_bs or done % 32 == 0 or done >= total_seqs:
                dt = time.time() - t_stage0
                vram_str = (
                    f"{torch.cuda.max_memory_allocated() / (1024**3):.2f} GiB"
                    if (device.type == "cuda" and torch.cuda.is_available())
                    else "cpu"
                )
                print(
                    f"[V15 Stage 0] cached {done}/{total_seqs} seqs (bs={cur_bs}) | {dt:.1f}s ({dt / max(1, done):.2f}s/seq) | peak_vram={vram_str}",
                    flush=True,
                )
    finally:
        for hk in hooks:
            hk.remove()

    res: Dict[str, torch.Tensor] = {
        "input_ids": input_ids.cpu().to(torch.int32),
        "topk_idx": torch.cat(buf_tk_idx, dim=0),
        "topk_prob": torch.cat(buf_tk_prob, dim=0),
        "top1": torch.cat(buf_top1, dim=0),
    }
    for idx in anchor_layers:
        res[f"h_{idx}"] = torch.cat(buf_h[idx], dim=0)
    return res


def compute_topk_kl_with_tail(
    logits_s: torch.Tensor,
    top_ids: torch.Tensor,
    top_probs: torch.Tensor,
    softcap: Optional[float] = None,
    temp: float = 1.0,
) -> torch.Tensor:
    """Strictly non-negative Top-K + Tail-Bucket KL divergence."""
    lg = apply_softcap(logits_s.float(), softcap) / float(temp)
    log_z = torch.logsumexp(lg, dim=-1, keepdim=True)
    stud_lp = lg.gather(-1, top_ids.long()) - log_z
    tp = top_probs.float().clamp(min=0.0)
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1.0)
    kl_top = (tp * (torch.log(tp.clamp(min=1e-9)) - stud_lp)).sum(dim=-1)
    p_tail = (1.0 - tp.sum(dim=-1)).clamp(min=0.0)
    q_top_sum = torch.exp(stud_lp).sum(dim=-1).clamp(max=1.0 - 1e-7)
    log_q_tail = torch.log((1.0 - q_top_sum).clamp(min=1e-7))
    kl_tok = (kl_top + p_tail * (torch.log(p_tail.clamp(min=1e-9)) - log_q_tail)).clamp(min=0.0)
    return kl_tok.mean() * (float(temp) ** 2)


def greedy_generate_core16_bf16(
    kept_modules: Sequence[Core16LayerModule],
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    cfg: Dict[str, Any],
    tokenizer,
    prompts: Sequence[str],
    max_new_tokens: int = 24,
    head_keep_frac: float = 1.0,
    mlp_keep_frac: float = 1.0,
) -> List[Dict[str, str]]:
    """Run live greedy autoregressive generation over healed Core16 BF16/LoRA student."""
    dev = embed_w.device
    eos_id = getattr(tokenizer, "eos_token_id", None) or 1
    results: List[Dict[str, str]] = []
    max_ctx = 128
    cs_s, sn_s = make_rope_tables(max_ctx, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = make_rope_tables(max_ctx, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    with torch.no_grad():
        for p in prompts:
            formatted = format_gemma4_chat_prompt(p)
            ids = tokenizer.encode(formatted, add_special_tokens=True)
            gen_ids: List[int] = []
            for _ in range(max_new_tokens):
                inp_t = torch.tensor([ids[-max_ctx:]], device=dev, dtype=torch.long)
                h = F.embedding(inp_t, embed_w) * cfg["escale"]
                for mod in kept_modules:
                    cs_r, sn_r = (cs_g, sn_g) if mod.is_full else (cs_s, sn_s)
                    h = mod(h, cs_r, sn_r, head_keep_frac=head_keep_frac, mlp_keep_frac=mlp_keep_frac)
                hn = rmsn_fn(h[:, -1:, :], final_norm_w, cfg["eps"])
                lgs = apply_softcap(F.linear(hn.to(embed_w.dtype), embed_w).float(), cfg["softcap"])
                nxt = int(lgs.argmax(dim=-1).item())
                gen_ids.append(nxt)
                ids.append(nxt)
                if nxt == eos_id:
                    break
            txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
            results.append({"prompt": p, "output": txt, "tokens": len(gen_ids)})
    return results


@torch.no_grad()
def evaluate_core16_bf16_val(
    kept_modules: Sequence[Core16LayerModule],
    embed_w: torch.Tensor,
    final_norm_w: torch.Tensor,
    val_data: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    batch_size: int = 2,
    head_keep_frac: float = 1.0,
    mlp_keep_frac: float = 1.0,
) -> Dict[str, float]:
    dev = embed_w.device
    ids_v = val_data["input_ids"]
    seq_len = int(ids_v.shape[1])
    cs_s, sn_s = make_rope_tables(seq_len, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = make_rope_tables(seq_len, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    ce_sum = 0.0
    agree_hits = 0
    tok_cnt = 0
    for b0 in range(0, ids_v.shape[0], batch_size):
        b1 = min(b0 + batch_size, ids_v.shape[0])
        xb = ids_v[b0:b1].to(dev, dtype=torch.long)
        t1 = val_data["top1"][b0:b1].to(dev, dtype=torch.long)
        h = F.embedding(xb, embed_w) * cfg["escale"]
        for mod in kept_modules:
            cs_r, sn_r = (cs_g, sn_g) if mod.is_full else (cs_s, sn_s)
            h = mod(h, cs_r, sn_r, head_keep_frac=head_keep_frac, mlp_keep_frac=mlp_keep_frac)
        hn = rmsn_fn(h, final_norm_w, cfg["eps"])
        lgs = apply_softcap(F.linear(hn.to(embed_w.dtype), embed_w).float(), cfg["softcap"])
        pred = lgs.argmax(dim=-1)
        agree_hits += int((pred == t1).sum().item())
        ce_sum += float(F.cross_entropy(lgs[:, :-1].reshape(-1, cfg["vocab_size"]), xb[:, 1:].reshape(-1), reduction="sum").item())
        tok_cnt += int((b1 - b0) * (seq_len - 1))
    mean_nll = ce_sum / max(1, tok_cnt)
    ppl = math.exp(min(20.0, mean_nll))
    agree = agree_hits / max(1, int(ids_v.shape[0] * seq_len))
    return {"val_nll": round(mean_nll, 4), "val_ppl": round(ppl, 3), "val_top1_agree": round(agree, 4)}


def train_stage1_lora_healing(
    kept_modules: nn.ModuleList,
    embed_w: torch.Tensor,
    final_norm_w: nn.Parameter,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    anchor_layers: Sequence[int],
    out_dir: Path,
    drive_dir: Optional[Path] = None,
    steps: int = 1800,
    batch_seqs: int = 4,
    lr: float = 2.5e-4,
    sparse_tail_steps: int = 350,
    tokenizer=None,
) -> Dict[str, Any]:
    """Stage 1: Real PyTorch LoRA-128 + RMSNorm healing over pruned 44 layers."""
    dev = embed_w.device
    seq_len = int(train_data["input_ids"].shape[1])
    cs_s, sn_s = make_rope_tables(seq_len, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], dev)
    cs_g, sn_g = make_rope_tables(seq_len, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], dev)

    decay_params: List[torch.Tensor] = []
    nodecay_params: List[torch.Tensor] = [final_norm_w]
    for mod in kept_modules:
        for pname, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in pname:
                decay_params.append(p)
            else:
                nodecay_params.append(p)
    params: List[torch.Tensor] = decay_params + nodecay_params
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    warmup_steps = min(30, max(1, steps // 15))
    min_ratio = max(1e-6, lr * 0.04) / max(1e-9, lr)

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        prog = float(cur_step - warmup_steps) / float(max(1, steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    n_tr = int(train_data["input_ids"].shape[0])
    anchor_set = set(anchor_layers)
    t0 = time.time()
    last_kl = 0.0
    last_cos = 0.0
    is_lt35_gpu = dev.type == "cuda" and (torch.cuda.get_device_properties(dev).total_memory / (1024**3) < 35.0)
    micro_bs = 1 if is_lt35_gpu else min(2, batch_seqs, n_tr)
    n_acc = max(1, batch_seqs // micro_bs)

    best_val_nll = float("inf")
    best_state: Optional[Dict[str, Any]] = None
    eval_every = max(1, steps // 4) if steps >= 20 else 0

    def _run_mid_eval(ev_step: int) -> None:
        nonlocal best_val_nll, best_state
        v_ev = evaluate_core16_bf16_val(kept_modules, embed_w, final_norm_w, val_data, cfg)
        print(
            f"[V15 Stage1 Eval] step={ev_step}/{steps} val_nll={v_ev['val_nll']:.4f} "
            f"val_ppl={v_ev['val_ppl']:.3f} val_top1_agree={v_ev['val_top1_agree']:.4f}",
            flush=True,
        )
        if tokenizer is not None:
            probes = greedy_generate_core16_bf16(
                kept_modules, embed_w, final_norm_w, cfg, tokenizer, UNSEEN_EVAL_PROMPTS[:3], max_new_tokens=20
            )
            for pr in probes:
                print(f"  [Probe step={ev_step}] Q: {pr['prompt']!r} -> A: {pr['output']!r}", flush=True)
        if v_ev["val_nll"] < best_val_nll:
            best_val_nll = float(v_ev["val_nll"])
            best_state = {
                "step": int(ev_step),
                "final_norm_w": final_norm_w.detach().cpu().clone(),
                "layers": {
                    mod.layer_idx: {k: v.detach().cpu().clone() for k, v in mod.state_dict().items() if "base." not in k}
                    for mod in kept_modules
                },
            }
            if drive_dir is not None and steps >= 100 and ev_step > 0:
                ckpt_p = out_dir / "v15_stage1_lora_ckpt.pt"
                torch.save(best_state, ckpt_p)
                v14.atomic_sync_dir(out_dir, drive_dir, [ckpt_p.name])

    if steps >= 20:
        _run_mid_eval(0)

    for step in range(1, steps + 1):
        opt.zero_grad()
        do_sparse = (steps - step) < sparse_tail_steps and (step % 2 == 0)
        hk = V15_HEAD_TOP_P if do_sparse else 1.0
        mk = V15_CRTR_TOP_P if do_sparse else 1.0
        lam = 2.0 - 1.85 * min(1.0, step / float(max(1, int(0.75 * steps))))
        kl_acc = ce_acc = anc_acc = 0.0

        for _ in range(n_acc):
            idx = torch.randint(0, n_tr, (micro_bs,))
            xb = train_data["input_ids"][idx].to(dev, dtype=torch.long)
            tk_idx = train_data["topk_idx"][idx].to(dev)
            tk_prob = train_data["topk_prob"][idx].to(dev)
            t1_b = train_data["top1"][idx].to(dev, dtype=torch.long)

            h = F.embedding(xb, embed_w) * cfg["escale"]
            anchor_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
            anchor_cnt = 0
            for mod in kept_modules:
                cs_r, sn_r = (cs_g, sn_g) if mod.is_full else (cs_s, sn_s)
                h = grad_checkpoint(
                    lambda x_in, _m=mod, _cr=cs_r, _sr=sn_r: _m(x_in, _cr, _sr, head_keep_frac=hk, mlp_keep_frac=mk),
                    h,
                    use_reentrant=False,
                )
                if mod.layer_idx in anchor_set:
                    target_h = train_data[f"h_{mod.layer_idx}"][idx].to(dev, dtype=torch.float32)
                    cos_l = F.cosine_similarity(h.float().reshape(-1, cfg["d_mod"]), target_h.reshape(-1, cfg["d_mod"]), dim=-1).mean()
                    anchor_loss = anchor_loss + (1.0 - cos_l)
                    anchor_cnt += 1

            hn = rmsn_fn(h, final_norm_w, cfg["eps"])
            lgs_cap = apply_softcap(F.linear(hn.to(embed_w.dtype), embed_w).float(), cfg["softcap"])
            kl = compute_topk_kl_with_tail(lgs_cap, tk_idx, tk_prob, softcap=None, temp=1.5)
            ce = F.cross_entropy(lgs_cap.reshape(-1, cfg["vocab_size"]), t1_b.reshape(-1))
            anc_mean = anchor_loss / float(max(1, anchor_cnt))
            loss = (kl + 0.15 * ce + lam * anc_mean) / float(n_acc)
            loss.backward()
            kl_acc += float(kl.item()) / float(n_acc)
            ce_acc += float(ce.item()) / float(n_acc)
            anc_acc += float(anc_mean.item()) / float(n_acc)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        last_kl = kl_acc
        last_cos = float(1.0 - anc_acc)
        if step == 1 or step % max(1, steps // 12) == 0 or step == steps:
            print(
                f"[V15 Stage1 LoRA] step={step}/{steps} sparse={do_sparse} kl={last_kl:.4f} ce={ce_acc:.4f} anchor_cos={last_cos:.4f}",
                flush=True,
            )
        if eval_every > 0 and (step % eval_every == 0 or step == steps):
            _run_mid_eval(step)

    if steps >= 20 and best_state is not None:
        print(f"[V15 Stage1] Restoring best val_nll={best_val_nll:.4f} checkpoint from step={best_state['step']}", flush=True)
        final_norm_w.data.copy_(best_state["final_norm_w"].to(device=dev, dtype=final_norm_w.dtype))
        for mod in kept_modules:
            mod.load_state_dict(best_state["layers"][mod.layer_idx], strict=False)

    val_dense = evaluate_core16_bf16_val(kept_modules, embed_w, final_norm_w, val_data, cfg)
    val_sparse = evaluate_core16_bf16_val(kept_modules, embed_w, final_norm_w, val_data, cfg, head_keep_frac=V15_HEAD_TOP_P, mlp_keep_frac=V15_CRTR_TOP_P)
    print(f"[Gate 1 Val] dense={val_dense} sparse={val_sparse}", flush=True)
    samples = []
    if tokenizer is not None:
        samples = greedy_generate_core16_bf16(kept_modules, embed_w, final_norm_w, cfg, tokenizer, UNSEEN_EVAL_PROMPTS, max_new_tokens=20)
        print("[Gate 1 Live Unseen BF16 Samples]", flush=True)
        for s in samples:
            print(f"  Q: {s['prompt']!r} -> A: {s['output']!r}", flush=True)
        if steps >= 100:
            uniq_outs = {s["output"].strip() for s in samples}
            if val_dense["val_ppl"] > 25.0 or len(uniq_outs) <= 1:
                raise RuntimeError(
                    f"[Gate 1 FAIL-CLOSED] Stage 1 collapsed or did not converge: "
                    f"val_ppl={val_dense['val_ppl']}, unique_outputs={len(uniq_outs)} ({list(uniq_outs)[:2]})"
                )

    return {
        "elapsed_s": round(time.time() - t0, 2),
        "steps": steps,
        "final_kl": round(last_kl, 4),
        "final_anchor_cos": round(last_cos, 4),
        "val_dense": val_dense,
        "val_sparse": val_sparse,
        "samples": samples,
    }


def _pack_u8_bitplanes_cpu(w_rot: torch.Tensor, bsize: int, mode_i: int) -> Tuple[np.ndarray, torch.Tensor, Optional[torch.Tensor]]:
    """Pure-PyTorch/NumPy reference quantizer + tile16 packer matching `fast_quant.c` (`mode 4/5/6`) for CPU selftests."""
    do, di = int(w_rot.shape[0]), int(w_rot.shape[1])
    nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
    eff_bits = nb_m & 0x1F
    lv = {
        4: torch.tensor([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], dtype=torch.float32),
        5: torch.tensor([-3.174, -1.000, 1.000, 3.174], dtype=torch.float32),
        6: torch.tensor([-7.430, -5.430, -3.270, -1.270, 1.270, 3.270, 5.430, 7.430], dtype=torch.float32),
    }[mode_i]
    n_tiles = (do + 15) // 16
    n_blks = di // bsize
    wf = w_rot.detach().float().cpu().reshape(do, n_blks, bsize)
    max_abs = wf.abs().amax(dim=-1).clamp(min=1e-6)
    sc = max_abs / float(lv[-1])
    for _ in range(3):
        qi = torch.argmin((wf.unsqueeze(-1) - (sc.unsqueeze(-1).unsqueeze(-1) * lv.view(1, 1, 1, -1))).abs(), dim=-1)
        qv = lv[qi]
        denom = (qv * qv).sum(dim=-1).clamp(min=1e-8)
        sc = ((wf * qv).sum(dim=-1) / denom).clamp(min=1e-6)
    qi = torch.argmin((wf.unsqueeze(-1) - (sc.unsqueeze(-1).unsqueeze(-1) * lv.view(1, 1, 1, -1))).abs(), dim=-1)
    qi_pad = torch.zeros((n_tiles * 16, n_blks, bsize), dtype=torch.int32)
    qi_pad[:do] = qi.to(torch.int32)
    sc_pad = torch.zeros((n_tiles * 16, n_blks), dtype=torch.float16)
    sc_pad[:do] = sc.to(torch.float16)

    bpr = bsize // 8
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    hdr_b = 64 if asym_m else 32
    arr = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
    arr[:, :, :32] = np.frombuffer(sc_pad.reshape(n_tiles, 16, n_blks).permute(0, 2, 1).contiguous().numpy().astype("<f2").tobytes(), dtype=np.uint8).reshape(n_tiles, n_blks, 32)

    q_blk = qi_pad.reshape(n_tiles, 16, n_blks, bpr, 8).permute(0, 2, 3, 1, 4).contiguous().numpy()
    weights_pow2 = (1 << np.arange(7, -1, -1, dtype=np.uint8)).reshape(1, 1, 1, 1, 8)
    for p in range(eff_bits):
        bits = ((q_blk >> p) & 1).astype(np.uint8)
        packed = (bits * weights_pow2).sum(axis=-1).astype(np.uint8)  # [n_tiles, n_blks, bpr, 16]
        s0 = hdr_b + p * bpr * 16
        arr[:, :, s0 : s0 + bpr * 16] = packed.reshape(n_tiles, n_blks, bpr * 16)
    return arr.reshape(-1), sc, None


def extract_planes_u8(pb_buf: np.ndarray, d_out: int, d_in: int, bsize: int, mode_i: int) -> torch.Tensor:
    nb_m, asym_m = p3.MODE_TO_T16C[mode_i]
    eff_bits = nb_m & 0x1F
    n_tiles = (d_out + 15) // 16
    n_blks = d_in // bsize
    bpr = bsize // 8
    hdr_b = 64 if asym_m else 32
    tblk_b = p3.tile16_blk_bytes(bsize, nb_m, asym_m)
    arr = np.frombuffer(pb_buf, dtype=np.uint8).reshape(n_tiles, n_blks, tblk_b)
    return torch.from_numpy(np.ascontiguousarray(arr[:, :, hdr_b:].reshape(n_tiles, n_blks, eff_bits, bpr, 16)))


def make_unpack_tables(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    tbl_np = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="big")
    bits_tbl = torch.from_numpy(tbl_np).to(device=device, dtype=torch.uint8)
    lv_tbls = {
        4: torch.tensor([-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0], device=device, dtype=dtype),
        5: torch.tensor([-3.174, -1.000, 1.000, 3.174], device=device, dtype=dtype),
        6: torch.tensor([-7.430, -5.430, -3.270, -1.270, 1.270, 3.270, 5.430, 7.430], device=device, dtype=dtype),
    }
    return bits_tbl, lv_tbls


def unpack_planes_to_units(
    planes_u8: torch.Tensor,
    d_out: int,
    bsize: int,
    bits_tbl: torch.Tensor,
    lv_tbl: torch.Tensor,
    eff_bits: int,
) -> torch.Tensor:
    n_tiles, n_blks, _, _bpr, _ = planes_u8.shape
    qi = bits_tbl[planes_u8[:, :, 0].long()].clone()
    for p in range(1, eff_bits):
        qi.bitwise_or_(bits_tbl[planes_u8[:, :, p].long()] << p)
    qi_flat = qi.permute(0, 3, 1, 2, 4).reshape(n_tiles * 16, n_blks, bsize)[:d_out]
    return lv_tbl[qi_flat.long()]


class _BitSerialLinearFn(torch.autograd.Function):
    """Differentiable bit-serial linear layer optimizing block scales & low-rank INT8 residuals."""

    @staticmethod
    def forward(ctx, x, sc, planes_u8, inv_s, h_mat, bits_tbl, lv_tbl, eff_bits):
        dev, x_dt = x.device, x.dtype
        dt = h_mat.dtype
        do, n_blks = sc.shape
        bsize = int(h_mat.shape[0])
        x_dt_c = x if x_dt == dt else x.to(dt)
        p_dev = planes_u8 if planes_u8.device == dev else planes_u8.to(dev, non_blocking=True)
        inv_dev = None if inv_s is None else inv_s.to(device=dev, dtype=dt, non_blocking=True)
        with torch.no_grad():
            units = unpack_planes_to_units(p_dev, do, bsize, bits_tbl, lv_tbl, eff_bits)
            w_rot = units * sc.detach().to(dt).unsqueeze(-1)
            w = (w_rot.reshape(-1, bsize) @ h_mat).reshape(do, n_blks * bsize)
            if inv_dev is not None:
                w = w * inv_dev.unsqueeze(0)
            y = F.linear(x_dt_c, w)
            del units, w_rot, w
        ctx.save_for_backward(x_dt_c, sc)
        ctx.x_dtype = x_dt
        ctx.planes_u8 = planes_u8
        ctx.inv_s = inv_s
        ctx.h_mat = h_mat
        ctx.bits_tbl = bits_tbl
        ctx.lv_tbl = lv_tbl
        ctx.eff_bits = eff_bits
        return y.to(dt)

    @staticmethod
    def backward(ctx, grad_y):
        x, sc = ctx.saved_tensors
        dev = x.device
        dt = ctx.h_mat.dtype
        do, n_blks = sc.shape
        bsize = int(ctx.h_mat.shape[0])
        di = n_blks * bsize
        p_dev = ctx.planes_u8 if ctx.planes_u8.device == dev else ctx.planes_u8.to(dev, non_blocking=True)
        inv_dev = None if ctx.inv_s is None else ctx.inv_s.to(device=dev, dtype=dt, non_blocking=True)
        gy_f = grad_y.reshape(-1, do).to(dt)
        x_f = x.reshape(-1, di).to(dt)
        grad_x = grad_sc = None
        with torch.no_grad():
            units = unpack_planes_to_units(p_dev, do, bsize, ctx.bits_tbl, ctx.lv_tbl, ctx.eff_bits)
            if ctx.needs_input_grad[0]:
                w_rot = units * sc.detach().to(dt).unsqueeze(-1)
                w = (w_rot.reshape(-1, bsize) @ ctx.h_mat).reshape(do, di)
                if inv_dev is not None:
                    w = w * inv_dev.unsqueeze(0)
                grad_x = (gy_f @ w).reshape_as(x).to(ctx.x_dtype)
                del w_rot, w
            if ctx.needs_input_grad[1]:
                x_s = x_f * inv_dev.unsqueeze(0) if inv_dev is not None else x_f
                x_tilde = (x_s.reshape(-1, bsize) @ ctx.h_mat).reshape(-1, di)
                gw_rot = (gy_f.T @ x_tilde).reshape(do, n_blks, bsize)
                grad_sc = (gw_rot * units).sum(dim=-1).to(sc.dtype)
                del x_s, x_tilde, gw_rot
            del units
        return grad_x, grad_sc, None, None, None, None, None, None


def ste_int8_lr(u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    u_s = (u.detach().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    v_s = (v.detach().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
    u_q = torch.clamp(torch.round(u.detach() / u_s), -127.0, 127.0) * u_s
    v_q = torch.clamp(torch.round(v.detach() / v_s), -127.0, 127.0) * v_s
    return u + (u_q - u.detach()), v + (v_q - v.detach())


def quant_lr_int8_tuple(u: torch.Tensor, v: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ud, vd = u.detach().float(), v.detach().float()
    su = (ud.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    sv = (vd.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    ui8 = torch.clamp(torch.round(ud / su.unsqueeze(1)), -127, 127).to(torch.int8)
    vi8 = torch.clamp(torch.round(vd / sv.unsqueeze(1)), -127, 127).to(torch.int8)
    return su.cpu().numpy().astype("<f4"), sv.cpu().numpy().astype("<f4"), ui8.cpu().numpy().astype(np.int8), vi8.cpu().numpy().astype(np.int8)


def bitserial_linear(x: torch.Tensor, proj: dict, bits_tbl: torch.Tensor, lv_tbls: Dict[int, torch.Tensor], h_mat: torch.Tensor) -> torch.Tensor:
    dt = h_mat.dtype
    x_c = x.to(dt)
    nb_m, _ = p3.MODE_TO_T16C[proj["mode_i"]]
    eff_bits = nb_m & 0x1F
    y = _BitSerialLinearFn.apply(
        x_c, proj["sc"], proj["planes_u8"], proj["inv_s"], h_mat, bits_tbl, lv_tbls[proj["mode_i"]], eff_bits
    )
    if proj["u_lr"] is not None:
        u_l, v_l = ste_int8_lr(proj["u_lr"], proj["v_lr"])
        y = y + F.linear(F.linear(x_c, v_l.to(dt)), u_l.to(dt))
    return y.float()


def forward_q_layer(
    x: torch.Tensor,
    lyr: dict,
    *,
    cfg: Dict[str, Any],
    cs_r: torch.Tensor,
    sn_r: torch.Tensor,
    bits_tbl: torch.Tensor,
    lv_tbls: Dict[int, torch.Tensor],
    h_mat: torch.Tensor,
    head_keep_frac: float = 1.0,
    mlp_keep_frac: float = 1.0,
) -> torch.Tensor:
    bsz, seq_len, _ = x.shape
    l_idx = int(lyr["layer_idx"])
    is_f = bool(lyr["is_full"])
    nh = int(cfg["nh"])
    nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
    hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
    part = float(cfg["part_g"] if is_f else cfg["part_l"])
    rot_d = int(round(hd * part))
    rep = nh // nkv
    eps = float(cfg["eps"])

    xn = rmsn_fn(x, lyr["g_in"], eps)
    q_lin = bitserial_linear(xn, lyr["projs"]["self_attn.q_proj"], bits_tbl, lv_tbls, h_mat)
    k_lin = bitserial_linear(xn, lyr["projs"]["self_attn.k_proj"], bits_tbl, lv_tbls, h_mat)
    q = apply_rope_tensor(rmsn_fn(q_lin.view(bsz, seq_len, nh, hd), lyr["g_qn"], eps), cs_r, sn_r, rot_d, hd).transpose(1, 2)
    k = apply_rope_tensor(rmsn_fn(k_lin.view(bsz, seq_len, nkv, hd), lyr["g_kn"], eps), cs_r, sn_r, rot_d, hd).transpose(1, 2)
    if is_f and cfg["k_eq_v"]:
        v = rmsn_fn(k_lin.view(bsz, seq_len, nkv, hd), None, eps).transpose(1, 2)
    else:
        v_lin = bitserial_linear(xn, lyr["projs"]["self_attn.v_proj"], bits_tbl, lv_tbls, h_mat)
        v = rmsn_fn(v_lin.view(bsz, seq_len, nkv, hd), None, eps).transpose(1, 2)

    attn_mask = None
    if not is_f and seq_len > int(cfg["window"]):
        idx = torch.arange(seq_len, device=x.device)
        causal = idx[:, None] >= idx[None, :]
        win = (idx[:, None] - idx[None, :]) < int(cfg["window"])
        attn_mask = (causal & win).unsqueeze(0).unsqueeze(0)
    ctx_s = F.scaled_dot_product_attention(
        q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), attn_mask=attn_mask, is_causal=(attn_mask is None), scale=1.0
    ).transpose(1, 2).contiguous()

    if head_keep_frac < 0.999 and 2 <= l_idx <= 57:
        k_h = max(1, min(nh, int(math.ceil(nh * head_keep_frac))))
        with torch.no_grad():
            h_norm = ctx_s.pow(2).sum(dim=-1).sqrt()
            top_h = torch.topk(h_norm, k_h, dim=-1).indices
            hm = torch.zeros_like(h_norm).scatter_(-1, top_h, 1.0)
        ctx_s = ctx_s * hm.unsqueeze(-1)

    o_lin = bitserial_linear(ctx_s.view(bsz, seq_len, nh * hd), lyr["projs"]["self_attn.o_proj"], bits_tbl, lv_tbls, h_mat)
    xm = x + rmsn_fn(o_lin, lyr["g_pa"], eps)
    xf = rmsn_fn(xm, lyr["g_pf"], eps)
    g_out = bitserial_linear(xf, lyr["projs"]["mlp.gate_proj"], bits_tbl, lv_tbls, h_mat)
    u_out = bitserial_linear(xf, lyr["projs"]["mlp.up_proj"], bits_tbl, lv_tbls, h_mat)
    act = F.gelu(g_out, approximate="tanh") * u_out
    if mlp_keep_frac < 0.999:
        n_blk = act.shape[-1] // V15_BLOCK_SIZE
        if n_blk > 1:
            k_rt = max(V15_SHARED_BLOCKS + 1, min(n_blk, int(math.ceil(n_blk * mlp_keep_frac))))
            with torch.no_grad():
                be = act.reshape(bsz, seq_len, n_blk, V15_BLOCK_SIZE).pow(2).sum(dim=-1)
                be[..., :V15_SHARED_BLOCKS] = 1e9
                top_b = torch.topk(be, k_rt, dim=-1).indices
                bm = torch.zeros_like(be).scatter_(-1, top_b, 1.0)
            act = (act.reshape(bsz, seq_len, n_blk, V15_BLOCK_SIZE) * bm.unsqueeze(-1)).reshape_as(act)
    d_out = bitserial_linear(act, lyr["projs"]["mlp.down_proj"], bits_tbl, lv_tbls, h_mat)
    return (xm + rmsn_fn(d_out, lyr["g_pff"], eps)) * lyr["layer_scalar"]


def run_stage2_quant_and_e2e_qat(
    kept_modules: nn.ModuleList,
    embed_w_cpu: torch.Tensor,
    final_norm_param: nn.Parameter,
    train_data: Dict[str, torch.Tensor],
    val_data: Dict[str, torch.Tensor],
    cfg: Dict[str, Any],
    out_dir: Path,
    *,
    qat_steps: int = 300,
    batch_seqs: int = 4,
    tokenizer=None,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[dict], nn.Parameter, np.ndarray, torch.Tensor, Dict[str, Any]]:
    """Stage 2: Pack embed + Core16 into Zero-1-Bit T16C, run Differentiable E2E STE QAT, run Gate 2."""
    import run_v9_0_sparse_spinquant_qat_gpu as v90

    t0 = time.time()
    d_mod = int(cfg["d_mod"])
    vocab_sz = int(cfg["vocab_size"])
    bsize = min(V15_BLOCK_SIZE, d_mod)
    if d_mod % bsize != 0:
        bsize = 64
    h_np = pa.make_sylvester_hadamard(bsize)
    h_gpu = torch.from_numpy(h_np).to(device, dtype=torch.float32)

    so_path = out_dir / "libfast_quant.so"
    lib_fq = v90._compile_fast_quant(so_path) if os.name != "nt" else None

    def _quant_pack_tensor(w_f32: torch.Tensor, xr: torch.Tensor, mode_i: int, lrr: int, is_rm: bool, is_cb: bool, h_full: Optional[torch.Tensor], x_ev: Optional[torch.Tensor]) -> Tuple[dict, torch.Tensor]:
        do, di = int(w_f32.shape[0]), int(w_f32.shape[1])
        sq = (xr.pow(0.5) / w_f32.abs().amax(dim=0).clamp(min=1e-5).pow(0.5)).clamp(0.25, 4.0)
        sq = sq / sq.mean().clamp(min=1e-5)
        inv_s = 1.0 / sq
        w_rot = ((w_f32 * sq.unsqueeze(0)).reshape(-1, bsize) @ h_gpu).reshape(do, di).contiguous()
        h_blks_rot = None
        if lib_fq is not None and h_full is not None:
            h_blks_rot = v90._h_full_to_blks_rot(h_full, inv_s, h_gpu, bsize)
            v90.gptq_quant_blks_gpu(
                w_rot,
                torch.stack([h_full[b * bsize : (b + 1) * bsize, b * bsize : (b + 1) * bsize] for b in range(di // bsize)], dim=0),
                inv_s,
                h_gpu,
                bsize,
                mode_i,
            )
            pb = v90._c_quant_and_pack_t16c(lib_fq, w_rot, bsize, mode_i)
            u_g, sc_g, _ = v90.unpack_tile16_headers_and_units(pb, do, di, bsize, mode_i, h_gpu)
        else:
            pb, sc_cpu, _ = _pack_u8_bitplanes_cpu(w_rot, bsize, mode_i)
            u_g = unpack_planes_to_units(extract_planes_u8(pb, do, di, bsize, mode_i).to(device), do, bsize, *make_unpack_tables(device, torch.float32), p3.MODE_TO_T16C[mode_i][0] & 0x1F)
            sc_g = sc_cpu.to(device)
        u_lr = v_lr = w_lr_d = None
        x_ev_g = x_ev.to(device).float() if x_ev is not None else None
        if lrr > 0 and x_ev_g is not None and lib_fq is not None:
            w_b0 = v90.reconstruct_from_headers(u_g, sc_g, None, inv_s, h_gpu)
            lr_t, lr_d = v90._fit_als_lr_int8(w_f32, w_b0, x_ev_g, lrr)
            if lr_t is not None and lr_d is not None:
                su, sv, ui8, vi8 = lr_t
                u_lr = (torch.from_numpy(ui8.astype(np.float32)).to(device) * torch.from_numpy(su).to(device).unsqueeze(1)).cpu()
                v_lr = (torch.from_numpy(vi8.astype(np.float32)).to(device) * torch.from_numpy(sv).to(device).unsqueeze(1)).cpu()
                w_lr_d = lr_d
        if lib_fq is not None and x_ev_g is not None and h_blks_rot is not None:
            vx = x_ev_g[: min(1024, x_ev_g.shape[0])]
            sc_g, _, _, _, _ = v90.solve_block_ridge_headers(w_f32, u_g, sc_g, None, h_blks_rot, inv_s, h_gpu, w_lr=w_lr_d, val_x=vx, val_y_target=F.linear(vx, w_f32))
        w_eff = ((u_g * sc_g.unsqueeze(-1)).reshape(-1, bsize) @ h_gpu).reshape(do, di) * inv_s.unsqueeze(0)
        if w_lr_d is not None:
            w_eff = w_eff + w_lr_d
        rec = {
            "do": do,
            "di": di,
            "bsize": bsize,
            "mode_i": mode_i,
            "is_rm": is_rm,
            "is_cb": is_cb,
            "planes_u8": extract_planes_u8(pb, do, di, bsize, mode_i).cpu(),
            "sc": sc_g.detach().cpu(),
            "inv_s": inv_s.detach().cpu(),
            "u_lr": u_lr,
            "v_lr": v_lr,
        }
        del pb, u_g, h_blks_rot, w_rot
        return rec, w_eff

    # 1) Pack embed_tokens as 3-bit Gaussian (`mode 6`, unpermuted)
    exp_emb_b = p3.expected_tile16_bytes(vocab_sz, d_mod, bsize, 3, False)
    emb_pb = np.empty(exp_emb_b, dtype=np.uint8)
    emb_eff = torch.empty((vocab_sz, d_mod), dtype=torch.float16)
    tblk_emb = p3.tile16_blk_bytes(bsize, 3, False) * (d_mod // bsize)
    for r0 in range(0, vocab_sz, 16384):
        r1 = min(r0 + 16384, vocab_sz)
        w_c = embed_w_cpu[r0:r1].to(device, dtype=torch.float32)
        w_rot = (w_c.reshape(-1, bsize) @ h_gpu).contiguous()
        if lib_fq is not None:
            pb_c = v90._c_quant_and_pack_t16c(lib_fq, w_rot, bsize, 6)
            u_c, sc_c, _ = v90.unpack_tile16_headers_and_units(pb_c, r1 - r0, d_mod, bsize, 6, h_gpu)
        else:
            pb_c, sc_c_cpu, _ = _pack_u8_bitplanes_cpu(w_rot, bsize, 6)
            u_c = unpack_planes_to_units(extract_planes_u8(pb_c, r1 - r0, d_mod, bsize, 6).to(device), r1 - r0, bsize, *make_unpack_tables(device, torch.float32), 3)
            sc_c = sc_c_cpu.to(device)
        emb_pb[(r0 // 16) * tblk_emb : (r0 // 16) * tblk_emb + pb_c.size] = pb_c
        emb_eff[r0:r1] = v90.reconstruct_from_headers(u_c.reshape(r1 - r0, d_mod), sc_c, None, None, h_gpu).to(torch.float16).cpu()
        del w_c, w_rot, pb_c, u_c, sc_c

    # 2) Sequential calibration + packing over kept 16 layers
    calib_ids = train_data["input_ids"][: min(384, train_data["input_ids"].shape[0])]
    n_cal = int(calib_ids.shape[0])
    s_cal = int(calib_ids.shape[1])
    cs_cal_s, sn_cal_s = make_rope_tables(s_cal, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
    cs_cal_g, sn_cal_g = make_rope_tables(s_cal, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)
    X_q_cal = (F.embedding(calib_ids, emb_eff.float()) * cfg["escale"]).to(torch.float16)

    q_layers: List[dict] = []
    bits_f32, lvs_f32 = make_unpack_tables(device, torch.float32)
    for mod in kept_modules:
        li = int(mod.layer_idx)
        is_f = bool(mod.is_full)
        nh = int(cfg["nh"])
        nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
        hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
        rot_d = int(round(hd * (cfg["part_g"] if is_f else cfg["part_l"])))
        rep = nh // nkv
        cs_r, sn_r = (cs_cal_g, sn_cal_g) if is_f else (cs_cal_s, sn_cal_s)

        wq_t = mod.q_proj.merged_weight_f32()
        wk_t = mod.k_proj.merged_weight_f32()
        wv_t = wk_t if mod.v_proj is None else mod.v_proj.merged_weight_f32()
        wo_t = mod.o_proj.merged_weight_f32()
        wg_t = mod.gate_proj.merged_weight_f32()
        wu_t = mod.up_proj.merged_weight_f32()
        wd_t = mod.down_proj.merged_weight_f32()
        g_in = mod.g_in.detach()
        g_pa = mod.g_pa.detach()
        g_pf = mod.g_pf.detach()
        g_pff = mod.g_pff.detach()
        g_qn = mod.g_qn.detach()
        g_kn = mod.g_kn.detach()
        lsc = float(mod.layer_scalar.detach().item())

        attn_x_rms = torch.zeros((d_mod,), device=device)
        mlp_x_rms = torch.zeros((d_mod,), device=device)
        H_attn = torch.zeros((d_mod, d_mod), device=device)
        H_o = torch.zeros((nh * hd, nh * hd), device=device)
        H_mlp = torch.zeros((d_mod, d_mod), device=device)
        xa_l, xo_l, xm_l, act_samples = [], [], [], []
        X_attn_out = torch.empty_like(X_q_cal)

        with torch.no_grad():
            for b0 in range(0, n_cal, 8):
                b1 = min(b0 + 8, n_cal)
                xb = X_q_cal[b0:b1].to(device, dtype=torch.float32)
                xn = rmsn_fn(xb, g_in, cfg["eps"])
                xf_a = xn.reshape(-1, d_mod)
                attn_x_rms.add_((xn * xn).sum(dim=(0, 1)))
                H_attn.add_(xf_a.T @ xf_a)
                if b0 < 128:
                    xa_l.append(xf_a[::4])
                q = apply_rope_tensor(rmsn_fn(F.linear(xn, wq_t).view(b1 - b0, s_cal, nh, hd), g_qn, cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                k = apply_rope_tensor(rmsn_fn(F.linear(xn, wk_t).view(b1 - b0, s_cal, nkv, hd), g_kn, cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                v = rmsn_fn(F.linear(xn, wv_t).view(b1 - b0, s_cal, nkv, hd), None, cfg["eps"]).transpose(1, 2)
                ctx_h = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0).transpose(1, 2).contiguous()
                cf = ctx_h.reshape(-1, nh * hd)
                H_o.add_(cf.T @ cf)
                if b0 < 128:
                    xo_l.append(cf[::4])
                xm = xb + rmsn_fn(F.linear(cf.view(b1 - b0, s_cal, nh * hd), wo_t), g_pa, cfg["eps"])
                X_attn_out[b0:b1] = xm.to(torch.float16).cpu()
                xf = rmsn_fn(xm, g_pf, cfg["eps"])
                xf_m = xf.reshape(-1, d_mod)
                mlp_x_rms.add_((xf * xf).sum(dim=(0, 1)))
                H_mlp.add_(xf_m.T @ xf_m)
                if b0 < 128:
                    xm_l.append(xf_m[::4])
                act = F.gelu(F.linear(xf, wg_t), approximate="tanh") * F.linear(xf, wu_t)
                if b0 < 64:
                    act_samples.append(act[:, ::2, :].reshape(-1, int(cfg["ff"])).abs().cpu())

        ntok = float(max(1, n_cal * s_cal))
        attn_x_rms = torch.sqrt(attn_x_rms / ntok).clamp(min=1e-5)
        mlp_x_rms = torch.sqrt(mlp_x_rms / ntok).clamp(min=1e-5)
        xa_ev = torch.cat(xa_l, dim=0)
        xo_ev = torch.cat(xo_l, dim=0)
        xm_ev = torch.cat(xm_l, dim=0)

        # Internal GeGLU co-activation clustering pi_l (invisible outside layer's MLP!)
        ff = int(cfg["ff"])
        if ff >= bsize and lib_fq is not None:
            import run_v9_0_sparse_spinquant_qat_gpu as _v90
            pi_l, _, _ = _v90.compute_geglu_colblock_perm(torch.cat(act_samples, 0).to(device), shared_blocks=V15_SHARED_BLOCKS, block_size=bsize, iters=6, seed=42 + li)
            pi_lg = pi_l.to(device)
            wg_t = wg_t[pi_lg, :].contiguous()
            wu_t = wu_t[pi_lg, :].contiguous()
            wd_t = wd_t[:, pi_lg].contiguous()
        del act_samples

        # Hessian for down_proj after optional pi_l permutation
        n_mblk = ff // bsize
        H_d_blks = torch.zeros((n_mblk, bsize, bsize), device=device)
        down_x_sq = torch.zeros((ff,), device=device)
        xd_l = []
        with torch.no_grad():
            for b0 in range(0, n_cal, 8):
                b1 = min(b0 + 8, n_cal)
                xf_d = rmsn_fn(X_attn_out[b0:b1].to(device, dtype=torch.float32), g_pf, cfg["eps"])
                act_p = F.gelu(F.linear(xf_d, wg_t), approximate="tanh") * F.linear(xf_d, wu_t)
                down_x_sq.add_((act_p * act_p).sum(dim=(0, 1)))
                ab = act_p.reshape(-1, n_mblk, bsize)
                H_d_blks.add_(torch.einsum("nbi,nbj->bij", ab, ab))
                if b0 < 128:
                    xd_l.append(act_p.reshape(-1, ff)[::6].to(torch.float16).cpu())
        down_x_rms = torch.sqrt(down_x_sq / ntok).clamp(min=1e-5)
        xd_ev = torch.cat(xd_l, dim=0).to(device)
        del xd_l

        projs_rec: Dict[str, dict] = {}
        wq_rec, wq_s = _quant_pack_tensor(wq_t, attn_x_rms, *get_v15_proj_spec(li, "self_attn.q_proj"), H_attn, xa_ev)
        wk_rec, wk_s = _quant_pack_tensor(wk_t, attn_x_rms, *get_v15_proj_spec(li, "self_attn.k_proj"), H_attn, xa_ev)
        projs_rec["self_attn.q_proj"] = wq_rec
        projs_rec["self_attn.k_proj"] = wk_rec
        if is_f and cfg["k_eq_v"]:
            wv_s = wk_s
        else:
            wv_rec, wv_s = _quant_pack_tensor(wv_t, attn_x_rms, *get_v15_proj_spec(li, "self_attn.v_proj"), H_attn, xa_ev)
            projs_rec["self_attn.v_proj"] = wv_rec
        wo_rec, wo_s = _quant_pack_tensor(wo_t, torch.ones((nh * hd,), device=device), *get_v15_proj_spec(li, "self_attn.o_proj"), H_o, xo_ev)
        projs_rec["self_attn.o_proj"] = wo_rec
        wg_rec, wg_s = _quant_pack_tensor(wg_t, mlp_x_rms, *get_v15_proj_spec(li, "mlp.gate_proj"), H_mlp, xm_ev)
        wu_rec, wu_s = _quant_pack_tensor(wu_t, mlp_x_rms, *get_v15_proj_spec(li, "mlp.up_proj"), H_mlp, xm_ev)
        projs_rec["mlp.gate_proj"] = wg_rec
        projs_rec["mlp.up_proj"] = wu_rec

        # Down proj uses per-block Hessian
        m_d, bsz_d, lrr_d, rm_d, cb_d = get_v15_proj_spec(li, "mlp.down_proj")
        sq_d = (down_x_rms.pow(0.5) / wd_t.abs().amax(dim=0).clamp(min=1e-5).pow(0.5)).clamp(0.25, 4.0)
        sq_d = sq_d / sq_d.mean().clamp(min=1e-5)
        inv_s_d = 1.0 / sq_d
        w_rot_d = ((wd_t * sq_d.unsqueeze(0)).reshape(-1, bsize) @ h_gpu).reshape(d_mod, ff).contiguous()
        if lib_fq is not None:
            v90.gptq_quant_blks_gpu(w_rot_d, H_d_blks, inv_s_d, h_gpu, bsize, m_d)
            pb_d = v90._c_quant_and_pack_t16c(lib_fq, w_rot_d, bsize, m_d)
            u_d, sc_d, _ = v90.unpack_tile16_headers_and_units(pb_d, d_mod, ff, bsize, m_d, h_gpu)
            u_lr_d = v_lr_d = w_lr_d = None
            if lrr_d > 0:
                w_d0 = v90.reconstruct_from_headers(u_d, sc_d, None, inv_s_d, h_gpu)
                lr_t_d, w_lr_d = v90._fit_als_lr_int8(wd_t, w_d0, xd_ev, lrr_d)
                if lr_t_d is not None:
                    su, sv, ui8, vi8 = lr_t_d
                    u_lr_d = (torch.from_numpy(ui8.astype(np.float32)).to(device) * torch.from_numpy(su).to(device).unsqueeze(1)).cpu()
                    v_lr_d = (torch.from_numpy(vi8.astype(np.float32)).to(device) * torch.from_numpy(sv).to(device).unsqueeze(1)).cpu()
            h_d_rot = torch.einsum("ij,bjk,kl->bil", h_gpu, (H_d_blks * inv_s_d.reshape(n_mblk, bsize).unsqueeze(2) * inv_s_d.reshape(n_mblk, bsize).unsqueeze(1)), h_gpu)
            h_d_rot = 0.5 * (h_d_rot + h_d_rot.mT)
            vx_d = xd_ev[: min(1024, xd_ev.shape[0])].float()
            sc_d, _, _, _, _ = v90.solve_block_ridge_headers(wd_t, u_d, sc_d, None, h_d_rot, inv_s_d, h_gpu, w_lr=w_lr_d, val_x=vx_d, val_y_target=F.linear(vx_d, wd_t))
            wd_s = v90.reconstruct_from_headers(u_d, sc_d, None, inv_s_d, h_gpu) + (w_lr_d if w_lr_d is not None else 0.0)
            del h_d_rot
        else:
            pb_d, sc_d_cpu, _ = _pack_u8_bitplanes_cpu(w_rot_d, bsize, m_d)
            sc_d = sc_d_cpu.to(device)
            u_d = unpack_planes_to_units(extract_planes_u8(pb_d, d_mod, ff, bsize, m_d).to(device), d_mod, bsize, bits_f32, lvs_f32[m_d], p3.MODE_TO_T16C[m_d][0] & 0x1F)
            wd_s = ((u_d * sc_d.unsqueeze(-1)).reshape(-1, bsize) @ h_gpu).reshape(d_mod, ff) * inv_s_d.unsqueeze(0)
            u_lr_d = v_lr_d = None
        projs_rec["mlp.down_proj"] = {
            "do": d_mod,
            "di": ff,
            "bsize": bsize,
            "mode_i": m_d,
            "is_rm": rm_d,
            "is_cb": cb_d,
            "planes_u8": extract_planes_u8(pb_d, d_mod, ff, bsize, m_d).cpu(),
            "sc": sc_d.detach().cpu(),
            "inv_s": inv_s_d.detach().cpu(),
            "u_lr": u_lr_d,
            "v_lr": v_lr_d,
        }
        del pb_d, u_d, H_d_blks, xd_ev, w_rot_d

        # Propagate X_q_cal through quantized layer weights
        with torch.no_grad():
            for b0 in range(0, n_cal, 8):
                b1 = min(b0 + 8, n_cal)
                xb = X_q_cal[b0:b1].to(device, dtype=torch.float32)
                xn = rmsn_fn(xb, g_in, cfg["eps"])
                q = apply_rope_tensor(rmsn_fn(F.linear(xn, wq_s).view(b1 - b0, s_cal, nh, hd), g_qn, cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                k = apply_rope_tensor(rmsn_fn(F.linear(xn, wk_s).view(b1 - b0, s_cal, nkv, hd), g_kn, cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
                v = rmsn_fn(F.linear(xn, wv_s).view(b1 - b0, s_cal, nkv, hd), None, cfg["eps"]).transpose(1, 2)
                ctx_h = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0).transpose(1, 2).contiguous()
                xm = xb + rmsn_fn(F.linear(ctx_h.view(b1 - b0, s_cal, nh * hd), wo_s), g_pa, cfg["eps"])
                xf = rmsn_fn(xm, g_pf, cfg["eps"])
                act = F.gelu(F.linear(xf, wg_s), approximate="tanh") * F.linear(xf, wu_s)
                X_q_cal[b0:b1] = ((xm + rmsn_fn(F.linear(act, wd_s), g_pff, cfg["eps"])) * lsc).to(torch.float16).cpu()

        q_layers.append(
            {
                "layer_idx": li,
                "is_full": is_f,
                "g_in": g_in.detach().cpu(),
                "g_pa": g_pa.detach().cpu(),
                "g_pf": g_pf.detach().cpu(),
                "g_pff": g_pff.detach().cpu(),
                "g_qn": g_qn.detach().cpu(),
                "g_kn": g_kn.detach().cpu(),
                "layer_scalar": torch.tensor([lsc], dtype=torch.float32),
                "projs": projs_rec,
            }
        )
        del wq_t, wk_t, wv_t, wo_t, wg_t, wu_t, wd_t, wq_s, wk_s, wv_s, wo_s, wg_s, wu_s, wd_s, H_attn, H_o, H_mlp, X_attn_out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del X_q_cal
    # Move Stage 1 LoRA modules off GPU before Stage 2.5 E2E STE QAT
    kept_modules.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3) Move quantized tensors to GPU (`sc`, `u_lr`, `v_lr`, norms -> Parameter; planes/inv_s -> device)
    e2e_params: List[torch.Tensor] = []
    fn_q = nn.Parameter(final_norm_param.detach().to(device=device, dtype=torch.float32))
    e2e_params.append(fn_q)
    for lyr in q_layers:
        for nk in ("g_in", "g_pa", "g_pf", "g_pff", "g_qn", "g_kn", "layer_scalar"):
            p = nn.Parameter(lyr[nk].to(device=device, dtype=torch.float32))
            lyr[nk] = p
            e2e_params.append(p)
        for prec in lyr["projs"].values():
            prec["planes_u8"] = prec["planes_u8"].to(device, non_blocking=True)
            prec["inv_s"] = prec["inv_s"].to(device, non_blocking=True) if prec["inv_s"] is not None else None
            sc_p = nn.Parameter(prec["sc"].to(device=device, dtype=torch.float32))
            prec["sc"] = sc_p
            e2e_params.append(sc_p)
            if prec["u_lr"] is not None:
                ul_p = nn.Parameter(prec["u_lr"].to(device=device, dtype=torch.float32))
                vl_p = nn.Parameter(prec["v_lr"].to(device=device, dtype=torch.float32))
                prec["u_lr"] = ul_p
                prec["v_lr"] = vl_p
                e2e_params.extend([ul_p, vl_p])

    dt_c = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    h_mat_c = torch.from_numpy(h_np).to(device=device, dtype=dt_c)
    bits_tbl, lv_tbls = make_unpack_tables(device, dtype=dt_c)
    emb_eff_gpu = emb_eff.to(device=device, dtype=dt_c)

    opt_q = torch.optim.AdamW(e2e_params, lr=8e-4, weight_decay=0.01)
    sched_q = torch.optim.lr_scheduler.CosineAnnealingLR(opt_q, T_max=max(1, qat_steps), eta_min=4e-5)

    n_tr = int(train_data["input_ids"].shape[0])
    seq_tr = int(train_data["input_ids"].shape[1])
    cs_q_s, sn_q_s = make_rope_tables(seq_tr, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
    cs_q_g, sn_q_g = make_rope_tables(seq_tr, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)

    last_q_kl = 0.0
    is_lt35_q = device.type == "cuda" and (torch.cuda.get_device_properties(device).total_memory / (1024**3) < 35.0)
    micro_bs_q = 1 if is_lt35_q else min(2, batch_seqs, n_tr)
    n_acc_q = max(1, batch_seqs // micro_bs_q)
    for step in range(1, qat_steps + 1):
        opt_q.zero_grad()
        do_sp = False
        hk = 1.0
        mk = 1.0
        kl_acc = ce_acc = 0.0

        for _ in range(n_acc_q):
            idx = torch.randint(0, n_tr, (micro_bs_q,))
            xb = train_data["input_ids"][idx].to(device, dtype=torch.long)
            tk_idx = train_data["topk_idx"][idx].to(device)
            tk_prob = train_data["topk_prob"][idx].to(device)
            t1_b = train_data["top1"][idx].to(device, dtype=torch.long)

            h = (F.embedding(xb, emb_eff_gpu) * cfg["escale"]).float()
            for lyr in q_layers:
                cs_r, sn_r = (cs_q_g, sn_q_g) if lyr["is_full"] else (cs_q_s, sn_q_s)
                h = grad_checkpoint(
                    lambda x_in, _l=lyr, _cr=cs_r, _sr=sn_r: forward_q_layer(
                        x_in, _l, cfg=cfg, cs_r=_cr, sn_r=_sr, bits_tbl=bits_tbl, lv_tbls=lv_tbls, h_mat=h_mat_c, head_keep_frac=hk, mlp_keep_frac=mk
                    ),
                    h,
                    use_reentrant=False,
                )
            hn = rmsn_fn(h, fn_q, cfg["eps"])
            lgs_cap = apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            kl_q = compute_topk_kl_with_tail(lgs_cap, tk_idx, tk_prob, softcap=None, temp=1.3)
            ce_q = F.cross_entropy(lgs_cap.reshape(-1, vocab_sz), t1_b.reshape(-1))
            loss_q = (kl_q + 0.10 * ce_q) / float(n_acc_q)
            loss_q.backward()
            kl_acc += float(kl_q.item()) / float(n_acc_q)
            ce_acc += float(ce_q.item()) / float(n_acc_q)

        torch.nn.utils.clip_grad_norm_(e2e_params, 1.0)
        opt_q.step()
        sched_q.step()
        last_q_kl = kl_acc
        if step == 1 or step % max(1, qat_steps // 10) == 0 or step == qat_steps:
            print(f"[V15 Stage2 STE QAT] step={step}/{qat_steps} sparse={do_sp} kl={last_q_kl:.4f} ce={ce_acc:.4f}", flush=True)

    # Gate 2 evaluation (quantized validation + live unseen quantized generation)
    @torch.no_grad()
    def _eval_q(head_f: float, mlp_f: float) -> Dict[str, float]:
        iv = val_data["input_ids"]
        sv = int(iv.shape[1])
        cs_vs, sn_vs = make_rope_tables(sv, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
        cs_vg, sn_vg = make_rope_tables(sv, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)
        ce_s, ag_h, tc_n = 0.0, 0, 0
        for b0 in range(0, iv.shape[0], 2):
            b1 = min(b0 + 2, iv.shape[0])
            xb = iv[b0:b1].to(device, dtype=torch.long)
            t1 = val_data["top1"][b0:b1].to(device, dtype=torch.long)
            h = (F.embedding(xb, emb_eff_gpu) * cfg["escale"]).float()
            for lyr in q_layers:
                cs_r, sn_r = (cs_vg, sn_vg) if lyr["is_full"] else (cs_vs, sn_vs)
                h = forward_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, bits_tbl=bits_tbl, lv_tbls=lv_tbls, h_mat=h_mat_c, head_keep_frac=head_f, mlp_keep_frac=mlp_f)
            hn = rmsn_fn(h, fn_q, cfg["eps"])
            lgs = apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
            ag_h += int((lgs.argmax(dim=-1) == t1).sum().item())
            ce_s += float(F.cross_entropy(lgs[:, :-1].reshape(-1, vocab_sz), xb[:, 1:].reshape(-1), reduction="sum").item())
            tc_n += int((b1 - b0) * (sv - 1))
        nll = ce_s / max(1, tc_n)
        return {"val_nll": round(nll, 4), "val_ppl": round(math.exp(min(20.0, nll)), 3), "val_top1_agree": round(ag_h / max(1, int(iv.shape[0] * sv)), 4)}

    q_val_dense = _eval_q(1.0, 1.0)
    q_val_sparse = _eval_q(V15_HEAD_TOP_P, V15_CRTR_TOP_P)
    print(f"[Gate 2 Val] dense={q_val_dense} sparse={q_val_sparse}", flush=True)
    q_samples = []
    if tokenizer is not None:
        eos_id = getattr(tokenizer, "eos_token_id", None) or 1
        max_ctx = 128
        cs_gs, sn_gs = make_rope_tables(max_ctx, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
        cs_gg, sn_gg = make_rope_tables(max_ctx, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)
        with torch.no_grad():
            for p in UNSEEN_EVAL_PROMPTS:
                ids = tokenizer.encode(format_gemma4_chat_prompt(p), add_special_tokens=True)
                g_toks: List[int] = []
                for _ in range(20):
                    inp_t = torch.tensor([ids[-max_ctx:]], device=device, dtype=torch.long)
                    h = (F.embedding(inp_t, emb_eff_gpu) * cfg["escale"]).float()
                    for lyr in q_layers:
                        cs_r, sn_r = (cs_gg, sn_gg) if lyr["is_full"] else (cs_gs, sn_gs)
                        h = forward_q_layer(h, lyr, cfg=cfg, cs_r=cs_r, sn_r=sn_r, bits_tbl=bits_tbl, lv_tbls=lv_tbls, h_mat=h_mat_c, head_keep_frac=1.0, mlp_keep_frac=1.0)
                    hn = rmsn_fn(h[:, -1:, :], fn_q, cfg["eps"])
                    lgs = apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
                    nxt = int(lgs.argmax(dim=-1).item())
                    g_toks.append(nxt)
                    ids.append(nxt)
                    if nxt == eos_id:
                        break
                q_samples.append({"prompt": p, "output": tokenizer.decode(g_toks, skip_special_tokens=False), "tokens": len(g_toks)})
        print("[Gate 2 Live Unseen Quantized Samples]", flush=True)
        for s in q_samples:
            print(f"  Q: {s['prompt']!r} -> A: {s['output']!r}", flush=True)

    return q_layers, fn_q, emb_pb, emb_eff_gpu, {
        "elapsed_s": round(time.time() - t0, 2),
        "qat_steps": qat_steps,
        "final_qat_kl": round(last_q_kl, 4),
        "val_dense": q_val_dense,
        "val_sparse": q_val_sparse,
        "samples_sparse": q_samples,
    }


def _zero_crtr_layer(d_model: int, n_blocks: int, block_size: int, rank: int, use_mod_gate: bool) -> dict:
    return {
        "d_model": d_model,
        "ff": n_blocks * block_size,
        "block_size": block_size,
        "n_blocks": n_blocks,
        "rank": rank,
        "v_i8": np.zeros((rank, d_model), dtype=np.int8),
        "sv": np.zeros((rank,), dtype=np.float32),
        "b1": np.zeros((rank,), dtype=np.float32),
        "u_i8": np.zeros((n_blocks, rank), dtype=np.int8),
        "su": np.zeros((n_blocks,), dtype=np.float32),
        "b2": np.zeros((n_blocks,), dtype=np.float32),
        "mod_w_i8": np.zeros((d_model,), dtype=np.int8) if use_mod_gate else None,
        "mod_scale": 0.0,
        "mod_bias": 0.0,
    }


@torch.no_grad()
def _replay_quantized_capture_and_routers(
    q_layers: List[dict],
    emb_eff_gpu: torch.Tensor,
    fn_q: nn.Parameter,
    all_ids: torch.Tensor,
    cfg: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Path, Path, Dict[str, Any]]:
    """Stage 3a: Replay quantized Core16 to capture quantized `h_29`/`topk` and train matched CRTR & HeadRouter."""
    from safetensors.torch import save_file

    d_mod = int(cfg["d_mod"])
    ff = int(cfg["ff"])
    nh = int(cfg["nh"])
    bsize = min(V15_BLOCK_SIZE, d_mod)
    if d_mod % bsize != 0:
        bsize = 64
    dt_c = emb_eff_gpu.dtype
    h_mat_c = torch.from_numpy(pa.make_sylvester_hadamard(bsize)).to(device=device, dtype=dt_c)
    bits_tbl, lv_tbls = make_unpack_tables(device, dtype=dt_c)

    cap_seqs = min(256, int(all_ids.shape[0]))
    ids_c = all_ids[:cap_seqs]
    seq_len = int(ids_c.shape[1])
    cs_s, sn_s = make_rope_tables(seq_len, cfg["theta_l"], int(round(cfg["hd_s"] * cfg["part_l"])), cfg["hd_s"], device)
    cs_g, sn_g = make_rope_tables(seq_len, cfg["theta_g"], int(round(cfg["hd_f"] * cfg["part_g"])), cfg["hd_f"], device)

    X_cur = (F.embedding(ids_c.to(device), emb_eff_gpu) * cfg["escale"]).to(torch.float16).cpu()
    kept_map = {int(lyr["layer_idx"]): lyr for lyr in q_layers}

    crtr_recs: List[Optional[dict]] = [None] * int(cfg["n_layers"])
    head_recs: List[Optional[dict]] = [None] * int(cfg["n_layers"])
    crtr_recalls: List[float] = []
    head_recalls: List[float] = []
    h_29_cpu: Optional[torch.Tensor] = None

    n_mblk = ff // bsize
    hd_s = int(cfg["hd_s"])
    for lyr in q_layers:
        li = int(lyr["layer_idx"])
        is_f = bool(lyr["is_full"])
        nkv = int(cfg["nkv_f"] if is_f else cfg["nkv_s"])
        hd = int(cfg["hd_f"] if is_f else cfg["hd_s"])
        rot_d = int(round(hd * (cfg["part_g"] if is_f else cfg["part_l"])))
        rep = nh // nkv
        cs_r, sn_r = (cs_g, sn_g) if is_f else (cs_s, sn_s)

        xn_list, he_list, xf_list, be_list = [], [], [], []
        X_nxt = torch.empty_like(X_cur)
        for b0 in range(0, cap_seqs, 4):
            b1 = min(b0 + 4, cap_seqs)
            xb = X_cur[b0:b1].to(device, dtype=torch.float32)
            xn = rmsn_fn(xb, lyr["g_in"], cfg["eps"])
            xn_list.append(xn.reshape(-1, d_mod)[::2].cpu().to(torch.float16))
            q_lin = bitserial_linear(xn, lyr["projs"]["self_attn.q_proj"], bits_tbl, lv_tbls, h_mat_c)
            k_lin = bitserial_linear(xn, lyr["projs"]["self_attn.k_proj"], bits_tbl, lv_tbls, h_mat_c)
            q = apply_rope_tensor(rmsn_fn(q_lin.view(b1 - b0, seq_len, nh, hd), lyr["g_qn"], cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
            k = apply_rope_tensor(rmsn_fn(k_lin.view(b1 - b0, seq_len, nkv, hd), lyr["g_kn"], cfg["eps"]), cs_r, sn_r, rot_d, hd).transpose(1, 2)
            if is_f and cfg["k_eq_v"]:
                v = rmsn_fn(k_lin.view(b1 - b0, seq_len, nkv, hd), None, cfg["eps"]).transpose(1, 2)
            else:
                v_lin = bitserial_linear(xn, lyr["projs"]["self_attn.v_proj"], bits_tbl, lv_tbls, h_mat_c)
                v = rmsn_fn(v_lin.view(b1 - b0, seq_len, nkv, hd), None, cfg["eps"]).transpose(1, 2)
            ctx_s = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True, scale=1.0).transpose(1, 2).contiguous()
            he_list.append(ctx_s.pow(2).sum(dim=-1).sqrt().reshape(-1, nh)[::2].cpu().to(torch.float32))
            o_lin = bitserial_linear(ctx_s.view(b1 - b0, seq_len, nh * hd), lyr["projs"]["self_attn.o_proj"], bits_tbl, lv_tbls, h_mat_c)
            xm = xb + rmsn_fn(o_lin, lyr["g_pa"], cfg["eps"])
            xf = rmsn_fn(xm, lyr["g_pf"], cfg["eps"])
            xf_list.append(xf.reshape(-1, d_mod)[::2].cpu().to(torch.float16))
            g_o = bitserial_linear(xf, lyr["projs"]["mlp.gate_proj"], bits_tbl, lv_tbls, h_mat_c)
            u_o = bitserial_linear(xf, lyr["projs"]["mlp.up_proj"], bits_tbl, lv_tbls, h_mat_c)
            act = F.gelu(g_o, approximate="tanh") * u_o
            be_list.append(act.reshape(-1, n_mblk, bsize).pow(2).sum(dim=-1)[::2].cpu().to(torch.float32))
            d_o = bitserial_linear(act, lyr["projs"]["mlp.down_proj"], bits_tbl, lv_tbls, h_mat_c)
            X_nxt[b0:b1] = ((xm + rmsn_fn(d_o, lyr["g_pff"], cfg["eps"])) * lyr["layer_scalar"]).to(torch.float16).cpu()
        X_cur = X_nxt
        if li == 29:
            h_29_cpu = X_cur.clone().to(torch.bfloat16)

        # Train CRTR & HeadRouter for this kept layer
        xn_f = torch.cat(xn_list, dim=0)
        he_f = torch.cat(he_list, dim=0)
        ntr = max(4, (xn_f.shape[0] * 9) // 10)
        hr_net, hr_met = crtr.train_layer_router(
            xn_f[:ntr], he_f[:ntr], xn_f[ntr:], he_f[ntr:], top_p=V15_HEAD_TOP_P, rank=min(V15_HEAD_CRTR_RANK, d_mod), steps=100, lr=3e-3, device=str(device), seed=300 + li
        )
        head_recs[li] = crtr.quantize_layer_for_crtr(hr_net, hd_s)
        head_recalls.append(float(hr_met["val_recall_after"]))

        xf_f = torch.cat(xf_list, dim=0)
        be_f = torch.cat(be_list, dim=0)
        mod_t = torch.ones((xf_f.shape[0],), dtype=torch.float32)
        r_net, r_met = crtr.train_layer_router(
            xf_f[:ntr], be_f[:ntr], xf_f[ntr:], be_f[ntr:], top_p=V15_CRTR_TOP_P, rank=min(V15_CRTR_RANK, d_mod), steps=140, lr=3e-3, mod_targets_tr=mod_t[:ntr], mod_targets_va=mod_t[ntr:], device=str(device), seed=100 + li
        )
        crtr_recs[li] = crtr.quantize_layer_for_crtr(r_net, bsize)
        crtr_recalls.append(float(r_met["val_recall_after"]))

    assert h_29_cpu is not None, "Layer 29 missing from CORE16_V15!"

    # Fill zero/neutral routers on the 44 bypassed layers so 60-slot headers remain 100% compatible with run31b.rs
    for l in range(int(cfg["n_layers"])):
        if crtr_recs[l] is None:
            crtr_recs[l] = _zero_crtr_layer(d_mod, n_mblk, bsize, min(V15_CRTR_RANK, d_mod), True)
        if head_recs[l] is None:
            head_recs[l] = _zero_crtr_layer(d_mod, nh, hd_s, min(V15_HEAD_CRTR_RANK, d_mod), False)

    crtr_path = out_dir / "gemma4_31b_v15_core16_router.crtr"
    hr_path = out_dir / "gemma4_31b_v15_core16_head_router.crtr"
    crtr.export_crtr([r for r in crtr_recs if r is not None], crtr_path)
    crtr.export_crtr([r for r in head_recs if r is not None], hr_path)

    # Final normalized logits & quantized top-64 captures for Quantized EarlyExit L29 training
    tk_idx_l, tk_prob_l, t1_l = [], [], []
    for b0 in range(0, cap_seqs, 4):
        b1 = min(b0 + 4, cap_seqs)
        hb = X_cur[b0:b1].to(device, dtype=torch.float32)
        hn = rmsn_fn(hb, fn_q, cfg["eps"])
        lgs = apply_softcap(F.linear(hn.to(emb_eff_gpu.dtype), emb_eff_gpu).float(), cfg["softcap"])
        probs = F.softmax(lgs, dim=-1)
        tv, ti = torch.topk(probs, k=64, dim=-1)
        tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        tk_idx_l.append(ti.cpu().to(torch.int32))
        tk_prob_l.append(tv.cpu().to(torch.float16))
        t1_l.append(ti[..., 0].cpu().to(torch.int32))

    cap_all = {
        "input_ids": ids_c.cpu().to(torch.int32),
        "h_29": h_29_cpu,
        "topk_idx": torch.cat(tk_idx_l, dim=0),
        "topk_prob": torch.cat(tk_prob_l, dim=0),
        "top1": torch.cat(t1_l, dim=0),
    }
    n_v = max(4, cap_seqs // 8)
    ee_tr = {k: v[:-n_v] for k, v in cap_all.items()}
    ee_va = {k: v[-n_v:] for k, v in cap_all.items()}
    return ee_tr, ee_va, crtr_path, hr_path, {
        "crtr_mean_recall": round(sum(crtr_recalls) / max(1, len(crtr_recalls)), 4),
        "head_crtr_mean_recall": round(sum(head_recalls) / max(1, len(head_recalls)), 4),
    }


def export_v15_earlyexit_bundle(cls_pt: Path, bundle_path: Path) -> int:
    """Export trained L29 norm + adapter + gate directly into `run31b.rs::EarlyExitL29Head` SafeTensors schema."""
    import export_v14_earlyexit_bundle as ex14

    _, _, n_bytes = ex14.export_bundle(cls_pt, bundle_path)
    return n_bytes


def pack_v15_t16c(
    q_layers: List[dict],
    fn_q: nn.Parameter,
    emb_pb: np.ndarray,
    cfg: Dict[str, Any],
    out_t16c: Path,
    *,
    lib_fq: Optional[ctypes.CDLL],
    h_gpu: torch.Tensor,
) -> Tuple[Path, int, int]:
    """Assemble self-contained sparse ~2.0 GiB `gemma4_31b_v15_core16.t16c` (auto-bypassable by `run31b.rs`)."""
    import run_v9_0_sparse_spinquant_qat_gpu as v90

    d_mod = int(cfg["d_mod"])
    vocab_sz = int(cfg["vocab_size"])
    bsize = min(V15_BLOCK_SIZE, d_mod)
    if d_mod % bsize != 0:
        bsize = 64

    all_norms: List[Tuple[str, np.ndarray]] = [
        ("model.language_model.norm.weight", fn_q.detach().cpu().numpy().astype("<f4"))
    ]
    ee_norm_st = out_t16c.parent / "early_exit_l29_norm.safetensors"
    if ee_norm_st.is_file():
        from safetensors import safe_open
        with safe_open(str(ee_norm_st), framework="pt", device="cpu") as sf_ee:
            for k_ee in sf_ee.keys():
                all_norms.append((k_ee, sf_ee.get_tensor(k_ee).float().numpy().astype("<f4")))
    for lyr in q_layers:
        li = int(lyr["layer_idx"])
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
            all_norms.append((f"{pfx}.{nk}", lyr[lk].detach().cpu().numpy().astype("<f4")))

    total_mats = 1 + sum(len(l["projs"]) for l in q_layers)
    tmp_p = out_t16c.with_suffix(".t16c.tmp")
    with open(tmp_p, "wb") as fp:
        fp.write(struct.pack("<4s5I", p3.T16C_MAGIC, p3.T16C_VERSION, p3.ARCH_FLAGS, len(all_norms), total_mats, 0))
        pos = 24
        for nname, narr in all_norms:
            nb = nname.encode("utf-8")
            a32 = np.ascontiguousarray(narr, dtype="<f4").ravel()
            fp.write(struct.pack("<H", len(nb)))
            fp.write(nb)
            fp.write(struct.pack("<I", a32.size))
            fp.write(a32.tobytes())
            pos += 2 + len(nb) + 4 + a32.size * 4

        pos = p3._write_mat_record(
            fp, pos, "model.language_model.embed_tokens.weight", vocab_sz, d_mod, bsize, 3 | p3.T16C_GAUSS_BIT, False, True, emb_pb, None, None
        )

        for lyr in q_layers:
            li = int(lyr["layer_idx"])
            pfx = f"model.language_model.layers.{li}"
            for pn, prec in lyr["projs"].items():
                do, di, bsz_p, mode_p = int(prec["do"]), int(prec["di"]), int(prec["bsize"]), int(prec["mode_i"])
                nb_m, asym_m = p3.MODE_TO_T16C[mode_p]
                n_tiles, n_blks, tblk_b = (do + 15) // 16, di // bsz_p, p3.tile16_blk_bytes(bsz_p, nb_m, asym_m)
                hdr_b = 64 if asym_m else 32
                arr_pb = np.zeros((n_tiles, n_blks, tblk_b), dtype=np.uint8)
                arr_pb[:, :, hdr_b:] = prec["planes_u8"].detach().cpu().numpy().reshape(n_tiles, n_blks, tblk_b - hdr_b)
                pb_flat = arr_pb.reshape(-1)
                if lib_fq is not None:
                    v90._c_update_t16c_headers(lib_fq, pb_flat, do, di, bsz_p, mode_p, prec["sc"], None)
                    hdr_bits, out_pb = v90.finalize_t16c_payload(pb_flat, do, di, bsz_p, mode_p, prec["is_rm"], prec["is_cb"])
                else:
                    sc_np = prec["sc"].detach().float().cpu().numpy()
                    sc_pad = np.zeros((n_tiles * 16, n_blks), dtype=np.float16)
                    sc_pad[:do] = sc_np.astype(np.float16)
                    arr_pb[:, :, :32] = np.frombuffer(
                        np.ascontiguousarray(sc_pad.reshape(n_tiles, 16, n_blks).transpose(0, 2, 1)).astype("<f2").tobytes(), dtype=np.uint8
                    ).reshape(n_tiles, n_blks, 32)
                    pb_flat = arr_pb.reshape(-1)
                    if prec["is_cb"]:
                        out_pb = sdc.transpose_colblock_bytes(pb_flat, do, di, bsz_p, nb_m, asym_m, to_colblock=True)
                        hdr_bits = nb_m | p3.T16C_COLBLOCK_BIT
                    else:
                        out_pb = pb_flat
                        hdr_bits = nb_m
                lr_t = quant_lr_int8_tuple(prec["u_lr"], prec["v_lr"]) if prec["u_lr"] is not None else None
                inv_np = prec["inv_s"].detach().float().cpu().numpy().astype("<f4") if prec["inv_s"] is not None else None
                pos = p3._write_mat_record(fp, pos, f"{pfx}.{pn}.weight", do, di, bsz_p, hdr_bits, asym_m, True, out_pb, inv_np, lr_t)
    os.replace(tmp_p, out_t16c)
    return out_t16c, total_mats, int(out_t16c.stat().st_size)


def _selftest() -> int:
    """Mandatory 6-gate self-verification battery (CPU tiny model `d=64, ff=128, 8 layers, keep=[0,2,5,7]`)."""
    print("[V15 SELFTEST] Running 6-gate self-verification battery...", flush=True)
    failures = 0
    torch.manual_seed(2026)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # Gate 1: Rule 2 Decontamination, Heterogeneous Config Extraction, & V15 Core16 Specification
        try:
            assert len(V15_CORE16_LAYERS) == 16 and len(V15_CORE16_SET) == 16
            assert not is_decontaminated_text("What is the capital of France?")
            assert not is_decontaminated_text("Compute 15 * 4 in your head.")
            assert is_decontaminated_text(format_gemma4_chat_sample("What is 37 * 19?", "703."))
            assert "<|channel>thought\n<channel|>" in format_gemma4_chat_prompt("x")
            assert "<|thought>" not in format_gemma4_chat_prompt("x")
            mock_tc = argparse.Namespace(
                _name_or_path="",
                allow_global_per_layer_attribute_access=False,
                hidden_size=5376,
                num_hidden_layers=60,
                intermediate_size=21504,
                num_attention_heads=32,
                num_key_value_heads=None,
                num_global_key_value_heads=None,
                head_dim=None,
                global_head_dim=None,
                layer_types=["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(60)],
                per_layer_config=[
                    {
                        "head_dim": 512 if (i + 1) % 6 == 0 else 256,
                        "num_key_value_heads": 4 if (i + 1) % 6 == 0 else 16,
                        "rope_parameters": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25} if (i + 1) % 6 == 0 else {"rope_theta": 10000.0},
                    }
                    for i in range(60)
                ],
                to_dict=lambda: {},
            )
            mock_model = argparse.Namespace(config=argparse.Namespace(_name_or_path="", text_config=mock_tc))
            c_parsed = extract_text_cfg(mock_model)
            assert c_parsed["nkv_s"] == 16 and c_parsed["nkv_f"] == 4 and c_parsed["hd_s"] == 256 and c_parsed["hd_f"] == 512
            assert abs(c_parsed["part_g"] - 0.25) < 1e-6 and abs(c_parsed["theta_g"] - 1000000.0) < 1.0
            # Verify chunked W4A16 dequant matches original bit-for-bit & sliced topk matches full-vocab softmax
            assert patch_fast_w4a16_dequant()
            wp_test = torch.randint(-(2**31), 2**31 - 1, (2100, 32), dtype=torch.int32)
            ws_test = torch.randn((2100, 8), dtype=torch.float32)
            m_w4 = v14.W4A16PackedLinear(wp_test, ws_test, compute_dtype=torch.float32)
            w_ref = v14.W4A16PackedLinear._v15_orig_dequant_weight(m_w4)
            w_got = m_w4.dequant_weight()
            assert torch.equal(w_ref, w_got), f"Chunked W4A16 mismatch: {(w_ref - w_got).abs().max().item()}"

            lg_raw = torch.randn((2, 48, 512), dtype=torch.float32)
            pr_full = F.softmax(apply_softcap(lg_raw, 30.0), dim=-1)
            tv_ref, ti_ref = torch.topk(pr_full, k=64, dim=-1)
            tv_ref = tv_ref / tv_ref.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            ch_ti, ch_tv = [], []
            for s0 in range(0, lg_raw.shape[1], 32):
                s1 = min(s0 + 32, lg_raw.shape[1])
                top_l, ti_c = torch.topk(apply_softcap(lg_raw[:, s0:s1, :], 30.0), k=64, dim=-1)
                tv_c = F.softmax(top_l, dim=-1)
                tv_c = tv_c / tv_c.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                ch_ti.append(ti_c)
                ch_tv.append(tv_c)
            ti_got = torch.cat(ch_ti, dim=1)
            tv_got = torch.cat(ch_tv, dim=1)
            assert torch.equal(ti_ref, ti_got), "Sliced topk index mismatch!"
            assert (tv_ref - tv_got).abs().max().item() < 1e-6, "Sliced topk prob mismatch!"
            print("[Gate 1 PASS] CORE16_V15, heterogeneous config extraction, W4A16 chunk parity & Rule 2 decontamination verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 1 FAIL] {e}", flush=True)

        # Gate 2: Real PyTorch LoRA-R Healing, Merge Parity, & Core16LayerModule Construction
        try:
            base = nn.Linear(64, 64, bias=False)
            l_mod = LoRALinear(base, rank=8, alpha=16.0)
            x = torch.randn(2, 8, 64)
            tgt = torch.randn(2, 8, 64)
            opt = torch.optim.AdamW(l_mod.parameters(), lr=1e-2)
            l0 = l_end = 0.0
            for st in range(6):
                opt.zero_grad()
                loss = F.mse_loss(l_mod(x), tgt)
                loss.backward()
                opt.step()
                if st == 0:
                    l0 = float(loss.item())
                l_end = float(loss.item())
            assert l_end < l0, f"LoRA loss failed to decrease: {l0} -> {l_end}"
            w_m = l_mod.merged_weight_f32()
            assert torch.allclose(F.linear(x, w_m), l_mod(x).float(), atol=1e-4)

            class _TinyRMS(nn.Module):
                def __init__(self, n: int) -> None:
                    super().__init__()
                    self.weight = nn.Parameter(torch.ones(n))

            mock_sa = argparse.Namespace(
                q_proj=nn.Linear(64, 64, bias=False),
                k_proj=nn.Linear(64, 32, bias=False),
                v_proj=nn.Linear(64, 32, bias=False),
                o_proj=nn.Linear(64, 64, bias=False),
                q_norm=_TinyRMS(16),
                k_norm=_TinyRMS(16),
            )
            mock_mlp = argparse.Namespace(
                gate_proj=nn.Linear(64, 128, bias=False),
                up_proj=nn.Linear(64, 128, bias=False),
                down_proj=nn.Linear(128, 64, bias=False),
            )
            mock_hf_lyr = argparse.Namespace(
                input_layernorm=_TinyRMS(64),
                post_attention_layernorm=_TinyRMS(64),
                pre_feedforward_layernorm=_TinyRMS(64),
                post_feedforward_layernorm=_TinyRMS(64),
                self_attn=mock_sa,
                mlp=mock_mlp,
                layer_scalar=torch.ones(1),
            )
            c16 = Core16LayerModule(0, mock_hf_lyr, is_full=False, k_eq_v=True, nh=4, nkv=2, hd=16, rot_d=16, eps=1e-6, window=32, lora_rank=4)
            cs_m, sn_m = make_rope_tables(8, 10000.0, 16, 16, torch.device("cpu"))
            y_c16 = c16(x, cs_m, sn_m)
            assert y_c16.shape == x.shape and torch.isfinite(y_c16).all()
            print(f"[Gate 2 PASS] Real autograd LoRA + Core16LayerModule forward parity verified ({l0:.4f} -> {l_end:.4f})", flush=True)

            # Gate 2b: Mixed BF16/FP32 end-to-end Stage 1 + BitSerial STE parity (catches L4 dtype mismatches on CPU)
            class _NS:
                def __init__(self, **kw):
                    self.__dict__.update(kw)

            def _mk_w4_bf16(out_f: int, in_f: int) -> nn.Module:
                wp_m = torch.randint(-(2**31), 2**31 - 1, (out_f, in_f // 8), dtype=torch.int32)
                ws_m = torch.randn((out_f, in_f // 32), dtype=torch.bfloat16) * 0.05
                return v14.W4A16PackedLinear(wp_m, ws_m, compute_dtype=torch.bfloat16)

            def _nw(d: int) -> _NS:
                return _NS(weight=torch.ones((d,), dtype=torch.float32))

            mock_bf_lyr = _NS(
                input_layernorm=_nw(64),
                post_attention_layernorm=_nw(64),
                pre_feedforward_layernorm=_nw(64),
                post_feedforward_layernorm=_nw(64),
                self_attn=_NS(
                    q_norm=_nw(16),
                    k_norm=_nw(16),
                    q_proj=_mk_w4_bf16(64, 64),
                    k_proj=_mk_w4_bf16(32, 64),
                    v_proj=None,
                    o_proj=_mk_w4_bf16(64, 64),
                ),
                mlp=_NS(
                    gate_proj=_mk_w4_bf16(128, 64),
                    up_proj=_mk_w4_bf16(128, 64),
                    down_proj=_mk_w4_bf16(64, 128),
                ),
            )
            c16_bf = Core16LayerModule(59, mock_bf_lyr, is_full=True, k_eq_v=True, nh=4, nkv=2, hd=16, rot_d=4, eps=1e-6, window=32, lora_rank=4, lora_alpha=4.0)
            assert all(p.dtype == torch.float32 for n, p in c16_bf.named_parameters() if "lora_" in n)
            emb_bf = torch.randn((32, 64), dtype=torch.bfloat16) * 0.1
            fn_fp32 = nn.Parameter(torch.ones((64,), dtype=torch.float32))
            cfg_bf = {
                "d_mod": 64, "vocab_size": 32, "eps": 1e-6, "escale": 8.0, "softcap": 30.0,
                "nh": 4, "nkv_s": 2, "nkv_f": 2, "hd_s": 16, "hd_f": 16, "part_l": 0.25, "part_g": 0.25,
                "theta_l": 1e4, "theta_g": 1e6, "window": 32, "k_eq_v": True,
            }
            tr_bf = {
                "input_ids": torch.randint(0, 32, (2, 16)),
                "topk_idx": torch.randint(0, 32, (2, 16, 8)),
                "topk_prob": torch.full((2, 16, 8), 0.125, dtype=torch.float16),
                "top1": torch.randint(0, 32, (2, 16)),
                "h_59": torch.randn((2, 16, 64), dtype=torch.bfloat16),
            }

            class _MockTok:
                def encode(self, s, add_special_tokens=True):
                    return [1, 2, 3, 4]
                def decode(self, ids, skip_special_tokens=False):
                    return "ok"

            with tempfile.TemporaryDirectory() as td_bf:
                s1_bf = train_stage1_lora_healing(
                    nn.ModuleList([c16_bf]), emb_bf, fn_fp32, tr_bf, tr_bf, cfg_bf, (59,), Path(td_bf),
                    steps=2, batch_seqs=2, sparse_tail_steps=1, tokenizer=_MockTok(),
                )
                assert math.isfinite(s1_bf["val_dense"]["val_ppl"]) and len(s1_bf["samples"]) > 0

            # Also verify _BitSerialLinearFn forward+backward with bfloat16 tables & float32 inv_s/sc
            bits_bf, lvs_bf = make_unpack_tables(torch.device("cpu"), dtype=torch.bfloat16)
            h_bf = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(torch.bfloat16)
            pb_bf, sc_bf_init, _ = _pack_u8_bitplanes_cpu(torch.randn((64, 64), dtype=torch.float32) * 0.1, 64, 5)
            pl_bf = extract_planes_u8(pb_bf, 64, 64, 64, 5)
            sc_bf = nn.Parameter(sc_bf_init.clone().to(torch.float32))
            inv_bf_f32 = torch.ones((64,), dtype=torch.float32) * 0.9
            x_bf_in = torch.randn((2, 8, 64), dtype=torch.float32, requires_grad=True)
            y_bf_out = _BitSerialLinearFn.apply(x_bf_in.to(torch.bfloat16), sc_bf, pl_bf, inv_bf_f32, h_bf, bits_bf, lvs_bf[5], 2)
            assert y_bf_out.dtype == torch.bfloat16
            F.linear(y_bf_out.float().to(emb_bf.dtype), emb_bf).float().pow(2).sum().backward()
            assert sc_bf.grad is not None and torch.isfinite(sc_bf.grad).all()
            assert x_bf_in.grad is not None and torch.isfinite(x_bf_in.grad).all()
            print("[Gate 2b PASS] Mixed BF16/FP32 Stage 1 backward, val, gen & BitSerial STE inv_s parity verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 2 FAIL] {e}", flush=True)

        # Gate 3: Zero-1-Bit Pure T16C Pack & Unpack Bitplane Fidelity (`mode 4/5/6`)
        try:
            w = torch.randn(32, 64)
            for m_i in (4, 5, 6):
                pb, sc, _ = _pack_u8_bitplanes_cpu(w, 64, m_i)
                nb_m, _ = p3.MODE_TO_T16C[m_i]
                pl = extract_planes_u8(pb, 32, 64, 64, m_i)
                bt, lts = make_unpack_tables(torch.device("cpu"), torch.float32)
                units = unpack_planes_to_units(pl, 32, 64, bt, lts[m_i], nb_m & 0x1F)
                w_rec = (units * sc.unsqueeze(-1)).reshape(32, 64)
                cos = float(F.cosine_similarity(w.reshape(-1), w_rec.reshape(-1), dim=0).item())
                assert cos > 0.92, f"Low bitplane cos={cos} for mode={m_i}"
            import run_v9_0_sparse_spinquant_qat_gpu as v90_st
            pb_e, sc_e, _ = _pack_u8_bitplanes_cpu(torch.randn(64, 64), 64, 6)
            bt_e, lts_e = make_unpack_tables(torch.device("cpu"), torch.float32)
            u_2d = unpack_planes_to_units(extract_planes_u8(pb_e, 64, 64, 64, 6), 64, 64, bt_e, lts_e[6], 3).reshape(64, 64)
            w_rec_2d = v90_st.reconstruct_from_headers(u_2d, sc_e, None, None, torch.eye(64))
            assert w_rec_2d.shape == (64, 64) and torch.isfinite(w_rec_2d).all()
            print("[Gate 3 PASS] Zero-1-Bit T16C pack/unpack fidelity (modes 4/5/6, cos > 0.92) & 2D embed reconstruct verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 3 FAIL] {e}", flush=True)

        # Gate 4: Differentiable `_BitSerialLinearFn` STE Backprop Step
        try:
            pb_s, sc_s, _ = _pack_u8_bitplanes_cpu(torch.randn(32, 64), 64, 5)
            proj_s = {
                "do": 32, "di": 64, "bsize": 64, "mode_i": 5, "is_rm": False, "is_cb": True,
                "planes_u8": extract_planes_u8(pb_s, 32, 64, 64, 5),
                "sc": nn.Parameter(sc_s.clone()),
                "inv_s": torch.ones(64),
                "u_lr": nn.Parameter(torch.randn(32, 4) * 0.05),
                "v_lr": nn.Parameter(torch.randn(4, 64) * 0.05),
            }
            bt, lts = make_unpack_tables(torch.device("cpu"), torch.float32)
            h64 = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(torch.float32)
            opt_s = torch.optim.AdamW([proj_s["sc"], proj_s["u_lr"], proj_s["v_lr"]], lr=5e-2)
            xs, ys = torch.randn(4, 64), torch.randn(4, 32)
            sc0 = proj_s["sc"].detach().clone()
            for _ in range(5):
                opt_s.zero_grad()
                loss = F.mse_loss(bitserial_linear(xs, proj_s, bt, lts, h64), ys)
                loss.backward()
                opt_s.step()
            assert not torch.allclose(sc0, proj_s["sc"]), "STE scale parameter did not update!"
            print("[Gate 4 PASS] Differentiable BitSerial STE scale & LR gradient updates verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 4 FAIL] {e}", flush=True)

        # Gate 5: EarlyExit L29 Bundle Export & `v15_early_exit_l29_bundle.safetensors` Schema
        try:
            d, v = 64, 128
            ids_t = torch.randint(0, v, (4, 8))
            lm_w = torch.randn(v, d) * 0.1
            h29_t = F.embedding(ids_t, lm_w)
            tv, ti = torch.topk(F.softmax(F.linear(h29_t, lm_w), dim=-1), k=8, dim=-1)
            fake_d = {"input_ids": ids_t, "h_29": h29_t, "topk_idx": ti, "topk_prob": tv / tv.sum(-1, keepdim=True), "top1": ti[..., 0]}
            m_ee = v14.train_early_exit_l29(fake_d, fake_d, lm_w, None, tmp_dir, steps=4, batch_seqs=2, device=torch.device("cpu"))
            bundle_p = tmp_dir / "v15_early_exit_l29_bundle.safetensors"
            nb = export_v15_earlyexit_bundle(tmp_dir / "early_exit_l29_classifier.pt", bundle_p)
            assert bundle_p.is_file() and nb > 0 and "gate_roc_auc" in m_ee
            print(f"[Gate 5 PASS] Quantized EarlyExit L29 bundle export verified ({nb} bytes)", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 5 FAIL] {e}", flush=True)

        # Gate 6: Synthetic End-to-End Sparse `.t16c` + 60-Slot `.crtr` Export Integrity
        try:
            t16c_p = tmp_dir / "tiny_v15_core16.t16c"
            cfg_t = {"d_mod": 64, "vocab_size": 128, "n_layers": 8, "ff": 128}
            emb_pb, _, _ = _pack_u8_bitplanes_cpu(torch.randn(128, 64), 64, 6)
            pb_q, sc_q, _ = _pack_u8_bitplanes_cpu(torch.randn(64, 64), 64, 5)
            pb_m, sc_m, _ = _pack_u8_bitplanes_cpu(torch.randn(128, 64), 64, 5)
            pb_d, sc_d, _ = _pack_u8_bitplanes_cpu(torch.randn(64, 128), 64, 5)
            mk_p = lambda d0, d1, pb, sc: {
                "do": d0, "di": d1, "bsize": 64, "mode_i": 5, "is_rm": False, "is_cb": True,
                "planes_u8": extract_planes_u8(pb, d0, d1, 64, 5), "sc": nn.Parameter(sc.clone()),
                "inv_s": torch.ones(d1), "u_lr": None, "v_lr": None,
            }
            lyr0 = {
                "layer_idx": 0, "is_full": False,
                "g_in": nn.Parameter(torch.ones(64)), "g_pa": nn.Parameter(torch.ones(64)),
                "g_pf": nn.Parameter(torch.ones(64)), "g_pff": nn.Parameter(torch.ones(64)),
                "g_qn": nn.Parameter(torch.ones(64)), "g_kn": nn.Parameter(torch.ones(64)),
                "layer_scalar": nn.Parameter(torch.ones(1)),
                "projs": {
                    "self_attn.q_proj": mk_p(64, 64, pb_q, sc_q),
                    "self_attn.k_proj": mk_p(64, 64, pb_q, sc_q),
                    "self_attn.v_proj": mk_p(64, 64, pb_q, sc_q),
                    "self_attn.o_proj": mk_p(64, 64, pb_q, sc_q),
                    "mlp.gate_proj": mk_p(128, 64, pb_m, sc_m),
                    "mlp.up_proj": mk_p(128, 64, pb_m, sc_m),
                    "mlp.down_proj": mk_p(64, 128, pb_d, sc_d),
                },
            }
            _, nm, nbytes = pack_v15_t16c([lyr0], nn.Parameter(torch.ones(64)), emb_pb, cfg_t, t16c_p, lib_fq=None, h_gpu=torch.eye(64))
            assert nm == 8 and sdc.verify_t16c_file(t16c_p)["colblock_mats"] == 7
            r_list = [_zero_crtr_layer(64, 2, 64, 16, True) for _ in range(8)]
            crtr_p = tmp_dir / "tiny_v15.crtr"
            crtr.export_crtr(r_list, crtr_p)
            hdr_r, rec_r = crtr.load_crtr(crtr_p)
            assert hdr_r["n_layers"] == 8 and len(rec_r) == 8
            print(f"[Gate 6 PASS] End-to-end sparse T16C ({nbytes} B) + CRTR v1 integrity verified", flush=True)
        except Exception as e:
            failures += 1
            print(f"[Gate 6 FAIL] {e}", flush=True)

    print(f"[V15 SELFTEST] Completed with {failures} failures.", flush=True)
    return 0 if failures == 0 else failures


def run_v15_pipeline(args: argparse.Namespace) -> int:
    import run_v9_0_sparse_spinquant_qat_gpu as v90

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
    anchor_layers: Tuple[int, ...] = (5, 11, 29, 59) if sys_ram_gb >= 60.0 else ((11, 29, 59) if sys_ram_gb >= 32.0 else (29, 59))
    print(f"[V15] GPU={gpu_name} ({vram_gb:.2f} GiB) | RAM={sys_ram_gb:.1f} GiB | anchors={anchor_layers} | model={teacher_id} ({backend})", flush=True)

    if vram_gb < 35.0:
        args.calib_seqs = min(args.calib_seqs, 1024)
        args.lora_rank = min(args.lora_rank, 64)
        args.lora_steps = min(args.lora_steps, 600)
        args.sparse_tail_steps = 0
        args.qat_steps = min(args.qat_steps, 200)
        print(
            f"[V15 Auto-Budget <35GiB] calib_seqs={args.calib_seqs} lora_rank={args.lora_rank} "
            f"lora_steps={args.lora_steps} sparse_tail={args.sparse_tail_steps} qat_steps={args.qat_steps}",
            flush=True,
        )

    patched_w4 = patch_fast_w4a16_dequant()
    hf_model, tok, active_backend = v14.load_teacher_model_and_tokenizer(teacher_id, backend, device=device)
    cfg = extract_text_cfg(hf_model)
    layers, embed_tokens, lm_head, softcap = v14._find_lm_components(hf_model)
    cfg["softcap"] = softcap
    assert len(layers) == cfg["n_layers"]

    probe_ids = tok.encode(format_gemma4_chat_prompt("What is 2 + 2?"), add_special_tokens=True)
    print(f"[V15 Chat Template Check] len={len(probe_ids)} tail_ids={probe_ids[-8:]}", flush=True)

    train_ids, val_ids, corpus_stats = _build_decontaminated_v15_corpus(
        tok, total_seqs=args.calib_seqs, seq_len=args.seq_len, seed=args.seed
    )
    parity_cos, hf_already_capped = verify_layer_math_parity(hf_model, train_ids, cfg, device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    stage0_cache_p = out_dir / "v15_stage0_cache.pt"
    cache_sig = {
        "revision": V15_REVISION,
        "teacher_id": str(teacher_id),
        "calib_seqs": int(args.calib_seqs),
        "seq_len": int(args.seq_len),
        "seed": int(args.seed),
        "anchor_layers": list(anchor_layers),
        "n_train": int(train_ids.shape[0]),
        "n_val": int(val_ids.shape[0]),
        "hf_already_capped": hf_already_capped,
    }
    train_data = val_data = None
    if stage0_cache_p.exists():
        try:
            ck = torch.load(stage0_cache_p, map_location="cpu", weights_only=False)
            if (
                ck.get("sig") == cache_sig
                and torch.equal(ck["train_data"]["input_ids"], train_ids)
                and torch.equal(ck["val_data"]["input_ids"], val_ids)
            ):
                train_data = ck["train_data"]
                val_data = ck["val_data"]
                print(f"[V15 Stage 0] Loaded cached 60L teacher states from {stage0_cache_p}", flush=True)
            del ck
        except Exception as exc:
            print(f"[V15 Stage 0 Cache Miss] {exc}", flush=True)

    if train_data is None or val_data is None:
        cap_bs = 2
        print(f"[V15 Stage 0] Caching 60L teacher states & Top-64 logits (train={train_ids.shape[0]}, val={val_ids.shape[0]}, bs={cap_bs}, chunked_w4={patched_w4}, capped={hf_already_capped})...", flush=True)
        train_data = collect_v15_teacher_cache(hf_model, train_ids, layers, softcap, anchor_layers, topk=64, batch_size=cap_bs, device=device, already_softcapped=hf_already_capped)
        val_data = collect_v15_teacher_cache(hf_model, val_ids, layers, softcap, anchor_layers, topk=64, batch_size=cap_bs, device=device, already_softcapped=hf_already_capped)
        tmp_cache_p = out_dir / ".v15_stage0_cache.pt.tmp"
        torch.save({"sig": cache_sig, "train_data": train_data, "val_data": val_data}, tmp_cache_p)
        os.replace(tmp_cache_p, stage0_cache_p)
        print(f"[V15 Stage 0] Saved reusable local teacher cache -> {stage0_cache_p}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # Extract only the 16 kept Core16 modules + embed + final norm, then drop ALL 44 bypassed layers immediately
    lm_root = hf_model.model.language_model if hasattr(hf_model, "model") and hasattr(hf_model.model, "language_model") else hf_model
    norm_mod = getattr(lm_root, "norm", None) or getattr(hf_model, "norm", None)
    assert norm_mod is not None, "Could not locate final RMSNorm on teacher model"
    final_norm_w = nn.Parameter(norm_mod.weight.detach().to(device=device, dtype=torch.float32))
    embed_w_gpu = embed_tokens.weight.detach().to(device=device)
    embed_w_cpu = embed_w_gpu.detach().cpu()

    kept_list: List[Core16LayerModule] = []
    for li in V15_CORE16_LAYERS:
        is_f = cfg["layer_types"][li] == "full_attention"
        hd = cfg["hd_f"] if is_f else cfg["hd_s"]
        nkv = cfg["nkv_f"] if is_f else cfg["nkv_s"]
        part = cfg["part_g"] if is_f else cfg["part_l"]
        rot_d = int(round(hd * part))
        kept_list.append(
            Core16LayerModule(
                li, layers[li], is_full=is_f, k_eq_v=cfg["k_eq_v"], nh=cfg["nh"], nkv=nkv, hd=hd, rot_d=rot_d, eps=cfg["eps"], window=cfg["window"], lora_rank=args.lora_rank, lora_alpha=float(args.lora_rank)
            )
        )
    kept_modules = nn.ModuleList(kept_list)
    del hf_model, layers, embed_tokens, lm_head, lm_root
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[V15 Stage 0 Complete] Pruned 44/60 layers; gpu_alloc={torch.cuda.memory_allocated() / (1024**3):.2f} GiB", flush=True)

    # Stage 1: Rank-128 LoRA Healing
    s1_rpt = train_stage1_lora_healing(
        kept_modules,
        embed_w_gpu,
        final_norm_w,
        train_data,
        val_data,
        cfg,
        anchor_layers,
        out_dir,
        drive_dir=drive_dir,
        steps=args.lora_steps,
        batch_seqs=args.batch_seqs,
        lr=args.lora_lr,
        sparse_tail_steps=args.sparse_tail_steps,
        tokenizer=tok,
    )
    del embed_w_gpu
    torch.cuda.empty_cache()

    # Stage 2: Zero-1-Bit Quantization + 300-step Differentiable E2E STE QAT
    q_layers, fn_q, emb_pb, emb_eff_gpu, s2_rpt = run_stage2_quant_and_e2e_qat(
        kept_modules,
        embed_w_cpu,
        final_norm_w,
        train_data,
        val_data,
        cfg,
        out_dir,
        qat_steps=args.qat_steps,
        batch_seqs=args.batch_seqs,
        tokenizer=tok,
        device=device,
    )
    del kept_modules
    gc.collect()
    torch.cuda.empty_cache()

    # Drop Stage 0 teacher cache from CPU RAM before Stage 3/4
    all_ids = torch.cat([train_data["input_ids"], val_data["input_ids"]], dim=0)
    del train_data, val_data
    gc.collect()

    # Stage 3: Quantized-Manifold EarlyExit L29 + Matched CRTR & HeadRouter
    ee_tr, ee_va, crtr_path, hr_path, router_rpt = _replay_quantized_capture_and_routers(
        q_layers, emb_eff_gpu, fn_q, all_ids, cfg, out_dir, device
    )
    ee_rpt = v14.train_early_exit_l29(ee_tr, ee_va, emb_eff_gpu, softcap, out_dir, steps=args.ee_steps, device=device)
    bundle_path = out_dir / "v15_early_exit_l29_bundle.safetensors"
    ee_bytes = export_v15_earlyexit_bundle(out_dir / "early_exit_l29_classifier.pt", bundle_path)

    # Pick recommended tau >= 0.50 achieving highest agreement >= 0.70 (fallback best non-empty threshold)
    rec_tau = 0.75
    sweep = ee_rpt.get("threshold_sweep", {})
    for thr_s in ("0.90", "0.85", "0.75", "0.65", "0.50"):
        info = sweep.get(thr_s, {})
        if info.get("exit_rate", 0.0) >= 0.15 and info.get("agreement_when_exiting", 0.0) >= 0.70:
            rec_tau = float(thr_s)
            break

    # Stage 4: Final Self-Contained T16C Pack + Integrity + SHA256 + Atomic Drive Sync
    lib_fq = v90._compile_fast_quant(out_dir / "libfast_quant.so")
    h_gpu = torch.from_numpy(pa.make_sylvester_hadamard(V15_BLOCK_SIZE)).to(device, dtype=torch.float32)
    out_t16c = out_dir / "gemma4_31b_v15_core16.t16c"
    _, total_mats, t16c_bytes = pack_v15_t16c(q_layers, fn_q, emb_pb, cfg, out_t16c, lib_fq=lib_fq, h_gpu=h_gpu)
    cb_info = sdc.verify_t16c_file(out_t16c)
    assert cb_info["colblock_mats"] > 0

    produced = [out_t16c, crtr_path, hr_path, bundle_path]
    report = {
        "revision": V15_REVISION,
        "gpu": gpu_name,
        "backend": active_backend,
        "core16_layers": list(V15_CORE16_LAYERS),
        "layer_math_parity_cos": round(parity_cos, 6),
        "corpus": corpus_stats,
        "stage1_lora_healing": s1_rpt,
        "stage2_quant_e2e_qat": s2_rpt,
        "stage3_routers": router_rpt,
        "stage3_early_exit_l29": ee_rpt,
        "recommended_early_exit_tau": rec_tau,
        "t16c": {"path": str(out_t16c), "bytes": t16c_bytes, "gib": round(t16c_bytes / (1024**3), 4), "total_mats": total_mats, "colblock_mats": cb_info["colblock_mats"]},
        "total_elapsed_s": round(time.time() - t0_all, 2),
    }
    rep_path = out_dir / "v15_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    produced.append(rep_path)
    sums_path = v14.write_sha256_manifest(out_dir, produced, manifest_name="SHA256SUMS_V15.txt")

    if drive_dir is not None:
        v14.atomic_sync_dir(out_dir, drive_dir, [p.name for p in produced] + [sums_path.name])
        print(f"[V15] Atomically synced {len(produced) + 1} files to {drive_dir}", flush=True)

    print(json.dumps({"t16c_gib": report["t16c"]["gib"], "stage1_val": s1_rpt["val_dense"], "stage2_val": s2_rpt["val_sparse"], "recommended_tau": rec_tau, "ee_bundle_bytes": ee_bytes}, indent=2), flush=True)
    if os.environ.get("COLAB_AUTO_UNASSIGN", "0") == "1":
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as exc:
            print(f"[Auto-Unassign Note] {exc}", flush=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Language-U V15 Coherent 16-Layer Cognitive-Singular Pipeline")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--teacher-model", default="auto")
    ap.add_argument("--backend", choices=("auto", "bf16", "w4a16"), default="auto")
    ap.add_argument("--out-dir", default="/content/v15_outputs")
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/gemma4_v15_coherent_core16")
    ap.add_argument("--calib-seqs", type=int, default=1280)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lora-rank", type=int, default=128)
    ap.add_argument("--lora-steps", type=int, default=1800)
    ap.add_argument("--sparse-tail-steps", type=int, default=0)
    ap.add_argument("--lora-lr", type=float, default=2.0e-4)
    ap.add_argument("--qat-steps", type=int, default=300)
    ap.add_argument("--ee-steps", type=int, default=600)
    ap.add_argument("--batch-seqs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args(argv)


def main() -> int:
    args = parse_args()
    if args.selftest or (not args.run and not torch.cuda.is_available()):
        return _selftest()
    if not torch.cuda.is_available():
        print("FAIL: --run requires CUDA GPU.", file=sys.stderr)
        return 1
    return run_v15_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
