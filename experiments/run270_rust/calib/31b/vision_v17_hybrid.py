#!/usr/bin/env python3
"""Hybrid 4b_lloyd+SVD12 / Q8 Vision Tower quantizer & decoder for Gemma 4 V17."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import pack_assistant_t16c as pa
import pack_t16c_v3 as p3


@torch.no_grad()
def pack_q8_sym_fwht_gpu(
    w_t: torch.Tensor,
    bsize: int,
    h_gpu: torch.Tensor,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Pack `[d_out, d_in]` as FWHT-rotated symmetric INT8 Tile-16 (`n_bits=8, is_asym=False`)."""
    do, di = int(w_t.shape[0]), int(w_t.shape[1])
    if di % bsize != 0 or bsize % 8 != 0:
        raise ValueError(f"Invalid dims ({do}, {di}) for bsize={bsize}")
    pad_rows = (16 - (do % 16)) % 16
    w_dev = w_t.to(device=h_gpu.device, dtype=torch.float32)
    w_work = F.pad(w_dev, (0, 0, 0, pad_rows)) if pad_rows > 0 else w_dev
    n_tiles, n_blks = int(w_work.shape[0]) // 16, di // bsize
    w_blk = w_work.reshape(n_tiles, 16, n_blks, bsize) @ h_gpu.float()

    max_a = w_blk.abs().amax(dim=-1, keepdim=True)
    nz = max_a > 0.0
    sc0_q = torch.where(nz, max_a / 127.0, 0.0).half().float()
    safe0 = torch.where(sc0_q > 0.0, sc0_q, 1.0)
    q0 = torch.where(sc0_q > 0.0, torch.clamp(torch.round(w_blk / safe0), -127.0, 127.0), 0.0)
    err0 = (w_blk - sc0_q * q0).pow(2).sum(dim=-1, keepdim=True)

    denom = (q0 * q0).sum(dim=-1, keepdim=True)
    sc1 = torch.where((denom > 0.0) & nz, torch.clamp((w_blk * q0).sum(dim=-1, keepdim=True) / denom.clamp(min=1e-12), min=0.0), sc0_q)
    sc1_q = sc1.half().float()
    safe1 = torch.where(sc1_q > 0.0, sc1_q, 1.0)
    q1 = torch.where(sc1_q > 0.0, torch.clamp(torch.round(w_blk / safe1), -127.0, 127.0), 0.0)
    err1 = (w_blk - sc1_q * q1).pow(2).sum(dim=-1, keepdim=True)

    choose_1 = err1 < err0
    sc_best = torch.where(choose_1, sc1_q, sc0_q)
    q_final = torch.where(choose_1, q1, q0)

    hdr_b = np.ascontiguousarray(sc_best.squeeze(-1).cpu().numpy().transpose(0, 2, 1), dtype="<f2").view(np.uint8).reshape(n_tiles, n_blks, 32)
    q_i8 = q_final.to(torch.int8).cpu().numpy()
    q_b = np.ascontiguousarray(q_i8.view(np.uint8).transpose(0, 2, 3, 1), dtype=np.uint8).reshape(n_tiles, n_blks, bsize * 16)
    full = np.concatenate([hdr_b, q_b], axis=-1)
    exp_b = p3.expected_tile16_bytes(do, di, bsize, 8, False)
    if full.size != exp_b:
        raise AssertionError(f"Q8 packed size {full.size} != expected {exp_b}")
    w_rec = ((sc_best * q_final) @ h_gpu.float()).reshape(n_tiles * 16, di)[:do]
    return np.ascontiguousarray(full.reshape(-1), dtype=np.uint8), w_rec.cpu()


@torch.no_grad()
def pack_4b_lloyd_svd_fwht_gpu(
    w_t: torch.Tensor,
    bsize: int,
    h_gpu: torch.Tensor,
    lr_rank: int = 12,
) -> Tuple[np.ndarray, Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], torch.Tensor]:
    """Pack `[d_out, d_in]` as 4-bit Lloyd-Max FWHT Tile-16 (`n_bits=4`) + optional truncated SVD INT8."""
    do, di = int(w_t.shape[0]), int(w_t.shape[1])
    if di % bsize != 0 or bsize % 8 != 0:
        raise ValueError(f"Invalid dims ({do}, {di}) for bsize={bsize}")
    pad_rows = (16 - (do % 16)) % 16
    w_dev = w_t.to(device=h_gpu.device, dtype=torch.float32)
    w_work = F.pad(w_dev, (0, 0, 0, pad_rows)) if pad_rows > 0 else w_dev
    n_tiles, n_blks = int(w_work.shape[0]) // 16, di // bsize
    w_blk = w_work.reshape(n_tiles, 16, n_blks, bsize) @ h_gpu.float()

    amax = w_blk.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    sc0 = torch.where(nz, amax / 15.0, 0.0).half().float()
    q0 = torch.where(sc0 > 0.0, torch.clamp(torch.round((w_blk / torch.where(sc0 > 0.0, sc0, 1.0) + 15.0) * 0.5), 0.0, 15.0), 8.0)
    lvl0 = 2.0 * q0 - 15.0
    den0 = (lvl0 * lvl0).sum(dim=-1, keepdim=True)
    sc1 = torch.where((den0 > 0.0) & nz, torch.clamp((w_blk * lvl0).sum(dim=-1, keepdim=True) / den0.clamp(min=1e-12), min=0.0), sc0).half().float()
    q1 = torch.where(sc1 > 0.0, torch.clamp(torch.round((w_blk / torch.where(sc1 > 0.0, sc1, 1.0) + 15.0) * 0.5), 0.0, 15.0), 8.0)
    err0 = (w_blk - sc0 * lvl0).pow(2).sum(dim=-1, keepdim=True)
    err1 = (w_blk - sc1 * (2.0 * q1 - 15.0)).pow(2).sum(dim=-1, keepdim=True)
    use1 = err1 < err0
    sc_amax, q_amax, err_amax = torch.where(use1, sc1, sc0), torch.where(use1, q1, q0), torch.where(use1, err1, err0)

    std_b = torch.sqrt((w_blk * w_blk).mean(dim=-1, keepdim=True).clamp(min=0.0))
    sc_l = torch.where(std_b > 0.0, 0.175 * std_b, amax / 15.0)
    for _ in range(3):
        sc_lq = sc_l.half().float()
        ql = torch.where(sc_lq > 0.0, torch.clamp(torch.round((w_blk / torch.where(sc_lq > 0.0, sc_lq, 1.0) + 15.0) * 0.5), 0.0, 15.0), 8.0)
        ll = 2.0 * ql - 15.0
        dl = (ll * ll).sum(dim=-1, keepdim=True)
        sc_l = torch.where((dl > 0.0) & nz, torch.clamp((w_blk * ll).sum(dim=-1, keepdim=True) / dl.clamp(min=1e-12), min=0.0), sc_lq)
    sc_lq = sc_l.half().float()
    ql = torch.where(sc_lq > 0.0, torch.clamp(torch.round((w_blk / torch.where(sc_lq > 0.0, sc_lq, 1.0) + 15.0) * 0.5), 0.0, 15.0), 8.0)
    err_l = (w_blk - sc_lq * (2.0 * ql - 15.0)).pow(2).sum(dim=-1, keepdim=True)

    use_l = err_l < err_amax
    sc_best, q_final = torch.where(use_l, sc_lq, sc_amax), torch.where(use_l, ql, q_amax)

    hdr_b = np.ascontiguousarray(sc_best.squeeze(-1).cpu().numpy().transpose(0, 2, 1), dtype="<f2").view(np.uint8).reshape(n_tiles, n_blks, 32)
    bpr = bsize // 8
    q_bits = q_final.to(torch.uint8).cpu().numpy().reshape(n_tiles, 16, n_blks, bpr, 8)
    planes = [np.ascontiguousarray(np.packbits(((q_bits >> p) & 1).astype(np.uint8), axis=-1, bitorder="big")[..., 0].transpose(0, 2, 3, 1), dtype=np.uint8).reshape(n_tiles, n_blks, bpr * 16) for p in range(4)]
    full = np.concatenate([hdr_b, *planes], axis=-1)
    if full.size != p3.expected_tile16_bytes(do, di, bsize, 4, False):
        raise AssertionError(f"4b packed size {full.size} mismatch")

    w_4b = ((sc_best * (2.0 * q_final - 15.0)) @ h_gpu.float()).reshape(n_tiles * 16, di)[:do]
    lr_tuple, w_eff = None, w_4b
    if lr_rank > 0:
        res = w_dev - w_4b
        u_m, s_v, v_m = torch.svd_lowrank(res, q=min(lr_rank + 8, min(do, di)), niter=4)
        r = min(lr_rank, int(s_v.numel()))
        if r > 0:
            sr = torch.sqrt(s_v[:r].clamp(min=0.0))
            a_m, b_m = u_m[:, :r] * sr.unsqueeze(0), (v_m[:, :r] * sr.unsqueeze(0)).T
            su = (a_m.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            sv = (b_m.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
            ui8 = torch.clamp(torch.round(a_m / su.unsqueeze(1)), -127, 127).to(torch.int8)
            vi8 = torch.clamp(torch.round(b_m / sv.unsqueeze(1)), -127, 127).to(torch.int8)
            w_lr = (su.unsqueeze(1) * ui8.float()) @ (sv.unsqueeze(1) * vi8.float())
            if float((w_dev - (w_4b + w_lr)).norm().item()) < float(res.norm().item()):
                lr_tuple = (su.cpu().numpy().astype("<f4"), sv.cpu().numpy().astype("<f4"), ui8.cpu().numpy().astype(np.int8), vi8.cpu().numpy().astype(np.int8))
                w_eff = w_4b + w_lr
    return np.ascontiguousarray(full.reshape(-1), dtype=np.uint8), lr_tuple, w_eff.cpu()


@torch.no_grad()
def decode_vis_t16c_mat(
    pbytes: np.ndarray,
    do: int,
    di: int,
    bsize: int,
    n_bits: int,
    h_gpu: torch.Tensor,
    lr_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> torch.Tensor:
    """Exact standalone decoder matching `t16c.rs::decode_row` for `n_bits` in (4, 8)."""
    n_tiles, n_blks = (do + 15) // 16, di // bsize
    tblk_b = p3.tile16_blk_bytes(bsize, n_bits, False)
    arr = np.frombuffer(pbytes, dtype=np.uint8).reshape(n_tiles, n_blks, tblk_b)
    sc_f16 = np.frombuffer(np.ascontiguousarray(arr[:, :, :32]).tobytes(), dtype="<f2").reshape(n_tiles, n_blks, 16)
    sc = torch.from_numpy(np.ascontiguousarray(sc_f16.transpose(0, 2, 1)).reshape(n_tiles * 16, n_blks)[:do].astype(np.float32)).to(h_gpu.device)
    if n_bits == 8:
        q_np = np.ascontiguousarray(arr[:, :, 32:].reshape(n_tiles, n_blks, bsize, 16).transpose(0, 3, 1, 2)).view(np.int8).reshape(n_tiles * 16, n_blks, bsize)[:do]
        units = torch.from_numpy(q_np.astype(np.float32)).to(h_gpu.device)
    elif n_bits == 4:
        bpr, pb = bsize // 8, (bsize // 8) * 16
        units_np = np.zeros((do, n_blks, bsize), dtype=np.float32)
        for p in range(4):
            pa_arr = np.ascontiguousarray(arr[:, :, 32 + p * pb : 32 + (p + 1) * pb].reshape(n_tiles, n_blks, bpr, 16).transpose(0, 3, 1, 2)).reshape(n_tiles * 16, n_blks, bpr)[:do]
            bits = np.unpackbits(pa_arr, axis=-1, bitorder="big")
            units_np += np.where(bits != 0, 1.0, -1.0).astype(np.float32) * float(1 << p)
        units = torch.from_numpy(units_np).to(h_gpu.device)
    else:
        raise ValueError(f"Unsupported vision n_bits={n_bits}")
    w = ((units * sc.unsqueeze(-1)).reshape(-1, bsize) @ h_gpu.float()).reshape(do, di)
    if lr_tuple is not None:
        su_np, sv_np, ui8_np, vi8_np = lr_tuple
        dev = h_gpu.device
        su_t = torch.from_numpy(np.ascontiguousarray(su_np, dtype=np.float32)).to(dev)
        sv_t = torch.from_numpy(np.ascontiguousarray(sv_np, dtype=np.float32)).to(dev)
        u_t = torch.from_numpy(np.ascontiguousarray(ui8_np, dtype=np.int8)).to(dev).float()
        v_t = torch.from_numpy(np.ascontiguousarray(vi8_np, dtype=np.int8)).to(dev).float()
        w = w + (su_t.unsqueeze(1) * u_t) @ (sv_t.unsqueeze(1) * v_t)
    return w


@torch.no_grad()
def pack_vision_tower_hybrid(
    teacher_id: str,
    device: torch.device,
    load_key_map_fn: Any,
    read_tensor_fn: Any,
) -> Tuple[List[Tuple[str, np.ndarray]], List[Dict[str, Any]], Dict[str, Any]]:
    """Pack 27L Gemma 4 Vision Tower + `embed_vision` via adaptive `4b_lloyd+SVD12 / Q8`."""
    from huggingface_hub import snapshot_download
    from PIL import Image, ImageDraw
    from transformers import AutoConfig, Gemma4ImageProcessor
    from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel

    t0 = time.time()
    try:
        snap_dir = Path(snapshot_download(teacher_id, allow_patterns=["*.safetensors", "*.json"], local_files_only=True))
    except Exception:
        snap_dir = Path(snapshot_download(teacher_id, allow_patterns=["*.safetensors", "*.json"]))
    key_map = load_key_map_fn(snap_dir)
    in_k = "model.vision_tower.patch_embedder.input_proj.weight"
    if in_k not in key_map and (in_k + "_packed") not in key_map:
        raise FileNotFoundError(f"Vision tower weights not found in snapshot {snap_dir}")

    h64_gpu = torch.from_numpy(pa.make_sylvester_hadamard(64)).to(device=device, dtype=torch.float32)
    readers: Dict[Path, Any] = {}
    ref_sd: Dict[str, torch.Tensor] = {}
    try:
        for raw_k in sorted(key_map.keys()):
            if not (raw_k.startswith("model.vision_tower.") or raw_k.startswith("model.embed_vision.")):
                continue
            if raw_k.endswith(".weight_scale"):
                continue
            base_k = raw_k[: -len("_packed")] if raw_k.endswith(".weight_packed") else raw_k
            if base_k not in ref_sd:
                ref_sd[base_k] = read_tensor_fn(key_map, base_k, readers)
    finally:
        readers.clear()

    vis_norms: List[Tuple[str, np.ndarray]] = []
    for nk in ("model.vision_tower.std_bias", "model.vision_tower.std_scale"):
        if nk in ref_sd:
            vis_norms.append((nk, ref_sd[nk].numpy().astype("<f4")))
    for l in range(27):
        pfx = f"model.vision_tower.encoder.layers.{l}"
        for ns in ("input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"):
            vis_norms.append((f"{pfx}.{ns}", ref_sd[f"{pfx}.{ns}"].numpy().astype("<f4")))

    base_mats: List[Dict[str, Any]] = []
    base_qsd: Dict[str, torch.Tensor] = {k: v for k, v in ref_sd.items() if k in {n for n, _ in vis_norms}}
    pos_k = "model.vision_tower.patch_embedder.position_embedding_table"
    pos_t = ref_sd[pos_k]
    pb0, r0 = pack_q8_sym_fwht_gpu(pos_t[0], 64, h64_gpu)
    pb1, r1 = pack_q8_sym_fwht_gpu(pos_t[1], 64, h64_gpu)
    base_qsd[pos_k] = torch.stack([r0, r1], dim=0)
    for idx_p, pb_p, sh_p in ((0, pb0, pos_t[0].shape), (1, pb1, pos_t[1].shape)):
        base_mats.append({"name": f"{pos_k}.{idx_p}", "do": int(sh_p[0]), "di": int(sh_p[1]), "bsize": 64, "n_bits": 8, "is_asym": False, "is_cb": False, "has_fwht": True, "pbytes": pb_p, "inv_s": None, "lr_tuple": None})
    for fix_k in (in_k, "model.embed_vision.embedding_projection.weight"):
        pb_f, wr_f = pack_q8_sym_fwht_gpu(ref_sd[fix_k], 64, h64_gpu)
        base_qsd[fix_k] = wr_f
        base_mats.append({"name": fix_k, "do": int(ref_sd[fix_k].shape[0]), "di": int(ref_sd[fix_k].shape[1]), "bsize": 64, "n_bits": 8, "is_asym": False, "is_cb": False, "has_fwht": True, "pbytes": pb_f, "inv_s": None, "lr_tuple": None})

    try:
        full_cfg = AutoConfig.from_pretrained(str(snap_dir), local_files_only=True)
    except Exception:
        full_cfg = AutoConfig.from_pretrained(teacher_id)
    full_cfg.vision_config._attn_implementation = "sdpa"
    try:
        img_proc = Gemma4ImageProcessor.from_pretrained(str(snap_dir), local_files_only=True)
    except Exception:
        img_proc = Gemma4ImageProcessor.from_pretrained(teacher_id)
    eval_frames = []
    for idx in range(2):
        im = Image.new("RGB", (672, 672), (245, 248, 252))
        dr = ImageDraw.Draw(im)
        dr.text((20, 20), f"GEMMA4 V17 VISION PARITY FRAME {idx}", fill=(15, 20, 30))
        for b in range(24):
            dr.rectangle([20 + b * 25, 100 + ((idx * 37 + b * 19) % 240), 38 + b * 25, 420], fill=((b * 41) % 255, (b * 73) % 255, 180))
        eval_frames.append(im)
    inp_vis = img_proc(images=eval_frames, return_tensors="pt")
    pix, pos_ids = inp_vis["pixel_values"].to(device=device, dtype=torch.float32), inp_vis["image_position_ids"].to(device=device)

    def _run_vis(sd: Dict[str, torch.Tensor]) -> torch.Tensor:
        vt = Gemma4VisionModel(full_cfg.vision_config).to(device=device, dtype=torch.float32).eval()
        ev = Gemma4MultimodalEmbedder(full_cfg.vision_config, full_cfg.text_config).to(device=device, dtype=torch.float32).eval()
        vt.load_state_dict({k[len("model.vision_tower."):]: v for k, v in sd.items() if k.startswith("model.vision_tower.")}, strict=True)
        ev.load_state_dict({k[len("model.embed_vision."):]: v for k, v in sd.items() if k.startswith("model.embed_vision.")}, strict=True)
        proj = ev(vt(pixel_values=pix, pixel_position_ids=pos_ids).last_hidden_state).detach().float()
        del vt, ev
        return proj

    y_ref = _run_vis(ref_sd)
    layer_cache: Dict[Tuple[int, str], Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]] = {}

    def _get_layer(l_idx: int, mode_tag: str) -> Tuple[List[Dict[str, Any]], Dict[str, torch.Tensor]]:
        key = (l_idx, mode_tag)
        if key in layer_cache:
            return layer_cache[key]
        pfx = f"model.vision_tower.encoder.layers.{l_idx}"
        mats_l, qsd_l = [], {}
        for ms, pad_di in (
            ("self_attn.q_proj.linear.weight", None), ("self_attn.k_proj.linear.weight", None),
            ("self_attn.v_proj.linear.weight", None), ("self_attn.o_proj.linear.weight", None),
            ("mlp.gate_proj.linear.weight", None), ("mlp.up_proj.linear.weight", None),
            ("mlp.down_proj.linear.weight", 4352),
        ):
            mk = f"{pfx}.{ms}"
            alt_mk = f"{pfx}.{ms.replace('.linear.weight', '.weight')}"
            use_k = mk if mk in ref_sd else alt_mk
            wt = ref_sd[use_k]
            do, di_orig = int(wt.shape[0]), int(wt.shape[1])
            w_in = F.pad(wt, (0, pad_di - di_orig)) if (pad_di is not None and pad_di > di_orig) else wt
            if mode_tag == "q8":
                pb, w_rec = pack_q8_sym_fwht_gpu(w_in, 64, h64_gpu)
                nb, lr_t = 8, None
            else:
                pb, lr_t, w_rec = pack_4b_lloyd_svd_fwht_gpu(w_in, 64, h64_gpu, lr_rank=12)
                nb = 4
            mats_l.append({"name": mk, "do": do, "di": int(w_in.shape[1]), "bsize": 64, "n_bits": nb, "is_asym": False, "is_cb": False, "has_fwht": True, "pbytes": pb, "inv_s": None, "lr_tuple": lr_t})
            qsd_l[use_k] = w_rec[:, :di_orig].clone()
        layer_cache[key] = (mats_l, qsd_l)
        return mats_l, qsd_l

    rungs = (
        {0, 1, 22, 23, 24, 25, 26},
        {0, 1, 2, 20, 21, 22, 23, 24, 25, 26},
        {0, 1, 2, 3, 4, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26},
        set(range(27)),
    )
    def _mat_bytes(m: Dict[str, Any]) -> int:
        lr_b = sum(int(a.nbytes) for a in m["lr_tuple"]) if m.get("lr_tuple") is not None else 0
        return int(m["pbytes"].size) + lr_b

    vis_mats, vis_cos, vis_bytes, chosen_q8 = [], 0.0, 0, set()
    for q8_set in rungs:
        cur_mats = list(base_mats)
        cur_qsd = dict(base_qsd)
        for l_idx in range(27):
            m_l, q_l = _get_layer(l_idx, "q8" if l_idx in q8_set else "4b")
            cur_mats.extend(m_l)
            cur_qsd.update(q_l)
        y_q = _run_vis(cur_qsd)
        vis_cos = float(F.cosine_similarity(y_q.reshape(-1, y_q.shape[-1]), y_ref.reshape(-1, y_ref.shape[-1]), dim=-1).mean().item())
        vis_bytes = sum(_mat_bytes(m) for m in cur_mats) + sum(int(v.size * 4) for _, v in vis_norms)
        del y_q, cur_qsd
        print(f"[V17 Vision Rung n8={len(q8_set)}] size={vis_bytes / (1024**3):.4f} GiB vis_cos={vis_cos:.6f}", flush=True)
        vis_mats, chosen_q8 = cur_mats, q8_set
        if vis_cos >= 0.975:
            break

    del ref_sd, base_qsd, layer_cache, y_ref, pix, pos_ids
    torch.cuda.empty_cache()
    if vis_cos < 0.975:
        raise RuntimeError(f"[V17 Vision FAIL-CLOSED] vis_cos={vis_cos:.6f} < 0.975 after all Q8 rungs!")
    metrics = {
        "vision_scheme": f"hybrid_4b_lloyd_svd12_q8_n{len(chosen_q8)}",
        "n8_layers": len(chosen_q8), "n4_layers": 27 - len(chosen_q8), "q8_layers": sorted(chosen_q8),
        "n_mats": len(vis_mats), "n_norms": len(vis_norms), "bytes": vis_bytes,
        "gib": round(vis_bytes / (1024**3), 4), "vis_cos": round(vis_cos, 6), "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[V17 Vision 27L Hybrid] scheme={metrics['vision_scheme']} size={metrics['gib']:.4f} GiB vis_cos={vis_cos:.6f} ({metrics['elapsed_s']}s)", flush=True)
    return vis_norms, vis_mats, metrics
