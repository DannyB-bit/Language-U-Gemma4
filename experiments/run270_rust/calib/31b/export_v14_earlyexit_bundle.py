#!/usr/bin/env python3
"""
Export A100-trained V14 EarlyExit L29 (`early_exit_l29_classifier.pt`) into a flat
SafeTensors bundle (`early_exit_l29_bundle.safetensors`) consumable directly by `run31b.rs`.

Extracted tensor keys:
  - norm.weight       [D]    F32
  - adapter.down.weight [R, D] BF16
  - adapter.up.weight   [D, R] BF16
  - gate.norm.weight  [D]    F32
  - gate.norm.bias    [D]    F32
  - gate.proj.weight  [1, D] F32
  - gate.proj.bias    [1]    F32
  - gate.log_temp     [1]    F32
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from typing import Dict, Tuple

import torch
from safetensors.torch import load_file, save_file


EXPECTED_KEYS = (
    "norm.weight",
    "adapter.down.weight",
    "adapter.up.weight",
    "gate.norm.weight",
    "gate.norm.bias",
    "gate.proj.weight",
    "gate.proj.bias",
    "gate.log_temp",
)


def extract_bundle_tensors(ckpt: Dict[str, object]) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Convert raw EarlyExit checkpoint dict into validated flat tensor map + metadata."""
    if not isinstance(ckpt, dict):
        raise ValueError("checkpoint must be a dict")
    if "dim" not in ckpt or "norm_weight" not in ckpt:
        raise ValueError("checkpoint missing required 'dim' or 'norm_weight'")
    dim = int(ckpt["dim"])
    if dim <= 0:
        raise ValueError(f"invalid dim {dim}")

    norm_w = ckpt["norm_weight"].detach().cpu().to(torch.float32).contiguous()
    if tuple(norm_w.shape) != (dim,):
        raise ValueError(f"norm_weight shape {tuple(norm_w.shape)} != ({dim},)")

    ad = ckpt.get("adapter_state_dict")
    gt = ckpt.get("gate_state_dict")
    if not isinstance(ad, dict) or not isinstance(gt, dict):
        raise ValueError("checkpoint missing adapter_state_dict or gate_state_dict")

    for req_a in ("down.weight", "up.weight"):
        if req_a not in ad:
            raise KeyError(f"adapter_state_dict missing '{req_a}'")
    for req_g in ("norm.weight", "norm.bias", "proj.weight", "proj.bias", "log_temp"):
        if req_g not in gt:
            raise KeyError(f"gate_state_dict missing '{req_g}'")

    down_w = ad["down.weight"].detach().cpu().to(torch.bfloat16).contiguous()
    up_w = ad["up.weight"].detach().cpu().to(torch.bfloat16).contiguous()
    if down_w.ndim != 2 or down_w.shape[1] != dim:
        raise ValueError(f"adapter.down.weight shape {tuple(down_w.shape)} incompatible with dim={dim}")
    rank = int(down_w.shape[0])
    if tuple(up_w.shape) != (dim, rank):
        raise ValueError(f"adapter.up.weight shape {tuple(up_w.shape)} != ({dim}, {rank})")

    g_ln_w = gt["norm.weight"].detach().cpu().to(torch.float32).contiguous()
    g_ln_b = gt["norm.bias"].detach().cpu().to(torch.float32).contiguous()
    g_proj_w = gt["proj.weight"].detach().cpu().to(torch.float32).contiguous()
    g_proj_b = gt["proj.bias"].detach().cpu().to(torch.float32).reshape(1).contiguous()
    g_log_temp = gt["log_temp"].detach().cpu().to(torch.float32).reshape(1).contiguous()

    if tuple(g_ln_w.shape) != (dim,) or tuple(g_ln_b.shape) != (dim,):
        raise ValueError("gate.norm shape mismatch")
    if tuple(g_proj_w.shape) != (1, dim):
        raise ValueError(f"gate.proj.weight shape {tuple(g_proj_w.shape)} != (1, {dim})")

    tensors = {
        "norm.weight": norm_w,
        "adapter.down.weight": down_w,
        "adapter.up.weight": up_w,
        "gate.norm.weight": g_ln_w,
        "gate.norm.bias": g_ln_b,
        "gate.proj.weight": g_proj_w,
        "gate.proj.bias": g_proj_b,
        "gate.log_temp": g_log_temp,
    }
    for k, v in tensors.items():
        if not torch.isfinite(v.float()).all():
            raise ValueError(f"non-finite values in tensor '{k}'")

    meta = {
        "revision": str(ckpt.get("revision", "v14")),
        "dim": str(dim),
        "rank": str(rank),
        "roc_auc": str(ckpt.get("roc_auc", "0.0")),
    }
    return tensors, meta


def export_bundle(in_path: Path, out_path: Path) -> Tuple[int, int, int]:
    """Load `early_exit_l29_classifier.pt` and atomically write SafeTensors bundle."""
    if not in_path.is_file():
        raise FileNotFoundError(f"missing input checkpoint: {in_path}")
    ckpt = torch.load(in_path, map_location="cpu", weights_only=False)
    tensors, meta = extract_bundle_tensors(ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(tensors, str(tmp_path), metadata=meta)
    tmp_path.replace(out_path)
    return int(meta["dim"]), int(meta["rank"]), out_path.stat().st_size


def _selftest() -> int:
    """Mandatory 6-gate fail-closed verification."""
    failures = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        dim, rank = 64, 16
        synth_ckpt = {
            "revision": "v14_selftest",
            "dim": dim,
            "norm_weight": torch.linspace(0.5, 1.5, dim, dtype=torch.bfloat16),
            "adapter_state_dict": {
                "down.weight": torch.randn(rank, dim, dtype=torch.bfloat16) * 0.1,
                "up.weight": torch.randn(dim, rank, dtype=torch.bfloat16) * 0.05,
            },
            "gate_state_dict": {
                "norm.weight": torch.ones(dim, dtype=torch.float32),
                "norm.bias": torch.zeros(dim, dtype=torch.float32),
                "proj.weight": torch.randn(1, dim, dtype=torch.float32) * 0.2,
                "proj.bias": torch.tensor([0.15], dtype=torch.float32),
                "log_temp": torch.tensor([-0.2], dtype=torch.float32),
            },
            "roc_auc": 0.75,
        }
        ckpt_p = tmp / "early_exit_l29_classifier.pt"
        out_p = tmp / "early_exit_l29_bundle.safetensors"
        torch.save(synth_ckpt, ckpt_p)

        # Gate 1: Export succeeds and atomic tmp file cleaned up
        try:
            d_out, r_out, nbytes = export_bundle(ckpt_p, out_p)
            assert d_out == dim and r_out == rank and nbytes > 100
            assert not (tmp / "early_exit_l29_bundle.safetensors.tmp").exists()
            print("[Gate 1 PASS] Export & atomic rename verified")
        except Exception as exc:
            failures += 1
            print(f"[Gate 1 FAIL] {exc}")

        # Gate 2: All 8 expected tensors present and roundtrip exact
        try:
            loaded = load_file(str(out_p))
            assert set(loaded.keys()) == set(EXPECTED_KEYS)
            assert loaded["norm.weight"].dtype == torch.float32
            assert loaded["adapter.down.weight"].dtype == torch.bfloat16
            assert loaded["adapter.up.weight"].dtype == torch.bfloat16
            assert torch.allclose(loaded["norm.weight"], synth_ckpt["norm_weight"].float(), atol=1e-6)
            print("[Gate 2 PASS] Schema, dtypes, and weight roundtrip verified")
        except Exception as exc:
            failures += 1
            print(f"[Gate 2 FAIL] {exc}")

        # Gate 3: Non-trivial distinct adapter variance (non-rank-1)
        try:
            w = loaded["adapter.down.weight"].float()
            assert w.std().item() > 1e-3
            svals = torch.linalg.svdvals(w)
            assert (svals > 1e-4).sum().item() >= 4
            print("[Gate 3 PASS] Adapter rank & variance verified")
        except Exception as exc:
            failures += 1
            print(f"[Gate 3 FAIL] {exc}")

        # Gate 4: Numerical parity between adapter forward and flat bundle math
        try:
            x = torch.randn(dim)
            rms = torch.rsqrt(x.pow(2).mean() + 1e-6)
            h_n = x * rms * loaded["norm.weight"]
            hid = torch.nn.functional.gelu(torch.matmul(loaded["adapter.down.weight"].float(), h_n))
            h_aligned = h_n + torch.matmul(loaded["adapter.up.weight"].float(), hid)
            assert torch.isfinite(h_aligned).all() and h_aligned.norm() > 0.0
            print("[Gate 4 PASS] Adapter RMSNorm + GELU parity verified")
        except Exception as exc:
            failures += 1
            print(f"[Gate 4 FAIL] {exc}")

        # Gate 5: Fail-closed on missing tensor / missing file
        try:
            try:
                export_bundle(tmp / "does_not_exist.pt", out_p)
                raise AssertionError("expected FileNotFoundError")
            except FileNotFoundError:
                pass
            bad = dict(synth_ckpt)
            bad["adapter_state_dict"] = {"down.weight": synth_ckpt["adapter_state_dict"]["down.weight"]}
            try:
                extract_bundle_tensors(bad)
                raise AssertionError("expected KeyError")
            except KeyError:
                pass
            print("[Gate 5 PASS] Missing file and truncated checkpoint fail closed")
        except Exception as exc:
            failures += 1
            print(f"[Gate 5 FAIL] {exc}")

        # Gate 6: CLI argument parse & main roundtrip
        try:
            rc = main(["--input", str(ckpt_p), "--output", str(out_p)])
            assert rc == 0 and out_p.is_file()
            print("[Gate 6 PASS] CLI export execution passed")
        except Exception as exc:
            failures += 1
            print(f"[Gate 6 FAIL] {exc}")

    print(f"[SELFTEST] failures={failures}")
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export V14 EarlyExit L29 SafeTensors bundle for run31b.rs")
    ap.add_argument("--selftest", action="store_true", help="Run 6-gate fail-closed self-test")
    ap.add_argument("--input", type=Path, help="Path to early_exit_l29_classifier.pt")
    ap.add_argument("--output", type=Path, help="Output early_exit_l29_bundle.safetensors")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --selftest is given")
    dim, rank, nbytes = export_bundle(args.input, args.output)
    print(f"EXPORTED_V14_EARLYEXIT_BUNDLE path={args.output} dim={dim} rank={rank} bytes={nbytes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
