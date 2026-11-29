#!/usr/bin/env python3
"""Language-U V12 Atlas-Guided Cortical Cascade Physical Raspberry Pi 4 Proof Suite.

Reuses the V10 & V11 hardware runners (`eval_v6_1_skeptic_proof`, `eval_v9_2_suite`,
`eval_v9_3_suite`, `eval_v10_world_proof`, and `cognitive_core_atlas`) to execute and
checkpoint an end-to-end physical Raspberry Pi 4 verification across:
  1. CCA Cluster Plan & VA-Parking Manifests (`cca_v12_pi4_cluster_plan.json`)
  2. Dual-End 32 GiB MAP_NORESERVE VA Mirror + ARM64 TBI (`--va-mirror-exp`)
  3. Held-Out 3-Passage Teacher NLL/KL (`dense_fp8`, `dense_glyph-lod`, and V12's
     Stage 2.5 Dual-KL `cca_tier2_bypass_glyph-lod` with `--bypass-layers 16,18,40,45`)
  4. Sustained `CASCADE31B` + `--cca-va-plan` Decode + Isolated Tier-1 Q2 Draft Ceiling
  5. Held-Out Multimodal COCO Vision QA (`frame_01_coco.png`)
  6. 15-Prompt Unseen Deterministic Battery (`dense`, `tree_lossless`, `cascade`, `cascade_alu`)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_v6_1_skeptic_proof as e61  # noqa: E402
import eval_v9_2_suite as e92  # noqa: E402
import eval_v9_3_suite as e93  # noqa: E402
import eval_v10_world_proof as ev10  # noqa: E402

DEFAULT_V12_DIR = Path("/mnt/SHE-VAULT/gemma4_v12")
BYPASS_LAYERS_STR = "16,18,40,45"


def validate_v12_paths(args: argparse.Namespace) -> None:
    """Fail closed immediately when required binary or V12 artifacts are missing."""
    ev10.validate_required_paths(args)
    if args.head_router is None or not Path(args.head_router).is_file():
        raise FileNotFoundError(f"Missing required V12 --head-router: {args.head_router}")


def build_v12_cascade_va_cmd(
    args: argparse.Namespace,
    *,
    plan_path: Path,
    prompt: str,
    max_tokens: int = 32,
) -> List[str]:
    """Build live `--cca-va-plan` + `--bypass-layers` command for V12 physical verification."""
    cmd = ev10.build_v10_cmd(args, mode="cascade", use_alu=True)
    cmd.extend([
        "--cca-va-plan", str(plan_path),
        "--bypass-layers", BYPASS_LAYERS_STR,
        "--prompt-text", prompt,
        "--max-tokens", str(int(max_tokens)),
    ])
    return cmd


def _load_relaxed_json(path: Path) -> Dict[str, object]:
    """Parse JSON emitted by `run31b` including Rust `Option` debug `Some(N)` / `None`."""
    raw = path.read_text(encoding="utf-8")
    raw = re.sub(r"\bSome\((-?\d+(?:\.\d+)?)\)", r"\1", raw)
    raw = re.sub(r":\s*None\b", ": null", raw)
    return json.loads(raw)


def _save_report(report: Dict[str, object], report_out: Path) -> None:
    report["updated_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = report_out.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp_p.replace(report_out)


def generate_v12_plans(args: argparse.Namespace, out_dir: Path) -> Dict[str, object]:
    """Build Pi 4 and 2x4GB RAK manifests bound to V12 `.t16c` SHA-256 descriptors."""
    cca_src = args.cca_repo / "src"
    if not cca_src.is_dir():
        cca_src = Path("/mnt/SHE-VAULT/gemma4_v10/eval_v11_out/cca_pkg/src")
    if str(cca_src) not in sys.path:
        sys.path.insert(0, str(cca_src))

    from cognitive_core_atlas.cluster_plan import NodeEnvelope, plan_zk_cortical_cluster  # noqa: E402
    from cognitive_core_atlas.t16c import read_t16c_descriptors  # noqa: E402

    cfg_json = json.loads(args.config.read_text(encoding="utf-8"))
    evidence = json.loads(args.fused_atlas.read_text(encoding="utf-8"))
    _, t16c_meta = read_t16c_descriptors(args.t16c)

    plan_pi4 = plan_zk_cortical_cluster(
        model_id="google/gemma-4-31B-it",
        config=cfg_json,
        evidence=evidence,
        nodes=[NodeEnvelope("rpi4-8gb-single", "127.0.0.1:19555", 7_100_000_000, 5.5)],
        cluster_psk="lu-v12-atlas-pi4",
        t16c_meta=t16c_meta,
    )
    plan_rak2 = plan_zk_cortical_cluster(
        model_id="google/gemma-4-31B-it",
        config=cfg_json,
        evidence=evidence,
        nodes=[
            NodeEnvelope("rak-miner-v2-master", "192.168.1.201:19555", 4_100_000_000, 5.5),
            NodeEnvelope("rak-miner-v2-worker", "192.168.1.202:19555", 4_100_000_000, 5.5),
        ],
        cluster_psk="lu-v12-atlas-rak2",
        t16c_meta=t16c_meta,
    )
    pi4_p = out_dir / "cca_v12_pi4_cluster_plan.json"
    rak2_p = out_dir / "cca_v12_rak2x4gb_cluster_plan.json"
    pi4_p.write_text(json.dumps(plan_pi4, indent=2) + "\n", encoding="utf-8")
    rak2_p.write_text(json.dumps(plan_rak2, indent=2) + "\n", encoding="utf-8")
    print(
        f"[V12_PLANS] measured={plan_pi4['measured_layer_count']}/60 "
        f"cores={plan_pi4['selected_cognitive_core_layers']} "
        f"bypass={plan_pi4['tier2_bypass_layers']} sha={plan_pi4['cca_manifest_sha256'][:16]}",
        flush=True,
    )
    return {
        "pi4_plan_path": str(pi4_p),
        "rak2_plan_path": str(rak2_p),
        "cca_manifest_sha256": plan_pi4["cca_manifest_sha256"],
        "measured_layer_count": plan_pi4["measured_layer_count"],
        "selected_cognitive_core_layers": plan_pi4["selected_cognitive_core_layers"],
        "tier2_bypass_layers": plan_pi4["tier2_bypass_layers"],
        "rak_shards": plan_rak2["shards"],
    }


def run_v12_va_mirror(args: argparse.Namespace, out_dir: Path) -> Dict[str, object]:
    """Run dual-end 32 GiB MAP_NORESERVE VA Mirror + ARM64 TBI experiment on V12 weights."""
    va_out = out_dir / "v12_va_mirror_exp.json"
    if not (getattr(args, "resume", False) and va_out.is_file()):
        cmd = [
            str(args.run31b),
            "--t16c", str(args.t16c),
            "--config", str(args.config),
            "--tokenizer", str(args.tokenizer),
            "--threads", str(int(args.threads)),
            "--kv-quant", "glyph-lod",
            "--lmhead-cs", "exact",
            "--andvcnt-bits", str(int(args.andvcnt_bits)),
            "--va-mirror-exp", str(va_out),
        ]
        if args.c8d is not None:
            cmd.extend(["--cuneiform-bank", str(args.c8d)])
        if args.so is not None:
            cmd.extend(["--so", str(args.so)])
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        (out_dir / "v12_va_mirror_exp.log").write_text(proc.stdout, encoding="utf-8")
    data = _load_relaxed_json(va_out)
    ld = data["live_decode_benchmark"]
    print(
        f"[V12_VA_MIRROR] reserved={data['va_reserved_gib']} GiB pages={data['va_faulted_pages_4k']} "
        f"({data['va_faulted_kb']} KiB) base={ld['dense_60l_tok_per_s']} tok/s "
        f"l8={ld['va_mirror_l8_tok_per_s']} tok/s ({ld['speedup_l8_vs_dense_60l']}x) "
        f"exact={ld['l8_exact_token_matches']}/{ld['tokens']}",
        flush=True,
    )
    return data


def run_v12_cca_bypass_nll(args: argparse.Namespace, out_dir: Path) -> dict:
    """Measure V12's Stage 2.5 Dual-E2E-KL objective on Pi 4 (`--bypass-layers 16,18,40,45`)."""
    p_rows: List[dict] = []
    with open(out_dir / "nll_cca_tier2_bypass.log", "w", encoding="utf-8") as lfp:
        for p_idx, (ptag, passage) in enumerate(e61.HELDOUT_NLL_PASSAGES):
            lgt_p = args.teacher_logits / f"{ptag}.lgt1" if args.teacher_logits else None
            q_txt = e61.HELDOUT_CHAT_QUESTIONS[p_idx] if p_idx < len(e61.HELDOUT_CHAT_QUESTIONS) else "Explain briefly."
            prompt_s = e61.format_gemma4_chat_nll_turn(q_txt, passage)
            cmd = e93.build_v93_cmd(args, kv_quant="glyph-lod", mlp_top_p=0.75, mod_thresh=0.0, head_top_p=0.85)
            cmd.extend([
                "--bypass-layers", BYPASS_LAYERS_STR,
                "--eval-nll", "--eval-nll-after-turn", "--raw-prompt",
                "--prompt-text", prompt_s,
            ])
            if lgt_p is not None and lgt_p.is_file():
                cmd.extend(["--eval-teacher-logits", str(lgt_p)])
            _, parsed = e92._run_cmd(cmd, log_fp=lfp)
            parsed["passage"] = ptag
            p_rows.append(parsed)
    summary = e92._aggregate_passages(p_rows, "cca_tier2_bypass_glyph-lod", "glyph-lod", 0.75, 0.0, 0.85)
    summary["bypass_layers"] = [16, 18, 40, 45]
    print(
        f"[PARETO] {summary['config']:28s} nll={summary['mean_nll']:.5f} ppl={summary['ppl']:.2f} "
        f"kl_t2s={summary['kl_t_to_s']} agree1={summary['teacher_top1_agree']} hwm={summary['vm_hwm_kb']}",
        flush=True,
    )
    return summary


def run_v12_tier1_q2_probe(args: argparse.Namespace, out_dir: Path) -> dict:
    """Isolated Tier-1 4-layer V12 Q2 draft ceiling probe (disambiguated from 60L cascade)."""
    cmd = ev10.build_v10_cmd(args, mode="cascade")
    out_cmd: List[str] = []
    skip_next = False
    for tok in cmd:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--lmhead-cs", "--cascade-tier1-tau", "--cascade-max-unverified", "--spec-assistant"):
            skip_next = True
            continue
        out_cmd.append(tok)
    ast_q2 = args.assistant_body_q2 if args.assistant_body_q2.is_file() else args.assistant_body
    out_cmd.extend([
        "--spec-assistant", str(ast_q2),
        "--lmhead-cs", "sieve:0.02",
        "--cascade-tier1-tau", "0.01",
        "--cascade-max-unverified", "64",
        "--prompt-text", ev10.SPEED_BENCH_PROMPTS[0][1],
        "--max-tokens", "32",
    ])
    proc = subprocess.run(out_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    (out_dir / "tier1_fast_probe_v12.log").write_text(proc.stdout, encoding="utf-8")
    parsed = ev10.parse_v10_telemetry(proc.stdout)
    mem_ok, mem_msg = ev10.check_memory_gate(parsed)
    parsed.update({
        "scope": "unverified_tier1_4layer_draft_ceiling_not_60layer_coherent_decode",
        "assistant_q2_path": str(ast_q2),
        "memory_gate_ok": mem_ok,
        "memory_detail": mem_msg,
    })
    print(f"[V12_TIER1_CEILING] tok/s={parsed.get('tok_per_s')} ms/tok={parsed.get('ms_per_tok')} {mem_msg}", flush=True)
    return parsed


def run_v12_cca_va_decode(args: argparse.Namespace, out_dir: Path, plan_path: Path) -> dict:
    """Run live V12 `--cca-va-plan` + `--bypass-layers 16,18,40,45` + General ALU decode."""
    prompt = "Solve the system 2a + b = 11 and a - b = 1 step by step."
    cmd = build_v12_cascade_va_cmd(args, plan_path=plan_path, prompt=prompt, max_tokens=48)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    (out_dir / "v12_cca_va_decode.log").write_text(proc.stdout, encoding="utf-8")
    parsed = ev10.parse_v10_telemetry(proc.stdout)
    mem_ok, mem_msg = ev10.check_memory_gate(parsed)
    parsed.update({"memory_gate_ok": mem_ok, "memory_detail": mem_msg, "bypass_layers": [16, 18, 40, 45]})
    print(
        f"[V12_CCA_VA_DECODE] tok/s={parsed.get('tok_per_s')} alu={parsed.get('alu_result')!r} "
        f"text={str(parsed.get('gen_text', ''))[:64]!r} {mem_msg}",
        flush=True,
    )
    return parsed


def _self_test() -> int:
    """Mandatory 6-gate fail-closed CPU verification battery for V12 harness."""
    failures = 0

    def gate(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        if not ok:
            failures += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    # Gate 1: Fail-closed on missing V12 head_router
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        for fn in ("run31b", "v12.t16c", "cfg.json", "tok.json", "r.crtr", "ast_q4.t16c"):
            (td / fn).write_text("x", encoding="utf-8")
        ns_bad = argparse.Namespace(
            run31b=td / "run31b", t16c=td / "v12.t16c", config=td / "cfg.json",
            tokenizer=td / "tok.json", router=td / "r.crtr", assistant_body=td / "ast_q4.t16c",
            head_router=td / "missing_hr.crtr",
        )
        caught = False
        try:
            validate_v12_paths(ns_bad)
        except FileNotFoundError:
            caught = True
        gate("Gate 1: Fail-Closed FileNotFoundError on Missing V12 Artifact", caught)

        # Gate 2: VA+Bypass CLI flag assembly
        (td / "hr.crtr").write_text("x", encoding="utf-8")
        (td / "plan.json").write_text("{}", encoding="utf-8")
        ns_ok = argparse.Namespace(
            run31b=td / "run31b", t16c=td / "v12.t16c", config=td / "cfg.json",
            tokenizer=td / "tok.json", c8d=None, router=td / "r.crtr", head_router=td / "hr.crtr",
            so=None, threads=4, andvcnt_bits=6, kv_quant="glyph-lod", lmhead_cs="exact",
            shared_mlp_blocks=4, attn_shared_heads=4, pin_layers=None, profile_components=True,
            tri_modal_gate=False, spec_tree=2, spec_tree_depth=1, spec_ngram=6,
            spec_seed=None, assistant_body=td / "ast_q4.t16c", assistant_body_q2=td / "ast_q2.t16c",
            byte_head=None, use_byte_head=False, cascade_tau=0.20, cascade_mlp_top_p=0.65,
            cascade_head_top_p=0.75, cascade_mod_thresh=0.0, cascade_tier1_tau=0.0,
            cascade_max_unverified=2, cascade_kv_mid=64,
        )
        cmd_va = build_v12_cascade_va_cmd(ns_ok, plan_path=td / "plan.json", prompt="2+2?", max_tokens=16)
        g2_ok = ("--cca-va-plan" in cmd_va and "--bypass-layers" in cmd_va and BYPASS_LAYERS_STR in cmd_va)
        gate("Gate 2: V12 `--cca-va-plan` + `--bypass-layers 16,18,40,45` CLI", g2_ok)

        # Gate 3: Incremental report checkpoint atomicity & Rust Option JSON sanitizer
        rep_p = td / "v12_ckpt.json"
        _save_report({"version": "V12", "step": 1}, rep_p)
        loaded = json.loads(rep_p.read_text(encoding="utf-8"))
        opt_p = td / "rust_opt.json"
        opt_p.write_text('{"vm_hwm_kb": Some(6629948), "missing": None}', encoding="utf-8")
        san = _load_relaxed_json(opt_p)
        gate(
            "Gate 3: Atomic JSON Write & Rust `Some(...)` Parser",
            loaded["version"] == "V12" and san["vm_hwm_kb"] == 6629948 and san["missing"] is None,
        )

    # Gate 4: Disjoint 15-prompt & 3-passage held-out verification
    dj = e61.assert_holdouts_disjoint()
    gate("Gate 4: Zero 4-Gram Contamination in Held-Out Suite", dj["overlap_4grams"] == 0 and dj["battery_prompts"] == 15)

    # Gate 5: V10 parser re-use telemetry parity
    p = ev10.parse_v10_telemetry("CASCADE31B tau=0.20 tier2_accepted=14 tier3_rescues=2 tok_per_s=0.45 ms_per_tok=2222.0\n")
    gate("Gate 5: Reused Telemetry Parser Accuracy", abs(float(p["tok_per_s"]) - 0.45) < 1e-6 and p["tier2_accepted"] == 14)

    # Gate 6: V12 memory gate boundary (<= 6.50 GiB & ssd=0)
    m_ok, _ = ev10.check_memory_gate({"vm_hwm_kb": 6_720_000, "ssd_read_bytes": 0})
    m_bad, _ = ev10.check_memory_gate({"vm_hwm_kb": 6_900_000, "ssd_read_bytes": 0})
    gate("Gate 6: Strict <= 6.50 GiB Memory Gate", m_ok and (not m_bad))

    print(f"V12_WORLD_PROOF_SELFTEST: {6 - failures}/6", flush=True)
    return 1 if failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Language-U V12 Physical Raspberry Pi 4 Proof Suite")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run31b", type=Path, default=Path("/home/astronautshe/gemma4_verify/experiments/run270_rust/target/release/run31b"))
    ap.add_argument("--t16c", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_atlas_cascade.t16c")
    ap.add_argument("--config", type=Path, default=Path("/mnt/SHE-VAULT/gemma-4-31b-it-qat-w4a16-ct/config.json"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/mnt/SHE-VAULT/gemma-4-31b-it-qat-w4a16-ct/tokenizer.json"))
    ap.add_argument("--c8d", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_c8d.c8d")
    ap.add_argument("--router", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_router.crtr")
    ap.add_argument("--head-router", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_head_router.crtr")
    ap.add_argument("--so", type=Path, default=Path("/home/astronautshe/gemma4_verify/experiments/run270_rust/libneon_stream_accelerator.so"))
    ap.add_argument("--teacher-logits", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v6_1/teacher_lgt1"))
    ap.add_argument("--assistant-body", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_assistant_body_q4.t16c")
    ap.add_argument("--assistant-body-q2", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_assistant_body_q2.t16c")
    ap.add_argument("--byte-head", type=Path, default=DEFAULT_V12_DIR / "gemma4_31b_v12_assistant.bhdr")
    ap.add_argument("--use-byte-head", action="store_true")
    ap.add_argument("--spec-seed", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v10/gemma4_v10_seed.cngm"))
    ap.add_argument("--image", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v9_1/frame_01_coco.png"))
    ap.add_argument("--fused-atlas", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v10/eval_v11_out/cca_31b_fused_60l_1000p.json"))
    ap.add_argument("--cca-repo", type=Path, default=Path("/home/astronautshe/gemma4_verify/Cognitive-Core-Atlas"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_V12_DIR / "eval_v12_out")
    ap.add_argument("--report-out", type=Path, default=Path("/home/astronautshe/gemma4_verify/experiments/run270_rust/calib/31b/receipts/v12_pi4_world_proof.json"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--andvcnt-bits", type=int, default=6)
    ap.add_argument("--kv-quant", type=str, default="glyph-lod")
    ap.add_argument("--lmhead-cs", type=str, default="exact")
    ap.add_argument("--shared-mlp-blocks", type=int, default=4)
    ap.add_argument("--attn-shared-heads", type=int, default=4)
    ap.add_argument("--pin-layers", type=int, default=None)
    ap.add_argument("--profile-components", action="store_true", default=True)
    ap.add_argument("--tri-modal-gate", action="store_true")
    ap.add_argument("--spec-tree", type=int, default=2)
    ap.add_argument("--spec-tree-depth", type=int, default=1)
    ap.add_argument("--spec-ngram", type=int, default=6)
    ap.add_argument("--cascade-tau", type=float, default=0.20)
    ap.add_argument("--cascade-mlp-top-p", type=float, default=0.65)
    ap.add_argument("--cascade-head-top-p", type=float, default=0.75)
    ap.add_argument("--cascade-mod-thresh", type=float, default=0.0)
    ap.add_argument("--cascade-tier1-tau", type=float, default=0.0)
    ap.add_argument("--cascade-max-unverified", type=int, default=2)
    ap.add_argument("--cascade-kv-mid", type=int, default=64)
    ap.add_argument("--pareto-kv-modes", type=str, default="fp8,glyph-lod")
    ap.add_argument("--pareto-configs", type=str, default="dense:1.0:0.0:1.0")
    ap.add_argument("--battery-modes", type=str, default="dense,tree_lossless,cascade,cascade_alu")
    ap.add_argument("--speed-max-tokens", type=int, default=64)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    if len(sys.argv) == 1 or args.selftest:
        return _self_test()

    validate_v12_paths(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.resume and args.report_out.is_file():
        report = json.loads(args.report_out.read_text(encoding="utf-8"))
    else:
        report = {
            "version": "V12-ATLAS-CORTICAL-CASCADE",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host_mem_available_kb": e93.read_mem_available_kb(),
            "t16c": str(args.t16c),
            "assistant_body": str(args.assistant_body),
            "target_shared_head": not args.use_byte_head,
        }
    _save_report(report, args.report_out)

    if "cca_plan" not in report:
        report["cca_plan"] = generate_v12_plans(args, args.out_dir)
        _save_report(report, args.report_out)
    plan_info = report["cca_plan"]

    if "va_mirror_exp" not in report:
        report["va_mirror_exp"] = run_v12_va_mirror(args, args.out_dir)
        _save_report(report, args.report_out)

    if "nll_pareto" not in report:
        pareto_rows = e93.run_nll_pareto(args, args.out_dir)
        pareto_rows.append(run_v12_cca_bypass_nll(args, args.out_dir))
        report["nll_pareto"] = pareto_rows
        _save_report(report, args.report_out)

    if "cca_va_decode" not in report:
        report["cca_va_decode"] = run_v12_cca_va_decode(args, args.out_dir, Path(str(plan_info["pi4_plan_path"])))
        _save_report(report, args.report_out)

    if "speed_bench" not in report or "tier1_fast_probe" not in report:
        report["speed_bench"] = ev10.run_speed_bench(args, args.out_dir)
        report["tier1_fast_probe"] = run_v12_tier1_q2_probe(args, args.out_dir)
        _save_report(report, args.report_out)

    if "vision" not in report:
        report["vision"] = e93.run_vision(args, args.out_dir)
        _save_report(report, args.report_out)

    if "battery" not in report:
        report["battery"] = ev10.run_battery_v10(args, args.out_dir)
        _save_report(report, args.report_out)
    print(f"[V12_PI4_PROOF_COMPLETE] {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
