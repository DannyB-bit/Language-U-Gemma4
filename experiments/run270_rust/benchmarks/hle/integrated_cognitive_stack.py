#!/usr/bin/env python3
"""Integrated CC31 + persistent memory + full Gemma 4 31B fallback.

The input hidden states must come from the real local run31b --dump-hidden path.
A VAM1 checkpoint can be supplied as provenance from that same local run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import requests

CC_LOOKUP_ROOT = Path.home() / "repos/CC-lookup"
sys.path.insert(0, str(CC_LOOKUP_ROOT))
from cc_lookup.gemma31_direct import Gemma31DirectLookup, packed_address, read_hidden_records  # noqa: E402


def gemini_answer(prompt: str, model: str, timeout: int, attempts: int) -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is required for full-31B fallback")
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 32768},
    }
    last = None
    for attempt in range(attempts):
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=payload, timeout=timeout,
            )
            if response.status_code == 200:
                data = response.json()
                parts = (data["candidates"][0].get("content") or {}).get("parts") or []
                text = "\n".join(str(p.get("text", "")) for p in parts if not p.get("thought"))
                return {"text": text, "model": model, "model_version": data.get("modelVersion"),
                        "response_id": data.get("responseId"), "usage": data.get("usageMetadata"), "attempts": attempt + 1}
            last = f"HTTP {response.status_code}: {response.text[:1000]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(min(60.0, 2.0 ** attempt))
    raise RuntimeError(f"Full-31B fallback failed: {last}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact", type=Path, default=Path("/mnt/SHE-VAULT/cc_lookup/gemma31_direct_v1"))
    parser.add_argument("--hidden", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="One prompt per line, aligned to hidden records")
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--vam1-checkpoint", type=Path)
    parser.add_argument("--model", default="gemma-4-31b-it")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--attempts", type=int, default=8)
    args = parser.parse_args()
    prompts = [line for line in args.prompts.read_text().splitlines() if line.strip()]
    hidden_rows = list(read_hidden_records(args.hidden))
    if len(prompts) != len(hidden_rows):
        raise SystemExit(f"Prompt/hidden count mismatch: {len(prompts)} vs {len(hidden_rows)}")
    memory = {}
    if args.memory.exists():
        for line in args.memory.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                memory[row["packed_address"]] = row
    cc = Gemma31DirectLookup(args.artifact)
    results = []
    for prompt, hidden in zip(prompts, hidden_rows):
        started = time.perf_counter()
        lookup = cc.lookup(hidden, radius=0)
        packed = packed_address(lookup.key48)
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        cached = memory.get(packed)
        if cached and cached["prompt_sha256"] == prompt_hash:
            result = {"route": "persistent_64bit_hit", "answer": cached["answer"], "key48": lookup.key48,
                      "verify16": lookup.verify16, "prompt_sha256": prompt_hash, "fallback_calls": 0}
        elif lookup.accepted:
            result = {"route": lookup.source, "answer": lookup.text, "key48": lookup.key48,
                      "verify16": lookup.verify16, "prompt_sha256": prompt_hash, "fallback_calls": 0}
        else:
            generated = gemini_answer(prompt, args.model, args.timeout, args.attempts)
            result = {"route": "full_gemma31_after_cc31_abstain", "answer": generated["text"],
                      "key48": lookup.key48, "verify16": lookup.verify16, "prompt_sha256": prompt_hash,
                      "packed_address": packed, "generator": generated, "fallback_calls": 1}
            with args.memory.open("a") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            memory[packed] = result
        result["seconds"] = time.perf_counter() - started
        results.append(result)
        print("INTEGRATED_ROW", json.dumps({"route": result["route"], "key48": result["key48"],
              "fallback_calls": result["fallback_calls"], "seconds": result["seconds"],
              "answer_preview": result["answer"][:160]}), flush=True)
    report = {
        "schema": "language_u.integrated_cognitive_stack.v1", "rows": len(results),
        "routes": {route: sum(r["route"] == route for r in results) for route in sorted({r["route"] for r in results})},
        "fallback_calls": sum(r["fallback_calls"] for r in results),
        "vam1_checkpoint": str(args.vam1_checkpoint) if args.vam1_checkpoint else None,
        "vam1_checkpoint_sha256": hashlib.sha256(args.vam1_checkpoint.read_bytes()).hexdigest() if args.vam1_checkpoint and args.vam1_checkpoint.exists() else None,
        "cc31_artifact": str(args.artifact), "pi_local_hidden_states": True,
        "generator_backend": "gemini_api", "generator_pi_local": False,
    }
    report_path = args.memory.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print("INTEGRATED_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
