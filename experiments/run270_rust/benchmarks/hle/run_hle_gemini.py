#!/usr/bin/env python3
"""Resumable full HLE runner for Gemma 4 31B IT via the Gemini API.

No HLE answer is sent to the model. Answers remain local for grading only.
This is an API/backend receipt, never a claim of Pi-local execution.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any

import pyarrow.parquet as pq
import requests

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SYSTEM = (
    "Your response should be in the following format:\n"
    "Explanation: {your explanation for your answer choice}\n"
    "Answer: {your chosen answer}\n"
    "Confidence: {your confidence score between 0% and 100% for your answer}\n"
)
WRITE_LOCK = threading.Lock()
PRINT_LOCK = threading.Lock()


def dataset_rows(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def image_part(data_uri: str) -> dict[str, Any]:
    match = re.fullmatch(r"data:([^;]+);base64,(.+)", data_uri, flags=re.DOTALL)
    if not match:
        raise ValueError("HLE image is not a base64 data URI")
    mime, payload = match.groups()
    # Validate before sending; keep the original bytes exactly.
    base64.b64decode(payload, validate=True)
    return {"inline_data": {"mime_type": mime, "data": payload}}


def prompt_for(row: dict[str, Any]) -> str:
    instruction = (
        "For this multiple-choice question, Answer must be only the option letter."
        if row["answer_type"] == "multipleChoice"
        else "For this short-answer question, Answer must be only the exact final answer."
    )
    return f"{SYSTEM}\n{instruction}\n\nQuestion:\n{row['question']}"


def response_text(data: dict[str, Any]) -> tuple[str, str]:
    candidates = data.get("candidates") or []
    if not candidates:
        return "", ""
    parts = (candidates[0].get("content") or {}).get("parts") or []
    public = [str(p.get("text", "")) for p in parts if not p.get("thought")]
    thoughts = [str(p.get("text", "")) for p in parts if p.get("thought")]
    return "\n".join(public), "\n".join(thoughts)


def parse_answer(text: str) -> tuple[str | None, float | None]:
    answers = re.findall(r"(?im)^\s*(?:\*\*)?Answer(?:\*\*)?\s*:\s*(.+?)\s*$", text)
    confidences = re.findall(r"(?im)^\s*(?:\*\*)?Confidence(?:\*\*)?\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%?", text)
    answer = answers[-1].strip().strip("*").strip() if answers else None
    confidence = float(confidences[-1]) / 100.0 if confidences else None
    return answer, confidence


def generate_one(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is required")
    parts: list[dict[str, Any]] = [{"text": prompt_for(row)}]
    if row.get("image"):
        parts.append(image_part(row["image"]))
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": args.temperature,
            "maxOutputTokens": args.max_output_tokens,
        },
    }
    # Gemma 4 31B IT emits thought parts automatically through this API.
    # Sending an explicit budget currently returns HTTP 400, so zero means auto.
    if args.thinking_budget > 0:
        payload["generationConfig"]["thinkingConfig"] = {
            "thinkingBudget": args.thinking_budget, "includeThoughts": True,
        }
    started = time.perf_counter()
    last_error = None
    for attempt in range(args.max_attempts):
        try:
            response = requests.post(
                API.format(model=args.model),
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                json=payload,
                timeout=args.timeout,
            )
            if response.status_code == 200:
                data = response.json()
                public, thoughts = response_text(data)
                answer, confidence = parse_answer(public)
                candidate = (data.get("candidates") or [{}])[0]
                return {
                    "id": row["id"], "answer_type": row["answer_type"], "has_image": bool(row.get("image")),
                    "model": args.model, "model_version": data.get("modelVersion"),
                    "response_id": data.get("responseId"), "text": public, "thoughts": thoughts,
                    "predicted_answer": answer, "confidence": confidence,
                    "finish_reason": candidate.get("finishReason"), "usage": data.get("usageMetadata"),
                    "attempts": attempt + 1, "seconds": time.perf_counter() - started,
                    "error": None,
                }
            last_error = f"HTTP {response.status_code}: {response.text[:2000]}"
            retryable = response.status_code in {408, 409, 425, 429, 500, 502, 503, 504}
            if not retryable:
                break
            retry_after = response.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else min(120.0, 2.0 ** attempt + random.random())
        except Exception as exc:  # network errors are receipted and retried
            last_error = f"{type(exc).__name__}: {exc}"
            delay = min(120.0, 2.0 ** attempt + random.random())
        if attempt + 1 < args.max_attempts:
            time.sleep(delay)
    return {
        "id": row["id"], "answer_type": row["answer_type"], "has_image": bool(row.get("image")),
        "model": args.model, "predicted_answer": None, "confidence": None,
        "attempts": args.max_attempts, "seconds": time.perf_counter() - started, "error": last_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("official_test.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gemma-4-31b-it")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking-budget", type=int, default=0, help="0 = model automatic thinking; this API rejects explicit budgets for Gemma 4")
    parser.add_argument("--max-output-tokens", type=int, default=65536)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--max-attempts", type=int, default=10)
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is required")

    rows = dataset_rows(args.dataset)
    if len(rows) != 2500:
        raise SystemExit(f"Expected official 2500-row HLE, got {len(rows)}")
    selected = rows[args.offset:args.offset + args.limit if args.limit else None]
    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.output / "generations.jsonl"
    done = set()
    if results_path.exists():
        with results_path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    if row.get("predicted_answer") is not None and not row.get("error"):
                        done.add(row["id"])
                except json.JSONDecodeError:
                    pass
    pending = [row for row in selected if row["id"] not in done]
    manifest = {
        "schema": "language_u.hle.generation.v1", "backend": "gemini_api", "pi_local": False,
        "model": args.model, "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "official_rows": len(rows), "selected_rows": len(selected), "already_complete": len(done),
        "pending": len(pending), "workers": args.workers, "temperature": args.temperature,
        "thinking_budget": args.thinking_budget, "max_output_tokens": args.max_output_tokens,
        "tools": False, "hle_answers_sent_to_model": False, "started_unix": time.time(),
    }
    (args.output / "generation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("HLE_START", json.dumps(manifest), flush=True)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, results_path.open("a") as handle:
        futures = {pool.submit(generate_one, row, args): row for row in pending}
        for future in concurrent.futures.as_completed(futures):
            source = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"id": source["id"], "answer_type": source["answer_type"], "error": f"{type(exc).__name__}: {exc}", "predicted_answer": None}
            # The gold answer is deliberately not written into generation receipts.
            with WRITE_LOCK:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            completed += 1
            with PRINT_LOCK:
                print("HLE_ROW", completed, "/", len(pending), result["id"], "ok" if result.get("predicted_answer") is not None else "FAIL", round(result.get("seconds", 0), 2), flush=True)
    print("HLE_GENERATION_COMPLETE", completed, flush=True)


if __name__ == "__main__":
    main()
