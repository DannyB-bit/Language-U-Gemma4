#!/usr/bin/env python3
"""Grade HLE generation receipts against the official parquet without sending gold answers to the generator.

Multiple choice is deterministic. Short answers use an independent NVIDIA judge
(Kimi K3.1 Pro) because the official HLE eval names o3-mini, which is not configured.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import pyarrow.parquet as pq
import requests

PRINT_LOCK = threading.Lock()
WRITE_LOCK = threading.Lock()
JUDGE_PROMPT = """You are grading a short-answer exam. Decide whether the student's final answer is equivalent to the correct answer. Mathematical notation, units, ordering, formatting, and wording may differ if the meaning is equivalent. Do not reward a different value, an unrelated answer, or an unattempted answer.

Question:
{question}

Correct answer:
{gold}

Student final answer:
{prediction}

Respond with exactly one line:
GRADE: C
or
GRADE: I
Then one sentence explaining the decision."""


def normalize_mc(text: str | None) -> str | None:
    if not text:
        return None
    match = re.search(r"\b([A-Z])\b", text.strip().upper())
    return match.group(1) if match else None


def normalize_exact(text: str | None) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def judge_one(row: dict[str, Any], gold: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    prediction = row.get("predicted_answer")
    if row.get("answer_type") == "multipleChoice":
        predicted = normalize_mc(prediction)
        correct = predicted is not None and predicted == str(gold["answer"]).strip().upper()[:1]
        return {"id": row["id"], "method": "deterministic_mc", "predicted": predicted, "gold": gold["answer"],
                "correct": correct, "judge": None}
    if normalize_exact(prediction) == normalize_exact(str(gold["answer"])):
        return {"id": row["id"], "method": "deterministic_exact_normalized", "predicted": prediction,
                "gold": gold["answer"], "correct": True, "judge": None}
    key = os.environ.get("NVIDIA_API_KEY")
    if not key or args.judge_model == "none":
        return {"id": row["id"], "method": "ungraded_no_judge", "predicted": prediction,
                "gold": gold["answer"], "correct": None, "judge": None}
    prompt = JUDGE_PROMPT.format(question=gold["question"], gold=gold["answer"], prediction=prediction or "")
    last = None
    for attempt in range(args.max_attempts):
        try:
            response = requests.post(
                "https://integrate.api.nvidia.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": args.judge_model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.0, "max_tokens": 256},
                timeout=args.timeout,
            )
            if response.status_code == 200:
                data = response.json()
                content = (data["choices"][0]["message"].get("content")
                           or data["choices"][0]["message"].get("reasoning_content") or "")
                match = re.search(r"GRADE:\s*([CI])", content, flags=re.I)
                return {"id": row["id"], "method": "llm_judge", "predicted": prediction, "gold": gold["answer"],
                        "correct": bool(match and match.group(1).upper() == "C"), "judge": {"model": args.judge_model, "raw": content, "attempts": attempt + 1}}
            last = f"HTTP {response.status_code}: {response.text[:1000]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(min(30.0, 2.0 ** attempt))
    return {"id": row["id"], "method": "judge_failed", "predicted": prediction, "gold": gold["answer"],
            "correct": None, "judge": {"model": args.judge_model, "error": last}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("official_test.parquet"))
    parser.add_argument("--generations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model", default="moonshotai/kimi-k3.1-pro")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    gold_rows = {row["id"]: row for row in pq.read_table(args.dataset).to_pylist()}
    generations = [json.loads(line) for line in args.generations.open() if line.strip()]
    generations = [row for row in generations if row.get("predicted_answer") is not None]
    if args.limit:
        generations = generations[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    grades_path = args.output / "grades.jsonl"
    done = set()
    if grades_path.exists():
        # Failed judge calls are deliberately retried on the next invocation.
        done = {json.loads(line)["id"] for line in grades_path.open()
                if line.strip() and json.loads(line).get("correct") is not None}
    pending = [row for row in generations if row["id"] not in done]
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool, grades_path.open("a") as handle:
        futures = {pool.submit(judge_one, row, gold_rows[row["id"]], args): row for row in pending}
        for future in concurrent.futures.as_completed(futures):
            grade = future.result()
            with WRITE_LOCK:
                handle.write(json.dumps(grade, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            completed += 1
            with PRINT_LOCK:
                print("HLE_GRADE", completed, "/", len(pending), grade["id"], grade["method"], grade["correct"], flush=True)
    grades = list({row["id"]: row for row in
                   (json.loads(line) for line in grades_path.open() if line.strip())}.values())
    by_id = {row["id"]: row for row in generations}
    scored = [g for g in grades if g["correct"] is not None]
    mc = [g for g in scored if by_id[g["id"]]["answer_type"] == "multipleChoice"]
    em = [g for g in scored if by_id[g["id"]]["answer_type"] == "exactMatch"]
    calibration = []
    for grade in grades:
        row = by_id[grade["id"]]
        confidence = row.get("confidence")
        if grade["correct"] is not None and confidence is not None:
            calibration.append((float(confidence) - float(grade["correct"])) ** 2)
    report = {
        "schema": "language_u.hle.grade.v1", "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
        "generations_file": str(args.generations), "judge_model": args.judge_model,
        "official_hle_reference_gemma4_31b_it_no_tools": 0.195,
        "official_hle_reference_gemma4_31b_it_with_search": 0.265,
        "graded_rows": len(grades), "scored_rows": len(scored), "ungraded_rows": len(grades) - len(scored),
        "accuracy": sum(g["correct"] for g in scored) / len(scored) if scored else None,
        "multiple_choice": {"n": len(mc), "accuracy": sum(g["correct"] for g in mc) / len(mc) if mc else None},
        "exact_match": {"n": len(em), "accuracy": sum(g["correct"] for g in em) / len(em) if em else None},
        "rms_calibration_error": math.sqrt(sum(calibration) / len(calibration)) if calibration else None,
        "calibration_n": len(calibration), "tools": False, "generator_backend": "gemini_api", "pi_local": False,
    }
    (args.output / "grade_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("HLE_GRADE_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
