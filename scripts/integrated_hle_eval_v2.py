#!/usr/bin/env python3
"""
Integrated HLE-Diamond eval v2: engine + ConSENSUS ANSWER tier.

For each question:
  1. Engine predicts (same path as baseline)
  2. kalman_confidence from process_query
  3. If conf < THRESH: each council model (minimax, mistral, kimi) is asked to ANSWER
     the question directly; majority answer replaces the engine prediction.
  4. Grade against gold.

Usage: python3 integrated_hle_eval_v2.py [start] [end] [conf_thresh]
"""
import json, os, sys, time, re, urllib.request, socket
socket.setdefaulttimeout(45)
from collections import Counter

sys.path.insert(0, "/home/astronautshe/hle_diamond")
from consider_trinity_neo import ConsiderTrinityNEOOrchestrator
from evaluate_hle_diamond import (score_competitive_choice_logits_neo,
                                  solve_exact_match_neo,
                                  parse_multiple_choice_options,
                                  normalize_answer_string)

HLE_DIR = "/home/astronautshe/hle_diamond"
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
END = int(sys.argv[2]) if len(sys.argv) > 2 else 100
THRESH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8

questions = json.load(open(f"{HLE_DIR}/cais_hle_diamond_1000.json"))
answers = {a["id"]: a["answer"] for a in json.load(open(f"{HLE_DIR}/cais_hle_diamond_1000_answers.json"))}
for q in questions:
    q["answer"] = answers.get(q["id"], "")
questions = questions[START:END]

KEY = ""
for line in open(os.path.expanduser("~/.hermes/.env.bak-20261103T003444Z")):
    if line.startswith("NVIDIA_API_KEY="):
        KEY = line.split("=", 1)[1].strip()
BASE = "https://integrate.api.nvidia.com/v1"
MODELS = ["minimaxai/minimax-m3.1-flash", "mistralai/mistral-large-4-1t-a52b", "moonshotai/kimi-k3.1-pro"]

def council_answer(prompt, ans_type, choices):
    """Ask each council model to answer; return majority answer."""
    if ans_type == "multipleChoice" and choices:
        opts = "\n".join(f"{k}) {v}" for k, v in choices.items())
        ap = (f"Answer this multiple-choice question. Choices:\n{opts}\n\nQuestion: {prompt[:1500]}\n\n"
              f"Reply with ONLY the letter of the correct choice.")
    else:
        ap = (f"Answer this question concisely with the final answer only.\n\n"
              f"Question: {prompt[:1500]}\n\nAnswer:")
    h = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    votes = []
    for m in MODELS:
        for attempt in range(2):
            try:
                data = json.dumps({"model": m, "messages": [{"role": "user", "content": ap}],
                                   "max_tokens": 1024, "temperature": 0.0}).encode()
                req = urllib.request.Request(f"{BASE}/chat/completions", data=data, headers=h, method="POST")
                out = json.load(urllib.request.urlopen(req, timeout=45))
                msg = out["choices"][0]["message"]
                txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                # extract letter for MC
                if ans_type == "multipleChoice":
                    mm = re.search(r'\b([A-E])\b', txt)
                    if mm: votes.append(mm.group(1))
                else:
                    # last non-empty line as the answer
                    lines = [l.strip() for l in txt.split("\n") if l.strip()]
                    if lines: votes.append(lines[-1][:80])
                break
            except Exception:
                time.sleep(1)
    if not votes:
        return None
    return Counter(votes).most_common(1)[0][0]

orch = ConsiderTrinityNEOOrchestrator()
total_correct = 0
consensus_used = 0
t0 = time.perf_counter()
results = []

for idx, item in enumerate(questions, 1):
    q_id, prompt = item["id"], item["question"]
    expected = str(item["answer"]).strip()
    ans_type = item["answer_type"]
    t_start = time.perf_counter()

    domain_id = orch.tier_a.route_text(prompt)["domain_id"]
    choices = parse_multiple_choice_options(prompt) if ans_type == "multipleChoice" else None
    if ans_type == "multipleChoice" and choices:
        pred, _ = score_competitive_choice_logits_neo(orch, prompt, choices, domain_id)
    elif ans_type == "multipleChoice":
        pred = ""
    else:
        pred = solve_exact_match_neo(orch, prompt, category=item["category"],
                                     raw_subject=item.get("raw_subject", "General"), domain_id=domain_id)

    try:
        conf = float(orch.process_query(prompt).get("kalman_confidence", 0.5))
    except Exception:
        conf = 0.5

    used = False
    if conf < THRESH and pred:
        ca = council_answer(prompt, ans_type, choices)
        if ca is not None:
            pred = ca
            used = True
            consensus_used += 1

    if ans_type == "multipleChoice":
        is_correct = pred.strip().upper() == expected.strip().upper()
    else:
        np_, ne_ = normalize_answer_string(pred), normalize_answer_string(expected)
        is_correct = (np_ == ne_) or (ne_ in np_) or (np_ in ne_ and len(np_) >= 3)
        if not is_correct and np_ and ne_:
            if re.search(r'\b' + re.escape(np_) + r'\b', ne_) or re.search(r'\b' + re.escape(ne_) + r'\b', np_):
                is_correct = True
    total_correct += is_correct
    results.append({"id": q_id, "pred": str(pred)[:60], "expected": expected[:60],
                    "correct": bool(is_correct), "conf": conf, "consensus": used,
                    "ms": round((time.perf_counter()-t_start)*1000, 1)})
    if idx % 10 == 0 or idx == len(questions):
        print(f"[{idx}/{len(questions)}] acc={total_correct}/{idx} ({100*total_correct/idx:.1f}%) "
              f"consensus={consensus_used} elapsed={time.perf_counter()-t0:.0f}s", flush=True)

acc = 100.0 * total_correct / len(questions)
out = {"start": START, "end": END, "n": len(questions), "correct": total_correct,
       "accuracy_pct": round(acc, 2), "consensus_used": consensus_used, "thresh": THRESH,
       "elapsed_s": round(time.perf_counter()-t0, 1), "results": results}
json.dump(out, open(f"/tmp/integrated_hle_v2_{START}_{END}.json", "w"), indent=1)
print(f"\nINTEGRATED-HLE-v2 [{START}:{END}] thresh={THRESH}: {total_correct}/{len(questions)} = {acc:.2f}% "
      f"(engine-only same slice baseline in integrated_hle_{START}_{END}.json) | consensus used {consensus_used}")
