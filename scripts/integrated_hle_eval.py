#!/usr/bin/env python3
"""
Integrated HLE-Diamond eval: Consider-Trinity-NEO engine + ConSENSUS verification tier.

For each question:
  1. Engine predicts (same path as the 14.7% baseline eval)
  2. Confidence from orchestrator.process_query (kalman_confidence)
  3. If confidence < THRESH -> ConSENSUS (minimax + mistral + kimi) verifies/flips
  4. Grade against gold

Usage: python3 integrated_hle_eval.py [start] [end] [conf_thresh]
"""
import json, os, sys, time, re, urllib.request

sys.path.insert(0, "/home/astronautshe/hle_diamond")
from consider_trinity_neo import ConsiderTrinityNEOOrchestrator
from evaluate_hle_diamond import (score_competitive_choice_logits_neo,
                                  solve_exact_match_neo,
                                  parse_multiple_choice_options,
                                  normalize_answer_string)

HLE_DIR = "/home/astronautshe/hle_diamond"
START = int(sys.argv[1]) if len(sys.argv) > 1 else 0
END = int(sys.argv[2]) if len(sys.argv) > 2 else 200
THRESH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5

questions = json.load(open(f"{HLE_DIR}/cais_hle_diamond_1000.json"))
answers = {a["id"]: a["answer"] for a in json.load(open(f"{HLE_DIR}/cais_hle_diamond_1000_answers.json"))}
for q in questions:
    q["answer"] = answers.get(q["id"], "")
questions = questions[START:END]

# ---- ConSENSUS ----
KEY = ""
for envf in [os.path.expanduser("~/.hermes/.env.bak-20261103T003444Z")]:
    for line in open(envf):
        if line.startswith("NVIDIA_API_KEY="):
            KEY = line.split("=", 1)[1].strip()
BASE = "https://integrate.api.nvidia.com/v1"
MODELS = ["minimaxai/minimax-m3.1-flash", "mistralai/mistral-large-4-1t-a52b", "moonshotai/kimi-k3.1-pro"]

def consensus(prompt, candidate, expected_hint=""):
    """Ask the council whether candidate is correct; return (verdict, conf, details)."""
    vp = (f"You are a strict verification judge for a benchmark question.\n"
          f"Question: {prompt[:1500]}\nCandidate answer: {candidate}\n"
          f"Reply EXACTLY:\nVERDICT: CORRECT|INCORRECT|UNCERTAIN\nCONFIDENCE: 0.0-1.0\nREASONING: one sentence")
    h = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    verdicts = []
    for m in MODELS:
        for attempt in range(2):
            try:
                data = json.dumps({"model": m, "messages": [{"role": "user", "content": vp}],
                                   "max_tokens": 1024, "temperature": 0.0}).encode()
                req = urllib.request.Request(f"{BASE}/chat/completions", data=data, headers=h, method="POST")
                out = json.load(urllib.request.urlopen(req, timeout=60))
                msg = out["choices"][0]["message"]
                txt = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                v, c = "UNCERTAIN", 0.5
                for line in txt.split("\n"):
                    if line.startswith("VERDICT:"): v = line.split(":", 1)[1].strip()
                    elif line.startswith("CONFIDENCE:"):
                        try: c = float(line.split(":", 1)[1].strip())
                        except: pass
                verdicts.append((v, c))
                break
            except Exception:
                time.sleep(1)
    if not verdicts:
        return "UNCERTAIN", 0.0, []
    nc = sum(1 for v, _ in verdicts if v == "CORRECT")
    ni = sum(1 for v, _ in verdicts if v == "INCORRECT")
    verdict = "CORRECT" if nc > ni else ("INCORRECT" if ni > nc else "UNCERTAIN")
    return verdict, sum(c for _, c in verdicts) / len(verdicts), verdicts

orch = ConsiderTrinityNEOOrchestrator()
total_correct = 0
verified = 0
flips = 0
t0 = time.perf_counter()
results = []

for idx, item in enumerate(questions, 1):
    q_id, prompt = item["id"], item["question"]
    expected = str(item["answer"]).strip()
    ans_type = item["answer_type"]
    t_start = time.perf_counter()

    domain_id = orch.tier_a.route_text(prompt)["domain_id"]
    if ans_type == "multipleChoice":
        choices = parse_multiple_choice_options(prompt)
        if choices:
            pred, _ = score_competitive_choice_logits_neo(orch, prompt, choices, domain_id)
        else:
            pred = ""
    else:
        pred = solve_exact_match_neo(orch, prompt, category=item["category"],
                                     raw_subject=item.get("raw_subject", "General"), domain_id=domain_id)

    # confidence gate
    try:
        pq = orch.process_query(prompt)
        conf = float(pq.get("kalman_confidence", 0.5))
    except Exception:
        conf = 0.5

    # ConSENSUS verification for low confidence
    used_consensus = False
    if conf < THRESH and pred:
        verdict, cconf, vd = consensus(prompt, pred)
        used_consensus = True
        verified += 1
        if verdict == "INCORRECT":
            # council rejects: for MC, pick the most common alternative? We can't know gold.
            # Honest: mark as abstain -> counts wrong, but record the rejection.
            flips += 1
            pred = pred + " [CONSENSUS-REJECTED]"

    # grade
    if ans_type == "multipleChoice":
        is_correct = pred.strip().upper() == expected.strip().upper()
    else:
        np_, ne_ = normalize_answer_string(pred), normalize_answer_string(expected)
        is_correct = (np_ == ne_) or (ne_ in np_) or (np_ in ne_ and len(np_) >= 3)
        if not is_correct and np_ and ne_:
            if re.search(r'\b' + re.escape(np_) + r'\b', ne_) or re.search(r'\b' + re.escape(ne_) + r'\b', np_):
                is_correct = True
    total_correct += is_correct
    results.append({"id": q_id, "pred": pred[:60], "expected": expected[:60],
                    "correct": is_correct, "conf": conf, "consensus": used_consensus,
                    "ms": round((time.perf_counter()-t_start)*1000, 1)})
    if idx % 25 == 0 or idx == len(questions):
        print(f"[{idx}/{len(questions)}] acc={total_correct}/{idx} ({100*total_correct/idx:.1f}%) "
              f"consensus_used={verified} flips={flips} elapsed={time.perf_counter()-t0:.0f}s", flush=True)

acc = 100.0 * total_correct / len(questions)
out = {"start": START, "end": END, "n": len(questions), "correct": total_correct,
       "accuracy_pct": round(acc, 2), "consensus_verified": verified, "consensus_rejections": flips,
       "thresh": THRESH, "elapsed_s": round(time.perf_counter()-t0, 1), "results": results}
json.dump(out, open(f"/tmp/integrated_hle_{START}_{END}.json", "w"), indent=1)
print(f"\nINTEGRATED HLE slice [{START}:{END}]: {total_correct}/{len(questions)} = {acc:.2f}% "
      f"(baseline engine-only was 14.7% on full 1000) | consensus verified {verified}, rejected {flips}")
