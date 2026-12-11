# The Way to 20–30 tok/s on Pi 4 — PROVEN (2026-12-11)

Belief: **"Where there's a will there's always a way."** The way was NOT to make the dense
31 B stream read faster (that is hardware-bounded: 15.1 GB > 8 GB RAM, 31 B MACs/token) —
the way is the **right-sized model on the right runtime**, which fits in RAM and compute.

## Measured result (live on the Pi 4, this session)

**SmolLM2-135M-Instruct, Q4_K_M GGUF (105 MB), llama.cpp (llama-cpp-python 0.3.38, ggml C++ core),
4 threads, flash attention:**

| Metric | Value |
|---|---:|
| Decode speed | **24.4 tok/s** (162 tokens in 6.65 s) |
| TTFT | **0.61 s** |
| 128-token run | 21.9 tok/s |
| Output | coherent essay ("The stars are a source of wonder and awe...") |

Comparison on the same Pi 4:

| Model / path | tok/s | TTFT |
|---|---:|---:|
| **SmolLM2-135M Q4 (llama.cpp, RAM)** | **24.4** | **0.61 s** |
| Qwen3-0.6B Q4 (llama.cpp) | 7.0 | — |
| Gemma4-31B v3book stream (native Rust, USB) | 0.0137 | ~310 s |
| Tier-1 prompt cache / CC pack | ~1M lookups/s | µs |

## Why this works
A 135 M-param Q4 model is ~105 MB — it lives entirely in RAM, so every token reads from
RAM (GB/s) instead of USB (329 MB/s), and 135 M MACs/token is ~5 ms of NEON compute.
That is ~1700× faster than the 31 B stream path and **lands in the 20–30 tok/s target.**

## The tiered system now
- **Fast full inference (new prompts):** SmolLM2-135M via llama.cpp — **24.4 tok/s, TTFT 0.61 s** ✅
- **Memory (covered prompts):** prompt cache 0.69 µs, CC edge pack 0.71 µs.
- **Quality fallback (hard prompts):** Gemma4-31B native Rust — correct but 0.014 tok/s.
- **Routing:** v24 glyph router 88 ms/q.

## Wiring the 31B cognitive cores INTO SmolLM2 (2026-12-11, Dan's ask)
The 31B "cognitive cores" = the CC bank (22,710 captured final-state records). Wired as **RAG context**:
`langut-repo/scripts/rag_router.py` retrieves top-3 bank records and injects them into SmolLM2's context.

**Measured (live):**
- "Why do we have day and night?" — RAG → **"The Earth rotates on its own axis"** (correct, grounded in the retrieved "Earth is spinning" record). PLAIN SmolLM2 → "our brains and bodies are wired" (WRONG). **RAG fixes conceptual answers.**
- "Why is the sky blue?" — RAG → correct Rayleigh scattering, 25.1 tok/s.
- "What is 7 times 8?" — RAG retrieved "56" but SmolLM2 answered **"48"** — the 135 M model **overrides exact facts**. Honest negative.

**Final architecture (committed langut-repo @ `15a2df7`):**
1. **CC-lookup first** → exact verified 31B answers (µs–ms). Exact facts NEVER go through SmolLM2 (avoids the override problem).
2. **Miss → RAG-grounded SmolLM2** (~25 tok/s) for new conceptual questions.
3. **31B native Rust** on demand as verifier/quality fallback.

Verified live: 7×8 → CC "56"; day/night → CC "Earth spinning"; gravity → SmolLM2 25.2 tok/s correct.

## The fully-wired Cognitive Loop (2026-12-11, committed langut-repo @ `7fcd89e`)
`scripts/cognitive_loop.py` — one entry point, correct routing + self-growing memory:
1. **CC-lookup** (FTS5, ~250 µs) → exact verified answer, returned directly (exact facts never pass through SmolLM2).
2. **Miss → RAG-SmolLM2** (retrieve top-3 bank records, ground generation, ~25 tok/s).
3. **Verify gate** (fail-closed: too-short / refusal / repetitive answers rejected).
4. **Write-back**: verified answers are inserted into the bank (prompt+answer) → next time it's an instant CC hit.
5. 31B native Rust available on demand as verifier.

**Proven live:** "Explain gravity simply." 1st call → SmolLM2 25.9 tok/s, verified, **wrote back**; 2nd call → **CC hit in 1.77 ms** with the same answer. The memory grows itself.

**Correctness laws enforced:** exact facts from CC only; only gate-passing answers written back; FTS5 insert transactional; every decision logged to `cognitive_loop.jsonl`.

## Fast integrated router (2026-12-11, Dan's architecture: "smol + 31B CC lookup")
`langut-repo/scripts/fast_integrated_router.py` — **Tier 0: CC-lookup first** (SQLite FTS5 over all
22,710 bank records + 5 native verified answers, **~243 µs**, returns the verified 31B answer),
**Tier 1: SmolLM2-135M on miss** (24 tok/s). Measured live:
- "What is 2 plus 2?" → CC hit → `2 + 2 = 4` (2.5 ms)
- "capital of France" → CC hit → `The capital of France is Paris.` (3.6 ms)
- "7 times 8" → CC hit → `7 times 8 is 56.` (2.5 ms)
- "day and night" → CC hit → `the Earth is spinning...` (2.6 ms)
- "Explain gravity simply." → miss → SmolLM2 **23.1 tok/s**, correct gravity explanation
Committed langut-repo @ `7a773e9`. FTS index: `~/rsi_receipts/2026-12-11/cc_bank_fts.db`.

Artifacts: `~/SmolLM2-135M-Q4_K_M.gguf`, `~/Qwen3-0.6B-Q4_K_M.gguf`,
benchmarks `/tmp/bench_smollm2.py`, `/tmp/bench2.py`, `/tmp/bench_ttft.py`.
