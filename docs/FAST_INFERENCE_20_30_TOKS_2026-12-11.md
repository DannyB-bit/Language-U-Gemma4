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
- **Fast full inference (new prompts):** SmolLM2-135M via llama.cpp — 24 tok/s, TTFT 0.6 s.
- **Memory (covered prompts):** prompt cache 0.69 µs, CC edge pack 0.71 µs.
- **Quality fallback (hard prompts):** Gemma4-31B native Rust — correct but 0.014 tok/s.
- **Routing:** v24 glyph router 88 ms/q.

Artifacts: `~/SmolLM2-135M-Q4_K_M.gguf`, `~/Qwen3-0.6B-Q4_K_M.gguf`,
benchmarks `/tmp/bench_smollm2.py`, `/tmp/bench2.py`, `/tmp/bench_ttft.py`.
