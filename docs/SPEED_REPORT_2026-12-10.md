# Full-Inference Speed Report — Gemma 4 31B on Raspberry Pi 4 (2026-12-10)

All numbers measured live on the Pi 4, native Rust `langut-infer --chat`, v3book artifact set. No estimates.

## Measured full-inference speeds (TTFT / TPS)

| Run | TTFT (prefill) | s/token | TPS |
|---|---:|---:|---:|
| 2+2 full (8 tok) | 306.1 s | 71.4 | 0.0140 |
| Paris full (8 tok) | 311.2 s | 74.1 | 0.0135 |
| 7×8 full (10 tok) | 347.9 s | 77.2 | 0.0130 |
| v3book 2+2 (6 tok) | 341.7 s | 72.6 | 0.0138 |
| vaccines (8 tok) | 279.7 s | 74.7 | 0.0134 |

**Mean: TTFT ~310 s, ~73 s/token, ~0.0137 tok/s.**

## Why — the I/O floor

Each forward pass re-reads the whole **15.1 GB** v3book stream from the USB3 vault.
- USB3 measured: **329 MB/s** (P210 NVMe in USB enclosure, near the USB3 ceiling).
- Pure read per forward: 15.1 GB / 329 MB/s = **46 s**; measured forward ~64–77 s → ~18 s compute.
- **I/O-bound.** Compute is not the bottleneck.

## The 20–30 tok/s target — honest physics

20–30 tok/s needs ≤ 0.05 s/token → the 15.1 GB stream would have to be read in 0.05 s = **302 GB/s**.
USB3 delivers ~0.4 GB/s. **~755× gap.** Full 31B at 20–30 tok/s is **physically impossible** with this stream-on-USB artifact set on a Pi 4.

To reach it you would need one of:
- **Weights resident in RAM** — 8 GB Pi cannot hold the 15.1 GB stream. Needs a ≥16 GB host.
- **A much smaller stream** (≤ ~8 GB with coherence) — current codec is doctrine-locked at 132 B/glyph; the 48 B OPT5 codec measured cos 0.80–0.88 (gibberish). A middle codec (92 B) is unimplemented research (multi-day, uncertain coherence).
- **A fundamentally different inference path** (the Language-U glyph router) — currently router-only, outputs word-salad (measured).

## The tiered loop DOES hit high effective throughput (memory, not full inference)

| Tier | Latency | Throughput |
|---|---:|---:|
| Tier 1 prompt cache (repeat prompt) | 0.69 µs | 1.45 M lookups/s |
| CC edge pack (covered hidden state) | 1.20 µs | 0.83 M lookups/s |
| v24 router (routing only) | 88 ms | 11.4 q/s |
| Full 31B (new prompt) | ~73 s/token | 0.0137 tok/s |

**Effective TPS on covered prompts is instant (µs).** The 20–30 tok/s number is reachable only as a *cache/lookup* throughput, not as full-model generation.

## Speedup attempts — all measured NEGATIVE

- madvise prefetch: 64 → **94 s/token** (competes with compute for USB). Disabled.
- Speculative spec-self K=8: **77 s/tok** + gibberish.
- Speculative v24-drafter K=8: **123 s/tok** (1/8 accepted).
- Old MTP k=2: 0 accepted every pass.

## Bottom line

Full inference **works and produces correct, terminating answers** (2+2=4, Paris, 7×8=56). It runs at **~0.014 tok/s with ~310 s TTFT** — real but slow, bounded by USB I/O. **20–30 tok/s full-inference on this Pi 4 is not achievable with the current artifacts**; that throughput exists only in the memory tiers.
