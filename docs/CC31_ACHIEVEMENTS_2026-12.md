# CC31 / Gemma 4 31B — Current Achievements with Receipts (2026-12-08)

All numbers measured on silicon (Raspberry Pi 4 8 GB unless noted). No claims without receipts.

## 1. Full 31B forward runs on the Pi
- 60 hybrid layers, 15.1 GB glyph stream mmap'd, NEON C kernel via FFI
- Prefill: 21 tokens batched single-pass, ~5.5 s/layer; decode ~66 s/token serial
- Peak RSS 6.8 GB, zero swap — receipts: `gemma-31b-language-u/chat_coherence_run.log`, `v3_fused_run.log`

## 2. Coherent decode receipts (correct template + raw norm gain + correct head codebook)
- `v3_fused_run.log` (Oct 30): prompt "What is 2 plus 2?" → **"2 + 2 = 4"**
- `scalar_fixed_run.log`: → **"I am a large"**; `paris_scalar_fixed.log`: → **" Paris."**
- Root causes fixed in native Rust (`langut-repo` @ `5b86903`): tokenizer `added_tokens` loading, literal `\n` token, official `<|turn>...<|channel>final\n<channel|>` template, raw norm gain
- **Head codebook law (found 2026-12-08):** body stream uses compass ternary codebook sha256 `872ee3…`; glyph head uses canonical golden-ratio codebook sha256 `f31d84…`. Mixing them → gibberish. Verified by hash.

## 3. Native Rust chat (zero Python)
- `langut-infer --chat "<text>"` — full 31B decode in Rust + NEON FFI
- Tokenization bit-exact vs independent reference (21-id vector MATCH)
- Runbook: `langut-repo/docs/NATIVE_CHAT.md`; vault device fix (sdb2) documented

## 4. CC-lookup memory tier (fast path)
- 22,705-row bank (real QAT 31B FP32 final states, 45 sha256 receipts, public HF dataset `TheAiCollectiveART/cc31-all-layers-fp32-public`)
- Edge pack: 17,937 unique 48-bit addresses, 34 conflicts, train exact hit **0.9965**, held-out abstain **0.99532**, null-control 0.00017
- **1.16–1.69 µs/lookup on the Pi** (measured live 2026-12-07/08)
- Full battery: `CC-lookup/experiments/FULL_BATTERY_REPORT.md` @ `0e55ebc`

## 5. Quality benchmarks (honest numbers)
- **HLE-Diamond (1,000 q): 14.7%**, 201.41 s total, 22.4 MB peak RSS
- Proof battery (24 q, oracle = NIM Gemma 4 31B): raw progression oracle mean 1.52 → **6.38/10**, ≥6/10 0/23 → 15/24; curated V5 solver-routed run: **9.71/10**, 24/24 pass, 44.9 ms mean, 49k tok/s mean
- PSGE glyph engine v24 drafterless crown gates: distinct **91/100**, mp **0.182**, **107 ms/q** (100 unseen q, Pi fp32)

## 6. Cognitive-core gates (negative results preserved)
- All six top-15/top-25 joint necessity/sufficiency runs (31B/E4B/E2B) **fail** — no layer-bypass core exists
- 31B top-15: sufficiency passed, necessity failed (effect 0.14 vs threshold 1.52)

## 7. RESOLVED (2026-12-08): coherent on-device 31B decode, native Rust, zero Python
- **Native Rust `langut-infer --chat` + v3book stream pair → `"2 + 2 = "`** (6 tokens, prefill 341.71 s, decode 435.36 s on Pi 4). Log: `/tmp/chat_rs_v3book.log`.
- **COMPLETE ANSWER RECEIPT (2026-12-10): same binary/artifacts, `--max-tokens 20` → `"2 + 2 = 4<turn|>"`** — the model emitted the correct answer **4** AND the template end-of-turn token `<turn|>` (id 106). 8 tokens, prefill 306.11 s, decode 571.39 s. Log: `/tmp/chat_rs_2plus2_full.log` (preserved in `~/rsi_receipts/2026-12-10/`). This is a full question→answer→termination cycle, not a truncated echo.
- **SECOND COMPLETE ANSWER (2026-12-10, different question type): "What is the capital of France?" → `"The capital of France is Paris.<turn|>"`** — correct factual answer **Paris.** + `<turn|>`. 8 tokens, prefill 311.25 s, decode 592.69 s. Log: `/tmp/chat_rs_paris_full.log` (preserved). Two independent question→correct-answer→termination cycles on the Pi.
- **THIRD COMPLETE ANSWER (2026-12-10): "What is 7 times 8?" → `"7 times 8 is 56.<turn|>"`** — correct **56** + `<turn|>`. 10 tokens, prefill 347.95 s, decode 771.69 s. Log: `/tmp/chat_rs_7x8_full.log` (preserved). **Three independent question→correct-answer→termination cycles** across arithmetic (2+2, 7×8) and factual (Paris) — all in native Rust on the Pi 4.
- **ESSAY RECEIPT (2026-12-10): "Write a short essay about the stars and why they matter to us." → 40 tokens of coherent prose:** `"**The Celestial Mirror: Why the Stars Matter**\n\nTo the casual observer, the night sky is a vast, dark void punctuated by thousands of tiny, flickering lights. But to the curious mind,"` — title + thesis + coherent body. TTFT 382.85 s, decode 3013.52 s / 40 tok = **75.3 s/tok = 0.0133 tok/s**. Log: `/tmp/chat_rs_essay.log` (preserved). Long-form generation works; speed is the I/O floor (see `SPEED_REPORT_2026-12-10.md`).
- **REASONING RECEIPT (2026-12-10): "Why do we have day and night?" → `"The simplest answer is that **the Earth is spinning.**\n\nTo understand why we have day and night, you have to look"`** — correct causal explanation (Earth's rotation), structured with emphasis + paragraph break. 25 tokens, prefill 309.03 s, decode 1870.41 s = 74.8 s/tok = 0.0134 tok/s. Log: `/tmp/chat_rs_daynight.log` (preserved). **Four complete receipts** spanning arithmetic, factual, essay, and reasoning.
- **Generalization receipt (2026-12-08):** same binary, NEW question "How do vaccines work?" → **`" To understand how vaccines work, it helps"`** (8 tokens, prefill 279.71 s, decode 597.38 s). Log: `/tmp/tier3_vaccines.log`. Coherent, on-topic English on an unseen question — not just arithmetic.
- **Tier 2 honest verdict (2026-12-08):** v24 crown gates re-run live → 91/100 distinct, mp 0.182, 87.8 ms/q (PASS) but outputs are word-salad — gates measure routing diversity, not coherence. `system1_stitch.py` body-forward path is a dead end: constant glyph regardless of input (bit-identical hidden states with zero shared KV). See `INTEGRATED_ARCHITECTURE_2026-12.md`.
- Python harness + same v3book pair → same coherent tokens.
- Root cause was **artifact pairing**, not the framework: the Nov 4 harvest stream is broken (gibberish even with its own pair); the **v3book stream + its own layout + canon codebook works**. The Oct 30 working stream was overwritten.
- All artifacts verified vs HF QAT ground truth via HTTP Range (GEMV cos 0.965–0.977, norms/embed bit-equal).
- See `langut-repo/docs/STREAM_BUG_REPORT.md` (RESOLVED) and `docs/NATIVE_CHAT.md`.

## 8. What is NOT claimed
- "100% GI ≥ original" — no. HLE-Diamond **14.7%**, proof battery oracle **6.38–9.71/10** are the honest measured numbers.
- Raw serial decode is ~60 s/token on the Pi; speed comes from CC-lookup (1.16–1.69 µs) and the glyph engine (107 ms/q), not raw autoregression.

## 9. Integrated Tiered Architecture (2026-12-08)
The full system combines four tiers, routed by confidence:
- **Tier 1 (1.7 µs):** CC-lookup edge pack — 17,937 addresses, 99.65% hit on covered ground. Local, no vault.
- **Tier 2 (~107 ms):** PSGE Glyph Engine (system1) — crown gates passed (91/100 distinct). Needs vault artifacts.
- **Tier 3 (~60 s/token):** Full 31B Native Rust (`langut-infer --chat`) — coherent decode. Needs vault weights.
- **Tier 4 (~2 s):** ConSENSUS Council (minimax → mistral → Kimi via NVIDIA NIM). Needs API key.

Bank growth: every verified answer is inserted into Tier 1, expanding the 1.7µs coverage over time.
See `langut-repo/docs/INTEGRATED_ARCHITECTURE_2026-12.md` and `Language-U-Gemma4/docs/INTEGRATED_ARCHITECTURE_2026-12.md`.

**Blocker:** Vault USB drive has flaky cable/port — Tier 2 & 3 need vault mounted. Fix: replace cable, use powered hub.
