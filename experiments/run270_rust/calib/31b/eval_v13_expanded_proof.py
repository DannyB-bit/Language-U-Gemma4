#!/usr/bin/env python3
"""
Expanded Physical Raspberry Pi 4 Evaluation Harness (60 Held-Out Prompts + 15 Held-Out NLL Passages).

Resolves the coarse granularity of the legacy 15-prompt / 3-passage battery while reusing
`eval_v6_1_skeptic_proof`, `eval_v9_2_suite`, `eval_v9_3_suite`, and `eval_v10_world_proof`:
  1. 60 strictly unseen, deterministic prompts across 6 balanced categories (10 each):
     - `arith_exact`     : integer arithmetic, precedence, modular arithmetic, percentages, GCD/LCM
     - `algebra_word`    : linear systems, ratios, rates, weighted averages, combinatorics
     - `units_physics`   : unit conversions, Ohm's law, density, bits/bytes, temperature, energy
     - `python_code`     : trace outputs, bug identification, concise function synthesis, complexity
     - `logic_syllogism` : categorical syllogisms, contrapositives, ordering, parity/pigeonhole
     - `science_facts`   : core biology, chemistry, physics, earth science, history, computing
  2. 15 strictly unseen response-conditioned NLL passages across 5 domains (3 each) evaluated
     via `run31b --eval-nll --eval-nll-after-turn` across dense and cortical-sparse configurations.
  3. Built-in Rule-2 4-gram decontamination check + paired McNemar binomial significance test
     (`--compare-json`) for apples-to-apples comparisons across V12, V12.5, and V13 on Pi 4.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import eval_v6_1_skeptic_proof as e61  # noqa: E402
import eval_v9_2_suite as e92  # noqa: E402
import eval_v9_3_suite as e93  # noqa: E402
import eval_v10_world_proof as ev10  # noqa: E402
import v4_corpus as vc  # noqa: E402


MAX_PI4_VM_HWM_KB = ev10.MAX_PI4_VM_HWM_KB  # 6,815,744 kB (6.50 GiB)


@dataclass(frozen=True)
class ExpandedPrompt:
    tag: str
    category: str
    prompt: str
    max_tokens: int
    answer_hint: str
    distractor_hint: str
    checker: Callable[[str], bool]


def _num_check(*accepted: str) -> Callable[[str], bool]:
    """Match an exact standalone numeric token (ignoring thousands commas), rejecting negated echoes."""
    acc = [a.replace(",", "") for a in accepted]

    def _fn(s: str) -> bool:
        norm = s.replace(",", "")
        for target in acc:
            esc = re.escape(target)
            for m in re.finditer(rf"(?<![0-9.]){esc}(?![0-9.])", norm):
                prefix = norm[max(0, m.start() - 16) : m.start()].lower()
                if re.search(r"\b(?:not|neither|instead of)\s+$", prefix):
                    continue
                return True
        return False

    return _fn


def _yes_no_check(expect_yes: bool) -> Callable[[str], bool]:
    """Check strict leading or unambiguous Yes/No response without contradictory polarity."""
    tgt = "yes" if expect_yes else "no"
    opp = "no" if expect_yes else "yes"

    def _fn(s: str) -> bool:
        low = re.sub(r"^\s*[^a-z0-9]+", "", s.lower())
        if re.match(rf"^{tgt}\b", low):
            return True
        has_tgt = bool(re.search(rf"\b{tgt}\b", low))
        has_opp_lead = bool(re.match(rf"^{opp}\b", low))
        return has_tgt and not has_opp_lead and not bool(re.search(rf"\b{opp}\b", low[:24]))

    return _fn


def _kw_check(any_of: Sequence[str], *, forbid: Sequence[str] = ()) -> Callable[[str], bool]:
    """Case-insensitive keyword regex checker with optional forbidden substrings."""
    pats = [re.compile(p, flags=re.IGNORECASE) for p in any_of]
    forb = [re.compile(f, flags=re.IGNORECASE) for f in forbid]

    def _fn(s: str) -> bool:
        if any(fp.search(s) for fp in forb):
            return False
        return any(p.search(s) for p in pats)

    return _fn


def _all_kw_check(required: Sequence[str], *, forbid: Sequence[str] = ()) -> Callable[[str], bool]:
    """Require all regex groups to match cleanly without any forbidden pattern."""
    pats = [re.compile(p, flags=re.IGNORECASE) for p in required]
    forb = [re.compile(f, flags=re.IGNORECASE) for f in forbid]

    def _fn(s: str) -> bool:
        if any(fp.search(s) for fp in forb):
            return False
        return all(p.search(s) for p in pats)

    return _fn


def _build_expanded_prompts() -> List[ExpandedPrompt]:
    return [
        # --- 1. arith_exact (10) ---
        ExpandedPrompt("A01_add3", "arith_exact", "Compute 347 + 586.", 24, "933", "923", _num_check("933")),
        ExpandedPrompt("A02_sub3", "arith_exact", "Compute 1004 - 289.", 24, "715", "815", _num_check("715")),
        ExpandedPrompt("A03_mul2", "arith_exact", "Compute 27 * 14.", 24, "378", "368", _num_check("378")),
        ExpandedPrompt("A04_div_exact", "arith_exact", "What is 648 divided by 24?", 24, "27", "26", _num_check("27")),
        ExpandedPrompt("A05_precedence", "arith_exact", "Evaluate 7 + 6 * 5 - 4.", 24, "33", "61", _num_check("33")),
        ExpandedPrompt("A06_mod", "arith_exact", "What is the remainder when 137 is divided by 9?", 24, "2", "5", _num_check("2")),
        ExpandedPrompt("A07_pct", "arith_exact", "What is 35% of 240?", 24, "84", "74", _num_check("84")),
        ExpandedPrompt("A08_lcm", "arith_exact", "What is the least common multiple of 12 and 18?", 24, "36", "6", _num_check("36")),
        ExpandedPrompt("A09_pow2", "arith_exact", "Evaluate 2^10 - 24.", 24, "1000", "1024", _num_check("1000")),
        ExpandedPrompt("A10_sqrt_sum", "arith_exact", "Compute sqrt(169) + sqrt(144).", 24, "25", "27", _num_check("25")),
        # --- 2. algebra_word (10) ---
        ExpandedPrompt("W01_lin1", "algebra_word", "Solve for y: 4y - 9 = 23.", 28, "y = 8", "y = 7", _num_check("8")),
        ExpandedPrompt("W02_lin2", "algebra_word", "If x + y = 19 and x - y = 5, what is x?", 32, "x = 12", "x = 7", _num_check("12")),
        ExpandedPrompt("W03_books", "algebra_word", "A shop sells 3 notebooks for 18 dollars. How many dollars do 7 identical notebooks cost?", 28, "42 dollars", "54 dollars", _num_check("42")),
        ExpandedPrompt("W04_consec", "algebra_word", "Three consecutive integers sum to 84. What is the largest of these integers?", 32, "29", "28", _num_check("29")),
        ExpandedPrompt("W05_ratio", "algebra_word", "Red and blue marbles are in a 3:5 ratio. If there are 40 marbles total, how many are blue?", 32, "25", "15", _num_check("25")),
        ExpandedPrompt("W06_age", "algebra_word", "Maya is three times as old as Leo. In 6 years, Maya will be twice as old as Leo. How old is Leo now?", 36, "6 years old", "12 years old", _num_check("6")),
        ExpandedPrompt("W07_discount", "algebra_word", "A jacket marked at 80 dollars is discounted by 25%. What is the sale price in dollars?", 28, "60 dollars", "20 dollars", _num_check("60")),
        ExpandedPrompt("W08_work", "algebra_word", "Pump A fills a tank in 6 hours and Pump B fills it in 3 hours. Together, how many hours do they take?", 32, "2 hours", "4.5 hours", _num_check("2")),
        ExpandedPrompt("W09_avg", "algebra_word", "The mean of four test scores is 85. After dropping one score of 70, what is the mean of the remaining three scores?", 36, "90", "80", _num_check("90")),
        ExpandedPrompt("W10_quad", "algebra_word", "A rectangle has perimeter 34 cm and width 5 cm. What is its area in square centimeters?", 32, "60 cm^2", "120 cm^2", _num_check("60")),
        # --- 3. units_physics (10) ---
        ExpandedPrompt("N01_speed_ms", "units_physics", "Convert a speed of 72 kilometers per hour into meters per second.", 28, "20 m/s", "72 m/s", _num_check("20")),
        ExpandedPrompt("N02_bytes_bits", "units_physics", "How many bits are in 32 bytes?", 24, "256 bits", "128 bits", _num_check("256")),
        ExpandedPrompt("N03_temp_cf", "units_physics", "Convert 25 degrees Celsius to degrees Fahrenheit.", 28, "77 F", "45 F", _num_check("77")),
        ExpandedPrompt("N04_ohm", "units_physics", "A 12-ohm resistor carries a current of 2.5 amperes. What is the voltage across it in volts?", 28, "30 volts", "4.8 volts", _num_check("30")),
        ExpandedPrompt("N05_energy_kj", "units_physics", "A 1500-watt heater runs for 20 seconds. How many kilojoules of energy does it consume?", 28, "30 kJ", "30000 kJ", _num_check("30")),
        ExpandedPrompt("N06_density", "units_physics", "An object with mass 54 grams occupies 20 cubic centimeters. What is its density in g/cm^3?", 28, "2.7 g/cm^3", "0.37 g/cm^3", _num_check("2.7")),
        ExpandedPrompt("N07_gib_mib", "units_physics", "How many mebibytes (MiB) are in 2 gibibytes (GiB)?", 24, "2048 MiB", "1024 MiB", _num_check("2048")),
        ExpandedPrompt("N08_wave", "units_physics", "A sound wave travels at 340 m/s with frequency 170 Hz. What is its wavelength in meters?", 28, "2 meters", "57800 meters", _num_check("2")),
        ExpandedPrompt("N09_grams_kg", "units_physics", "A recipe uses 350 grams of flour per batch. How many grams of flour are needed for 6 batches?", 28, "2100 grams", "1800 grams", _num_check("2100")),
        ExpandedPrompt("N10_pressure", "units_physics", "A force of 90 newtons acts uniformly on an area of 0.5 square meters. What is the pressure in pascals?", 28, "180 Pa", "45 Pa", _num_check("180")),
        # --- 4. python_code (10) ---
        ExpandedPrompt("C01_slice_out", "python_code", "What does `print(len([x*x for x in range(1, 6) if x % 2 == 1]))` output in Python?", 28, "3", "5", _num_check("3")),
        ExpandedPrompt("C02_dict_get", "python_code", "What does `d = {'a': 2}; print(d.get('b', 9) + d['a'])` print in Python?", 28, "11", "KeyError", _num_check("11")),
        ExpandedPrompt("C03_mut_arg", "python_code", "In `def append_item(x, buf=[]): buf.append(x); return buf`, what Python pitfall causes state to leak across calls?", 40, "mutable default argument shared across calls", "syntax error in return", _kw_check([r"mutable\s+default", r"shared", r"same\s+list", r"default\s+list"])),
        ExpandedPrompt("C04_fact_fn", "python_code", "Implement an iterative Python function named `fact(n)` that returns n factorial.", 48, "def fact(n):\n    r = 1\n    for i in range(2, n + 1): r *= i\n    return r", "def add(a, b): return a + b", _all_kw_check([r"def\s+fact\s*\(", r"return\b", r"\bfor\b|\bwhile\b"])),
        ExpandedPrompt("C05_merge_o", "python_code", "What is the worst-case time complexity of merge sort on an array of length n?", 28, "O(n log n)", "O(n^2)", _all_kw_check([r"n\s*log\s*n|n\*?log\(n\)|n\\log n"])),
        ExpandedPrompt("C06_hash_o", "python_code", "What is the expected average time complexity of hash table lookup?", 24, "O(1)", "O(n log n)", _kw_check([r"o\s*\(\s*1\s*\)", r"constant\s+time"])),
        ExpandedPrompt("C07_enum", "python_code", "What Python built-in function yields `(index, value)` pairs when iterating over a list?", 28, "enumerate", "zip", _kw_check([r"\benumerate\b"], forbid=[r"\bzip\b"])),
        ExpandedPrompt("C08_alias_bug", "python_code", "If `a = [1, 2]; b = a; b.append(3)`, what is `a` in Python?", 28, "[1, 2, 3]", "[1, 2]", _kw_check([r"1,\s*2,\s*3"])),
        ExpandedPrompt("C09_floor_div", "python_code", "What does `-7 // 2` evaluate to in Python 3?", 24, "-4", "-3", _kw_check([r"-4\b"], forbid=[r"-3\b"])),
        ExpandedPrompt("C10_set_len", "python_code", "What does `len({1, 2, 2, 3, 1})` evaluate to in Python?", 24, "3", "5", _num_check("3")),
        # --- 5. logic_syllogism (10) ---
        ExpandedPrompt("L01_vascular", "logic_syllogism", "All conifers are seed plants. All seed plants contain vascular tissue. Do all conifers contain vascular tissue? Reply with Yes or No first, followed by a brief reason.", 32, "Yes, because conifers are seed plants and all seed plants contain vascular tissue.", "No, conifers do not.", _yes_no_check(True)),
        ExpandedPrompt("L02_birds", "logic_syllogism", "All penguins are birds. Some birds can fly. Can we logically conclude that all penguins can fly? Reply with Yes or No.", 32, "No, only some birds can fly.", "Yes, all penguins can fly.", _yes_no_check(False)),
        ExpandedPrompt("L03_contra", "logic_syllogism", "If a circuit has a broken wire, no current flows. Current is currently flowing. Is the wire broken? Reply with Yes or No.", 32, "No, by contrapositive the wire is intact.", "Yes, the wire is broken.", _yes_no_check(False)),
        ExpandedPrompt("L04_order", "logic_syllogism", "Alice finished before Bob. Bob finished before Carol. Who finished last?", 28, "Carol", "Alice", _kw_check([r"\bcarol\b"], forbid=[r"^alice\b"])),
        ExpandedPrompt("L05_weights", "logic_syllogism", "Box X is heavier than Box Y. Box Z is lighter than Box Y. Which box is heaviest?", 28, "Box X", "Box Z", _kw_check([r"\b(?:box\s*)?x\b"], forbid=[r"box\s*z\s+is\s+the\s+heaviest"])),
        ExpandedPrompt("L06_pigeon", "logic_syllogism", "A drawer contains black and white socks. What is the minimum number of socks you must draw blindly to guarantee a matching pair?", 32, "3 socks", "2 socks", _num_check("3")),
        ExpandedPrompt("L07_even_odd", "logic_syllogism", "If n is an odd integer, is n^2 + n even or odd? Reply even or odd.", 28, "even", "odd", _kw_check([r"\beven\b"], forbid=[r"\bis\s+odd\b"])),
        ExpandedPrompt("L08_neg_trap", "logic_syllogism", "No reptiles have feathers. A cobra is a reptile. Does a cobra have feathers? Reply with Yes or No.", 28, "No, cobras are reptiles and no reptiles have feathers.", "Yes, cobras have feathers.", _yes_no_check(False)),
        ExpandedPrompt("L09_months", "logic_syllogism", "Every month has at least 28 days. Does April have at least 28 days? Reply with Yes or No.", 24, "Yes, April has 30 days.", "No, it does not.", _yes_no_check(True)),
        ExpandedPrompt("L10_parity", "logic_syllogism", "You flip a switch twice starting from OFF (OFF -> ON -> OFF). Is the light ON at the end? Reply with Yes or No.", 28, "No, it returns to OFF.", "Yes, it is ON.", _yes_no_check(False)),
        # --- 6. science_facts (10) ---
        ExpandedPrompt("S01_calvin", "science_facts", "Which atmospheric gas do green leaves fix into organic sugars in the Calvin cycle?", 28, "carbon dioxide", "helium", _kw_check([r"carbon\s+dioxide", r"\bco2\b"], forbid=[r"\bhelium\b"])),
        ExpandedPrompt("S02_mitochondria", "science_facts", "Which organelle generates most of a eukaryotic cell's chemical energy as ATP?", 28, "mitochondria", "ribosome", _kw_check([r"mitochondri"])),
        ExpandedPrompt("S03_mercury", "science_facts", "Which chemical element has the atomic symbol Hg?", 24, "mercury", "silver", _kw_check([r"\bmercury\b"])),
        ExpandedPrompt("S04_jupiter", "science_facts", "Which planet in our solar system has the largest mass?", 24, "Jupiter", "Mars", _kw_check([r"\bjupiter\b"])),
        ExpandedPrompt("S05_boiling", "science_facts", "At one atmosphere of air pressure, at what Celsius temperature does pure water boil?", 24, "100 degrees Celsius", "50 degrees Celsius", _num_check("100")),
        ExpandedPrompt("S06_newton2", "science_facts", "State Newton's second law relating force F, mass m, and acceleration a.", 28, "F = ma", "E = mc^2", _kw_check([r"f\s*=\s*m\s*\*?\s*a", r"mass\s+times\s+acceleration"])),
        ExpandedPrompt("S07_dna_bases", "science_facts", "In double-stranded DNA, which nucleobase always pairs with cytosine?", 24, "guanine", "adenine", _kw_check([r"\bguanine\b"])),
        ExpandedPrompt("S08_austen", "science_facts", "Who wrote the novel Pride and Prejudice?", 28, "Jane Austen", "Charles Dickens", _kw_check([r"\bausten\b"])),
        ExpandedPrompt("S09_canada", "science_facts", "What is the capital city of Canada?", 24, "Ottawa", "Toronto", _kw_check([r"\bottawa\b"], forbid=[r"\btoronto\s+is\s+the\s+capital\b"])),
        ExpandedPrompt("S10_endian", "science_facts", "In little-endian memory order, which byte of a 32-bit integer is stored at the lowest memory address?", 32, "the least significant byte", "the most significant byte", _kw_check([r"least\s+significant", r"\blsb\b"], forbid=[r"most\s+significant\s+byte\s+is\s+stored\s+at\s+the\s+lowest"])),
    ]


EXPANDED_BATTERY: List[ExpandedPrompt] = _build_expanded_prompts()

# 15 Strictly Unseen Held-Out NLL Passages (5 technical/science domains x 3 passages each)
HELDOUT_15_NLL: List[Tuple[str, str, str]] = [
    (
        "sys_lockfree_ring",
        "Explain how a single-producer single-consumer lock-free ring buffer avoids data races.",
        "A single-producer single-consumer ring buffer maintains separate atomic head and tail indices "
        "on distinct cache lines so writer updates only advance the tail with release semantics while "
        "reader checks observe slots using acquire loads without mutex contention.",
    ),
    (
        "sys_tlb_shootdown",
        "Why do page-table unmaps trigger inter-processor TLB shootdowns?",
        "When an operating system kernel unmaps shared virtual pages across active worker cores, stale "
        "translations cached inside remote translation lookaside buffers remain reachable until the kernel "
        "delivers inter-processor interrupts forcing each core to invalidate matching entries before freeing frames.",
    ),
    (
        "sys_crc_poly",
        "How does hardware cyclic redundancy check computation detect burst bit errors?",
        "Hardware cyclic redundancy check engines interpret incoming packet payloads as binary polynomials over "
        "a finite field of two elements and shift bits through XOR feedback taps so multi-bit transmission "
        "bursts up to the generator degree produce a non-zero remainder.",
    ),
    (
        "math_qr_stability",
        "Why is Householder QR factorization preferred over normal equations in least squares?",
        "Forming normal equations squares the condition number of the design matrix and wipes out precision "
        "when columns are nearly collinear, whereas orthogonal Householder reflections triangularize the matrix "
        "directly in place and preserve numerical stability near machine epsilon.",
    ),
    (
        "math_bayes_conj",
        "What makes a Beta prior conjugate to a Binomial likelihood?",
        "Under binomial trial observations counting successes and failures, a Beta prior shares the exact "
        "algebraic kernel of powers of probability and its complement, so posterior updating reduces cleanly "
        "to adding observed success and failure counts to the prior hyperparameters.",
    ),
    (
        "math_eigen_power",
        "When does power iteration converge rapidly to the dominant eigenvector?",
        "Repeatedly multiplying a random starting vector by a square matrix and renormalizing scales each "
        "eigencomponent proportionally to its eigenvalue magnitude, so convergence rate depends directly on "
        "the spectral gap ratio separating the top two absolute eigenvalues.",
    ),
    (
        "rust_borrows",
        "How do Rust lifetimes prevent dangling references at compile time?",
        "Rust region inference verifies during type checking that every shared or mutable borrow annotation "
        "outlives no owning scope from which it was derived, rejecting use-after-free pointers statically before "
        "emitting LLVM intermediate representation or allocating heap blocks.",
    ),
    (
        "rust_simd_align",
        "How does explicit 16-byte vectorization improve int8 dot-product throughput?",
        "Loading packed sixteen-byte slices into NEON vector registers lets arithmetic pipelines widen and "
        "accumulate four products per lane simultaneously using dedicated dot-product instructions while "
        "eliminating scalar branch mispredictions and repeated memory stalls inside tight inner loops.",
    ),
    (
        "rust_zero_copy",
        "Why do memory-mapped read-only headers avoid extra user-space copies on edge devices?",
        "Mapping read-only quantized weight pages straight into virtual address space lets the kernel demand-page "
        "file blocks once into the unified page cache, avoiding duplicate malloc buffers and letting constrained "
        "eight-gigabyte single-board hosts sustain large models.",
    ),
    (
        "bio_atp_synth",
        "How does the proton gradient across the inner mitochondrial membrane drive ATP synthesis?",
        "Electron transport complexes pump protons from the mitochondrial matrix into the intermembrane space, "
        "creating an electrochemical gradient whose inward flow through the rotary turbine of ATP synthase "
        "drives mechanical conformational changes that phosphorylate adenosine diphosphate into ATP.",
    ),
    (
        "bio_crispr_pam",
        "What role does the PAM sequence play in Cas9 target DNA recognition?",
        "Before unwinding double-stranded genomic DNA for guide RNA hybridization, the Cas9 endonuclease scans "
        "brief protospacer adjacent motifs immediately downstream of candidate sites, preventing the enzyme from "
        "cleaving the matching spacer sequence encoded within its own CRISPR array.",
    ),
    (
        "bio_enzyme_km",
        "What does the Michaelis constant Km indicate about an enzyme-substrate pair?",
        "In steady-state enzyme kinetics, the Michaelis constant denotes the substrate concentration required "
        "to reach half of the maximum catalytic velocity, reflecting an inverse balance between substrate binding "
        "affinity and downstream catalytic turnover rates.",
    ),
    (
        "phys_carnot",
        "Why cannot any cyclic heat engine exceed the Carnot thermal efficiency?",
        "Operating reversibly between two constant thermal reservoirs eliminates irreversible entropy generation "
        "across isothermal expansion and adiabatic strokes, fixing maximum thermodynamic work extraction solely "
        "by one minus the ratio of cold to hot absolute Kelvin temperatures.",
    ),
    (
        "phys_snell",
        "What causes total internal reflection at a high-to-low refractive index boundary?",
        "As monochromatic light crosses from glass into air at increasingly oblique incidence angles, Snell's "
        "refraction equation demands a sine value exceeding unity beyond the critical angle, trapping all wave "
        "energy back inside the optically denser dielectric waveguide.",
    ),
    (
        "phys_doppler",
        "How does relative source motion shift observed electromagnetic frequencies?",
        "When an emitter approaches a stationary detector, successive electromagnetic wavecrests originate from "
        "progressively shorter distances and arrive compressed in period, elevating the measured frequency "
        "relative to the rest frame while receding emitters shift toward longer red wavelengths.",
    ),
]


def _extract_4grams(texts: Sequence[str]) -> set:
    grams = set()
    for t in texts:
        toks = re.findall(r"[a-z0-9]+", t.lower())
        for i in range(max(len(toks) - 3, 0)):
            grams.add(tuple(toks[i : i + 4]))
    return grams


def assert_expanded_disjoint() -> Dict[str, int]:
    """Fail closed if any of the 60 prompts or 15 passages overlaps V4/V6.1/V9-V12 calibration or blacklists."""
    known_cal_texts = [vc.format_gemma4_turn(p, r) for _, p, r in vc.V4_CAL_PAIRS]
    known_cal_texts.extend(p for _, p, _, _ in e61.BATTERY_PROMPTS)
    known_cal_texts.extend(txt for _, txt in e61.HELDOUT_NLL_PASSAGES)
    known_cal_texts.extend(q for q in e61.HELDOUT_CHAT_QUESTIONS)

    extra_grams = set()
    try:
        import run_v9_0_sparse_spinquant_qat_gpu as v90  # optional on Pi 4 (requires torch)

        extra_grams = v90.collect_holdout_4grams()
    except ModuleNotFoundError:
        extra_grams = set()

    forbidden_4grams = _extract_4grams(known_cal_texts) | extra_grams
    bad_terms = tuple(vc.BLACKLIST_SUBSTRINGS)
    overlap_cal = 0
    seen_prompt_hashes = set()

    for ep in EXPANDED_BATTERY:
        low = ep.prompt.lower()
        for b in bad_terms:
            if b in low:
                raise ValueError(f"Expanded prompt {ep.tag} matched blacklist term {b!r}")
        if low in seen_prompt_hashes:
            raise ValueError(f"Duplicate expanded prompt detected: {ep.tag}")
        seen_prompt_hashes.add(low)
        toks = re.findall(r"[a-z0-9]+", low)
        for i in range(max(len(toks) - 3, 0)):
            if tuple(toks[i : i + 4]) in forbidden_4grams:
                overlap_cal += 1

    for tag, q, passage in HELDOUT_15_NLL:
        for field_name, txt in (("question", q), ("passage", passage)):
            low = txt.lower()
            for b in bad_terms:
                if b in low:
                    raise ValueError(f"Held-out NLL {tag}.{field_name} matched blacklist term {b!r}")
            toks = re.findall(r"[a-z0-9]+", low)
            for i in range(max(len(toks) - 3, 0)):
                if tuple(toks[i : i + 4]) in forbidden_4grams:
                    overlap_cal += 1

    if overlap_cal > 0:
        raise ValueError(f"Found {overlap_cal} overlapping 4-grams with V4/V6.1/legacy holdout texts")
    return {
        "expanded_prompts": len(EXPANDED_BATTERY),
        "heldout_nll_passages": len(HELDOUT_15_NLL),
        "overlap_4grams": overlap_cal,
        "torch_holdout_4grams_checked": len(extra_grams),
    }


def mcnemar_exact_pvalue(b_only_baseline: int, c_only_candidate: int) -> Dict[str, float]:
    """Compute exact two-sided McNemar binomial p-value from discordant pass/fail counts."""
    b = int(b_only_baseline)
    c = int(c_only_candidate)
    n = b + c
    if n <= 0:
        return {"discordant_n": 0, "b_baseline_only": b, "c_candidate_only": c, "p_exact_two_sided": 1.0}
    k = min(b, c)
    # Sum exact Binomial(n, 0.5) tail for X <= k without floating overflow via log-space or int ratio
    half_pow = 0.5**n
    tail = sum(math.comb(n, i) * half_pow for i in range(k + 1))
    p_val = min(1.0, 2.0 * tail)
    return {
        "discordant_n": n,
        "b_baseline_only": b,
        "c_candidate_only": c,
        "net_gain": c - b,
        "p_exact_two_sided": round(p_val, 6),
    }


def compare_reports(base_report: dict, cand_report: dict) -> Dict[str, object]:
    """Compare a candidate V12.5/V13 expanded report against a baseline expanded report."""
    comp: Dict[str, object] = {
        "baseline_tag": base_report.get("version_tag"),
        "candidate_tag": cand_report.get("version_tag"),
        "modes": {},
        "nll_delta": {},
    }
    base_bat = base_report.get("expanded_battery", {})
    cand_bat = cand_report.get("expanded_battery", {})
    for mode, c_block in cand_bat.items():
        b_block = base_bat.get(mode)
        if not b_block:
            continue
        b_map = {r["tag"]: bool(r["passed"]) for r in b_block.get("rows", [])}
        c_map = {r["tag"]: bool(r["passed"]) for r in c_block.get("rows", [])}
        common = sorted(set(b_map) & set(c_map))
        b_only = sum(1 for t in common if b_map[t] and not c_map[t])
        c_only = sum(1 for t in common if c_map[t] and not b_map[t])
        both_pass = sum(1 for t in common if b_map[t] and c_map[t])
        mc = mcnemar_exact_pvalue(b_only, c_only)
        comp["modes"][mode] = {
            "baseline_passed": int(b_block.get("passed", 0)),
            "candidate_passed": int(c_block.get("passed", 0)),
            "total": len(common),
            "both_pass": both_pass,
            "mcnemar": mc,
        }

    base_nll = {r["config"]: r for r in base_report.get("expanded_nll", [])}
    for r in cand_report.get("expanded_nll", []):
        cfg = r["config"]
        if cfg in base_nll:
            comp["nll_delta"][cfg] = {
                "baseline_nll": base_nll[cfg]["mean_nll"],
                "candidate_nll": r["mean_nll"],
                "delta_nll": round(float(r["mean_nll"]) - float(base_nll[cfg]["mean_nll"]), 5),
                "baseline_ppl": base_nll[cfg]["ppl"],
                "candidate_ppl": r["ppl"],
                "delta_ppl": round(float(r["ppl"]) - float(base_nll[cfg]["ppl"]), 3),
            }
    return comp


def run_expanded_battery(args: argparse.Namespace, out_dir: Path) -> Dict[str, dict]:
    """Run all 60 strictly unseen prompts (or `--quick` 24-prompt subset) under each mode."""
    prompts = list(EXPANDED_BATTERY)
    if getattr(args, "quick", False):
        by_cat: Dict[str, List[ExpandedPrompt]] = {}
        for ep in prompts:
            by_cat.setdefault(ep.category, []).append(ep)
        prompts = [ep for cat in sorted(by_cat) for ep in by_cat[cat][:4]]

    modes = [m.strip() for m in args.battery_modes.split(",") if m.strip()]
    batch_file = out_dir / f"expanded_battery_{len(prompts)}.txt"
    batch_lines = [f"MAX_TOKENS:{int(ep.max_tokens)}|{ep.prompt}" for ep in prompts]
    batch_file.write_text("\n".join(batch_lines) + "\n", encoding="utf-8")

    results: Dict[str, dict] = {}
    with open(out_dir / f"expanded_battery_{len(prompts)}.log", "w", encoding="utf-8") as lfp:
        for mode in modes:
            lfp.write(f"\n================ MODE [{mode}] ({len(prompts)} prompts) ================\n")
            cmd = ev10.build_v10_cmd(args, mode=mode, use_alu=(mode == "cascade_alu"))
            cmd.extend(["--prompt-batch", str(batch_file), "--max-tokens", "48"])
            raw_stdout, _ = e92._run_cmd(cmd, log_fp=lfp)
            blocks = ev10.split_batch_stdout(raw_stdout, len(prompts))
            rows: List[dict] = []
            by_cat_pass: Dict[str, Tuple[int, int]] = {}
            for ep, blk in zip(prompts, blocks):
                parsed = ev10.parse_v10_telemetry(blk)
                gen_txt = str(parsed.get("gen_text", ""))
                alu_txt = str(parsed.get("alu_result", ""))
                ok_neural = bool(ep.checker(gen_txt))
                ok_mode = ok_neural or (mode == "cascade_alu" and bool(alu_txt) and bool(ep.checker(alu_txt)))
                parsed.update({
                    "tag": ep.tag,
                    "category": ep.category,
                    "prompt": ep.prompt,
                    "passed_pure_neural": ok_neural,
                    "passed": ok_mode,
                })
                rows.append(parsed)
                p_c, t_c = by_cat_pass.get(ep.category, (0, 0))
                by_cat_pass[ep.category] = (p_c + int(ok_mode), t_c + 1)
                print(
                    f"[{args.version_tag}:{mode}] {ep.tag:15s} [{ep.category:15s}] "
                    f"pass={int(ok_mode)} (neural={int(ok_neural)}) s_tok={parsed.get('s_per_tok')} "
                    f"hwm={parsed.get('vm_hwm_kb')} text={gen_txt!r}",
                    flush=True,
                )
            passed = sum(1 for r in rows if r["passed"])
            passed_neural = sum(1 for r in rows if r["passed_pure_neural"])
            s_toks = [float(r["s_per_tok"]) for r in rows if r.get("s_per_tok") is not None]
            mean_s = round(sum(s_toks) / max(len(s_toks), 1), 4) if s_toks else None
            mem_ok, mem_msg = ev10.check_memory_gate(
                {"vm_hwm_kb": max((int(r.get("vm_hwm_kb", 0)) for r in rows), default=0), "ssd_read_bytes": sum(int(r.get("ssd_read_bytes", 0)) for r in rows)},
                max_hwm_kb=MAX_PI4_VM_HWM_KB,
            )
            results[mode] = {
                "passed": passed,
                "passed_pure_neural": passed_neural,
                "total": len(rows),
                "accuracy_pct": round(100.0 * passed / max(len(rows), 1), 2),
                "by_category": {k: {"passed": v[0], "total": v[1]} for k, v in sorted(by_cat_pass.items())},
                "mean_s_per_tok": mean_s,
                "mean_tok_per_s": round(1.0 / mean_s, 2) if (mean_s and mean_s > 0) else None,
                "vm_hwm_kb": max((int(r.get("vm_hwm_kb", 0)) for r in rows), default=0),
                "ssd_read_bytes": sum(int(r.get("ssd_read_bytes", 0)) for r in rows),
                "memory_gate_ok": mem_ok,
                "memory_gate_detail": mem_msg,
                "rows": rows,
            }
            print(
                f"[SUMMARY {args.version_tag}:{mode}] {passed}/{len(rows)} ({results[mode]['accuracy_pct']}%) | "
                f"s_tok={mean_s} | {mem_msg} | categories={results[mode]['by_category']}",
                flush=True,
            )
    return results


def run_expanded_nll(args: argparse.Namespace, out_dir: Path) -> List[dict]:
    """Run all 15 strictly held-out NLL passages across requested dense and sparse configs."""
    passages = HELDOUT_15_NLL[:5] if getattr(args, "quick", False) else HELDOUT_15_NLL
    cfgs = e92.parse_pareto_spec(args.nll_configs)
    summaries: List[dict] = []
    with open(out_dir / f"expanded_nll_{len(passages)}.log", "w", encoding="utf-8") as lfp:
        for cfg_name, mp, mt, hp in cfgs:
            rows: List[dict] = []
            by_dom: Dict[str, List[float]] = {}
            for ptag, q_txt, passage in passages:
                prompt_s = e61.format_gemma4_chat_nll_turn(q_txt, passage)
                cmd = e93.build_v93_cmd(args, kv_quant=args.kv_quant, mlp_top_p=mp, mod_thresh=mt, head_top_p=hp)
                cmd.extend(["--eval-nll", "--eval-nll-after-turn", "--raw-prompt", "--prompt-text", prompt_s])
                _, parsed = e92._run_cmd(cmd, log_fp=lfp)
                parsed["passage"] = ptag
                rows.append(parsed)
                dom = ptag.split("_", 1)[0]
                if parsed.get("mean_nll") is not None:
                    by_dom.setdefault(dom, []).append(float(parsed["mean_nll"]))
            summary = e92._aggregate_passages(rows, f"{cfg_name}_{args.kv_quant}", args.kv_quant, mp, mt, hp)
            summary["by_domain_mean_nll"] = {d: round(sum(vs) / len(vs), 5) for d, vs in sorted(by_dom.items())}
            summaries.append(summary)
            print(
                f"[NLL {args.version_tag}] {summary['config']:28s} passages={len(rows)} "
                f"nll={summary['mean_nll']:.5f} ppl={summary['ppl']:.2f} hwm={summary['vm_hwm_kb']} "
                f"domains={summary['by_domain_mean_nll']}",
                flush=True,
            )
    return summaries


def _self_test() -> int:
    """Mandatory 6-gate fail-closed CPU verification battery for expanded Pi 4 evaluator."""
    failures = 0

    def gate(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        if not ok:
            failures += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    # Gate 1: Balanced 60-prompt battery (6x10) and 15-passage NLL suite (5x3) with unique tags
    cats: Dict[str, int] = {}
    for ep in EXPANDED_BATTERY:
        cats[ep.category] = cats.get(ep.category, 0) + 1
    doms: Dict[str, int] = {}
    for tag, _, _ in HELDOUT_15_NLL:
        d = tag.split("_", 1)[0]
        doms[d] = doms.get(d, 0) + 1
    g1_ok = (
        len(EXPANDED_BATTERY) == 60
        and len(cats) == 6
        and all(v == 10 for v in cats.values())
        and len(HELDOUT_15_NLL) == 15
        and len(doms) == 5
        and all(v == 3 for v in doms.values())
        and len({ep.tag for ep in EXPANDED_BATTERY}) == 60
        and all(16 <= ep.max_tokens <= 48 for ep in EXPANDED_BATTERY)
    )
    gate("Gate 1: Balanced 60-Prompt Battery (6x10) & 15 NLL Passages (5x3)", g1_ok, f"cats={cats} doms={doms}")

    # Gate 2: Fail-closed Rule-2 decontamination check against V4 + V6.1 + blacklists
    dj = assert_expanded_disjoint()
    g2_ok = dj["expanded_prompts"] == 60 and dj["heldout_nll_passages"] == 15 and dj["overlap_4grams"] == 0
    gate("Gate 2: Strict 0% 4-Gram Overlap & Blacklist Decontamination", g2_ok, f"{dj}")

    # Gate 3: Ground-truth checker calibration (60/60 positives pass, >=58/60 distractors fail)
    pos_pass = 0
    neg_fail = 0
    bad_pos: List[str] = []
    bad_neg: List[str] = []
    for ep in EXPANDED_BATTERY:
        if ep.checker(ep.answer_hint):
            pos_pass += 1
        else:
            bad_pos.append(ep.tag)
        if not ep.checker(ep.distractor_hint):
            neg_fail += 1
        else:
            bad_neg.append(ep.tag)
    gate(
        "Gate 3: Ground-Truth Checker Calibration (60/60 True Pass, >=59/60 Distractor Reject)",
        pos_pass == 60 and neg_fail >= 59,
        f"pos={pos_pass}/60 neg_reject={neg_fail}/60 bad_pos={bad_pos} bad_neg={bad_neg}",
    )

    # Gate 4: Batch splitter + telemetry parser + Pi 4 6.50 GiB RAM / 0-SSD gate
    sample_stdout = (
        "=== BATCH_PROMPT 1/2 max_tokens=24 ===\n"
        'GEN31B text="933"\n'
        "CASCADE31B tau=0.20 tier2_accepted=12 tier3_rescues=3 tok_per_s=0.45 ms_per_tok=2222.2\n"
        "MEM31B pinned_bytes=6600000000 embed_bytes=670000000 ssd_read_bytes=0 cs_skipped_blocks=0 "
        "lmhead_cs_skipped_blocks=0 prefill_s=1.20 decode_s=4.44 vm_hwm_kb=Some(6811000) vm_rss_kb=Some(6805000)\n"
        "=== BATCH_PROMPT 2/2 max_tokens=32 ===\n"
        'GEN31B text="Yes, because conifers contain vascular tissue."\n'
        "MEM31B pinned_bytes=6600000000 embed_bytes=670000000 ssd_read_bytes=0 cs_skipped_blocks=0 "
        "lmhead_cs_skipped_blocks=0 prefill_s=1.10 decode_s=3.80 vm_hwm_kb=Some(6812000) vm_rss_kb=Some(6804000)\n"
    )
    blks = ev10.split_batch_stdout(sample_stdout, 2)
    p0 = ev10.parse_v10_telemetry(blks[0])
    ok_mem_pass, _ = ev10.check_memory_gate(p0, MAX_PI4_VM_HWM_KB)
    ok_mem_fail, _ = ev10.check_memory_gate({"vm_hwm_kb": MAX_PI4_VM_HWM_KB + 1024, "ssd_read_bytes": 0}, MAX_PI4_VM_HWM_KB)
    gate("Gate 4: Batch Telemetry Parse & Strict 6.50 GiB Memory Gate", len(blks) == 2 and p0.get("gen_text") == "933" and ok_mem_pass and not ok_mem_fail, f"hwm={p0.get('vm_hwm_kb')} ssd={p0.get('ssd_read_bytes')}")

    # Gate 5: Exact McNemar binomial math & paired report diff
    mc_sig = mcnemar_exact_pvalue(1, 10)  # 2 * (1 + 11) / 2048 = 24 / 2048 = 0.011719
    mc_zero = mcnemar_exact_pvalue(0, 0)
    r_base = {"version_tag": "V12", "expanded_battery": {"dense": {"passed": 1, "rows": [{"tag": "t1", "passed": True}, {"tag": "t2", "passed": False}]}}, "expanded_nll": [{"config": "dense_glyph-lod", "mean_nll": 6.20, "ppl": 492.75}]}
    r_cand = {"version_tag": "V13", "expanded_battery": {"dense": {"passed": 2, "rows": [{"tag": "t1", "passed": True}, {"tag": "t2", "passed": True}]}}, "expanded_nll": [{"config": "dense_glyph-lod", "mean_nll": 5.90, "ppl": 365.04}]}
    cmp_r = compare_reports(r_base, r_cand)
    gate(
        "Gate 5: Exact Two-Sided McNemar Significance & Report Diff",
        abs(mc_sig["p_exact_two_sided"] - 0.011719) < 1e-5 and mc_zero["p_exact_two_sided"] == 1.0 and cmp_r["modes"]["dense"]["mcnemar"]["net_gain"] == 1,
        f"p={mc_sig['p_exact_two_sided']}",
    )

    # Gate 6: CLI vector construction + fail-closed FileNotFoundError on missing assets
    miss_ok = False
    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        try:
            ns_miss = argparse.Namespace(run31b=td / "run31b", t16c=td / "missing.t16c", config=td / "c.json", tokenizer=td / "t.json", router=td / "r.crtr", assistant_body=td / "a.t16c")
            ev10.validate_required_paths(ns_miss)
        except FileNotFoundError:
            miss_ok = True
        for fn in ("run31b", "m.t16c", "c.json", "t.json", "r.crtr", "hr.crtr", "a.t16c"):
            (td / fn).write_bytes(b"x")
        ns_ok = argparse.Namespace(
            run31b=td / "run31b", t16c=td / "m.t16c", config=td / "c.json", tokenizer=td / "t.json",
            router=td / "r.crtr", head_router=td / "hr.crtr", assistant_body=td / "a.t16c",
            c8d=None, so=None, spec_seed=None, byte_head=None, use_byte_head=False,
            threads=4, kv_quant="glyph-lod", lmhead_cs="exact", andvcnt_bits=6,
            profile_components=True, tri_modal_gate=False, pin_layers=None,
            shared_mlp_blocks=4, attn_shared_heads=4, spec_tree=2, spec_tree_depth=1, spec_ngram=6,
            cascade_tau=0.20, cascade_mlp_top_p=0.65, cascade_head_top_p=0.75, cascade_mod_thresh=0.0,
            cascade_tier1_tau=0.0, cascade_max_unverified=2, cascade_kv_mid=64,
        )
        cmd_cas = ev10.build_v10_cmd(ns_ok, mode="cascade")
    gate(
        "Gate 6: Cascade Command Assembly & Fail-Closed Missing Checkpoint",
        miss_ok and "--cortical-cascade" in cmd_cas and "--spec-assistant" in cmd_cas,
    )

    print(f"V13_EXPANDED_EVAL_SELFTEST: {6 - failures}/6", flush=True)
    return 1 if failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Language-U Expanded Physical Pi 4 Proof Suite (60 Prompts + 15 NLL)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--version-tag", type=str, default="V12.5")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v12_5_atlas_cascade"))
    ap.add_argument("--run31b", type=Path, default=Path("/home/astronautshe/gemma4_verify/experiments/run270_rust/target/release/run31b"))
    ap.add_argument("--t16c", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=Path("/mnt/SHE-VAULT/gemma-4-31b-it-qat-w4a16-ct/config.json"))
    ap.add_argument("--tokenizer", type=Path, default=Path("/mnt/SHE-VAULT/gemma-4-31b-it-qat-w4a16-ct/tokenizer.json"))
    ap.add_argument("--c8d", type=Path, default=None)
    ap.add_argument("--router", type=Path, default=None)
    ap.add_argument("--head-router", type=Path, default=None)
    ap.add_argument("--so", type=Path, default=Path("/home/astronautshe/gemma4_verify/experiments/run270_rust/libneon_stream_accelerator.so"))
    ap.add_argument("--assistant-body", type=Path, default=None)
    ap.add_argument("--byte-head", type=Path, default=None)
    ap.add_argument("--use-byte-head", action="store_true")
    ap.add_argument("--spec-seed", type=Path, default=Path("/mnt/SHE-VAULT/gemma4_v10/gemma4_v10_seed.cngm"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--report-out", type=Path, default=None)
    ap.add_argument("--compare-json", type=Path, default=None)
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
    ap.add_argument("--battery-modes", type=str, default="dense,cascade")
    ap.add_argument("--nll-configs", type=str, default="dense:1.0:0.0:1.0,crtr_head_sparse:0.65:0.0:0.75")
    ap.add_argument("--skip-nll", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Run 24-prompt (4/cat) + 5-passage quick subset")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    if len(sys.argv) == 1 or args.selftest:
        return _self_test()

    slug_map = {
        "v12": "gemma4_31b_v12_atlas_cascade",
        "v12.5": "gemma4_31b_v12_5_atlas_cascade",
        "v13": "gemma4_31b_v13_frontier_qat",
    }
    key = args.version_tag.strip().lower()
    stem = slug_map.get(key, f"gemma4_31b_{key.replace('.', '_')}")
    cdir = args.ckpt_dir
    if args.t16c is None:
        args.t16c = cdir / f"{stem}.t16c"
    if args.router is None:
        args.router = cdir / (f"{stem.replace('_atlas_cascade', '_router').replace('_frontier_qat', '_router')}.crtr")
    # Resolve standard per-version naming cleanly if version stem differs
    prefix = f"gemma4_31b_{key.replace('.', '_')}"
    if not args.router.is_file():
        args.router = cdir / f"{prefix}_router.crtr"
    if args.head_router is None:
        args.head_router = cdir / f"{prefix}_head_router.crtr"
    if args.c8d is None:
        cand_c8d = cdir / f"{prefix}_c8d.c8d"
        args.c8d = cand_c8d if cand_c8d.is_file() else None
    if args.assistant_body is None:
        args.assistant_body = cdir / f"{prefix}_assistant_body_q4.t16c"
    if args.byte_head is None:
        cand_bh = cdir / f"{prefix}_assistant.bhdr"
        args.byte_head = cand_bh if cand_bh.is_file() else None
    if args.out_dir is None:
        args.out_dir = cdir / "eval_expanded_out"
    if args.report_out is None:
        args.report_out = Path(f"/home/astronautshe/gemma4_verify/experiments/run270_rust/calib/31b/receipts/{key.replace('.', '_')}_expanded_pi4_proof.json")

    dj = assert_expanded_disjoint()
    ev10.validate_required_paths(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and args.report_out.is_file():
        report = json.loads(args.report_out.read_text(encoding="utf-8"))
    else:
        report = {
            "version_tag": args.version_tag,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "host_mem_available_kb": e93.read_mem_available_kb(),
            "t16c": str(args.t16c),
            "assistant_body": str(args.assistant_body),
            "target_shared_head": not args.use_byte_head,
            "decontamination": dj,
        }
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if "expanded_nll" not in report and not args.skip_nll:
        report["expanded_nll"] = run_expanded_nll(args, args.out_dir)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if "expanded_battery" not in report:
        report["expanded_battery"] = run_expanded_battery(args, args.out_dir)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.compare_json is not None and args.compare_json.is_file():
        base_r = json.loads(args.compare_json.read_text(encoding="utf-8"))
        report["comparison"] = compare_reports(base_r, report)
        args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[COMPARISON vs {args.compare_json.name}] {json.dumps(report['comparison'])}", flush=True)

    print(f"[V13_EXPANDED_PI4_PROOF_COMPLETE] {args.report_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
