#!/usr/bin/env python3
"""v12-cca-rsi-consensus build & full schema/harness contract validator (deterministic zip)."""

from __future__ import annotations

import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "build" / "submission.zip"
FILES = [
    "agent.yaml",
    "configs/sampling.yaml",
    "eval_config.yaml",
    "prompts/system.md",
    "prompts/core_locator.md",
    "prompts/core_verifier.md",
    "sub_agents/core_locator.yaml",
    "sub_agents/core_verifier.yaml",
]
FIXED_DT = (2026, 1, 1, 0, 0, 0)
CONTRACT_MEMBERS = set(FILES)
ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
ALLOWED_TOOLS = {
    "run_command",
    "read_file",
    "edit_file",
    "write_file",
    "get_status",
    "submit_patch",
    "get_code_neighbors",
    "search_similar_code",
    "get_code_subgraph",
}
FORBIDDEN_GCONF = {"tools", "system_instruction", "http_options", "safety_settings", "response_schema"}

results = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


texts = {}
for f in FILES:
    p = HERE / f
    check(f"exists: {f}", p.is_file())
    texts[f] = p.read_text(encoding="utf-8") if p.is_file() else ""


def load_yaml_with_includes(rel_path: str, seen: frozenset[str] = frozenset()) -> object:
    cur = HERE / rel_path
    cur_rel = cur.resolve().relative_to(HERE.resolve()).as_posix()
    assert cur_rel not in seen, f"Include cycle: {cur_rel}"
    next_seen = seen | {cur_rel}

    class _Loader(yaml.SafeLoader):
        pass

    def _include_ctor(loader: yaml.SafeLoader, node: yaml.Node) -> object:
        rel = loader.construct_scalar(node)
        assert not rel.startswith("/") and "\\" not in rel, f"Unsafe !include path: {rel}"
        target = (cur.parent / rel).resolve()
        target_rel = target.relative_to(HERE.resolve()).as_posix()
        assert target_rel in texts, f"Missing !include target: {target_rel}"
        if target_rel.endswith((".md", ".txt")):
            return texts[target_rel]
        return load_yaml_with_includes(target_rel, next_seen)

    _Loader.add_constructor("!include", _include_ctor)
    return yaml.load(texts[cur_rel], Loader=_Loader)


agent = load_yaml_with_includes("agent.yaml")
locator = load_yaml_with_includes("sub_agents/core_locator.yaml")
verifier = load_yaml_with_includes("sub_agents/core_verifier.yaml")
eval_full = yaml.safe_load(texts["eval_config.yaml"])
ev = eval_full["evaluation"]

declared_models = {
    "root": agent.get("model"),
    "core_locator": locator.get("model"),
    "core_verifier": verifier.get("model"),
}
check(
    "single unique allowed model across root + all sub-agents",
    len(set(declared_models.values())) == 1 and declared_models["root"] in ALLOWED_MODELS,
    str(declared_models),
)
check("no dead adapter reference on root or sub-agents", agent.get("adapter") is None and locator.get("adapter") is None and verifier.get("adapter") is None)

root_tools = agent.get("tools", [])
root_core_tools = [t for t in root_tools if isinstance(t, str)]
root_agent_tools = [t["agent_tool"] for t in root_tools if isinstance(t, dict) and "agent_tool" in t]
check(
    "root has exact 6 core tools + 2 skip_summarization AgentTools",
    root_core_tools == ["run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"]
    and set(root_core_tools) <= ALLOWED_TOOLS
    and len(root_agent_tools) == 2
    and all(at.get("skip_summarization") is True for at in root_agent_tools)
    and [at.get("config_path") for at in root_agent_tools] == ["sub_agents/core_locator.yaml", "sub_agents/core_verifier.yaml"],
)

for sub_name, sub_cfg, expected_tools in (
    ("core_locator", locator, {"run_command", "read_file", "get_code_neighbors", "search_similar_code", "get_code_subgraph"}),
    ("core_verifier", verifier, {"run_command", "read_file"}),
):
    st = sub_cfg.get("tools", [])
    check(
        f"{sub_name} tools are read-only & in ALLOWED_TOOLS",
        isinstance(st, list) and set(st) == expected_tools and set(st) <= ALLOWED_TOOLS,
        str(st),
    )

for tag, cfg in (("root", agent), ("core_locator", locator), ("core_verifier", verifier)):
    gconf = cfg.get("generate_content_config", {})
    tconf = gconf.get("thinking_config", {})
    check(f"{tag}: no forbidden generate_content_config keys", not (set(gconf) & FORBIDDEN_GCONF))
    check(f"{tag}: Gemma 4 optimal sampling (T=1.0, p=0.95, k=64)", gconf.get("temperature") == 1.0 and gconf.get("top_p") == 0.95 and gconf.get("top_k") == 64)
    check(f"{tag}: max_output_tokens=16384 & thinking_budget=4096 & include_thoughts=true", gconf.get("max_output_tokens") == 16384 and tconf.get("thinking_budget") == 4096 and tconf.get("include_thoughts") is True and "thinking_level" not in tconf)

check(
    "eval budgets runtime-safe (120s / 42 calls / 10 min / 120 turns) & turns > calls",
    ev == {"timeout_seconds": 120, "max_tool_calls": 42, "max_time_minutes": 10, "max_turns": 120} and ev["max_turns"] > ev["max_tool_calls"],
    str(ev),
)

for pfile in ("prompts/system.md", "prompts/core_locator.md", "prompts/core_verifier.md"):
    ptxt = texts[pfile]
    check(f"{pfile}: ZERO '{{' or '}}' ADK template braces", "{" not in ptxt and "}" not in ptxt)
    check(f"{pfile}: concise (< 4000 chars)", len(ptxt) < 4000, f"{len(ptxt)} chars")

check("root prompt mentions core_locator_agent, core_verifier_agent, CONSENSUS, submit_patch", all(m in texts["prompts/system.md"] for m in ("core_locator_agent", "core_verifier_agent", "CONSENSUS: PASS", "submit_patch")))

OUT.parent.mkdir(parents=True, exist_ok=True)
if OUT.exists():
    OUT.unlink()
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(FILES):
        zi = zipfile.ZipInfo(f, date_time=FIXED_DT)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100644 << 16
        z.writestr(zi, texts[f].encode("utf-8"))

with zipfile.ZipFile(OUT) as zf:
    check("zip integrity", zf.testzip() is None)
    check("zip exact 8 members", set(zf.namelist()) == CONTRACT_MEMBERS, str(zf.namelist()))
    total_unpacked = sum(i.file_size for i in zf.infolist())
    check("unpacked size < 3 GiB", total_unpacked < 3 * 1024**3, f"{total_unpacked} B")

sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
buf2 = io.BytesIO()
with zipfile.ZipFile(buf2, "w", zipfile.ZIP_DEFLATED) as z2:
    for f in sorted(FILES):
        zi = zipfile.ZipInfo(f, date_time=FIXED_DT)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = 0o100644 << 16
        z2.writestr(zi, texts[f].encode("utf-8"))
check("deterministic rebuild sha parity", sha == hashlib.sha256(buf2.getvalue()).hexdigest())

fails = [r for r in results if not r[1]]
print(f"\nsha256: {sha}\nbundle: {OUT} ({OUT.stat().st_size} B)\n{len(results)-len(fails)}/{len(results)} checks passed")
raise SystemExit(0 if not fails else 1)
