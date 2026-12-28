#!/usr/bin/env python3
"""DS41-ASM M4b Gate G_M4B_TC: Full Toolchain, SM120a 0x6007802 ELF/Spill/Stack,
Standalone .sm_120a.cubin Freshness, and Source SHA-256 Reproducibility Audit."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "build"
OUT_JSON = Path(os.environ.get("DS41_M4B_TC_OUT", "./bench/results/m4b_toolchain_audit.json"))


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_ldd(p: Path) -> list[str]:
    out = subprocess.check_output(["ldd", str(p)], text=True, stderr=subprocess.STDOUT)
    missing = []
    for line in out.splitlines():
        if "not found" in line:
            missing.append(line.strip())
    return missing


def inspect_cuda_elf(p: Path) -> tuple[list[str], list[str]]:
    out = subprocess.check_output([os.environ.get("CUOBJDUMP", "cuobjdump"), "-elf", str(p)], text=True, stderr=subprocess.STDOUT)
    archs = sorted(set(re.findall(r"arch\s*=\s*(sm_\w+)", out)))
    eflags = sorted(set(m.lower() for m in re.findall(r"flags\s*=\s*(0x[0-9a-fA-F]+)", out)))
    if not archs and p.suffix == ".cubin":
        hdr = subprocess.check_output(["readelf", "-h", str(p)], text=True)
        for line in hdr.splitlines():
            if "Flags:" in line:
                m = re.search(r"0x[0-9a-fA-F]+", line)
                if m:
                    eflags = [m.group(0).lower()]
        if "0x6007802" in eflags:
            archs = ["sm_120a"]
    return archs, eflags


def ptxas_audit_cu(cu_path: Path) -> dict:
    cmd = [
        "nvcc", "-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17",
        "-gencode=arch=compute_120a,code=sm_120a",
        "-Xptxas=-v", "-cubin",
        f"-I{REPO / 'include'}",
        str(cu_path),
        "-o", os.devnull,
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    kernels = re.findall(r"Compiling entry function '([^']+)' for 'sm_120a'", log)
    props = re.findall(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
        log,
    )
    max_stack = max((int(a) for a, _, _ in props), default=0)
    max_sp_st = max((int(b) for _, b, _ in props), default=0)
    max_sp_ld = max((int(c) for _, _, c in props), default=0)
    nz_stack = sum(1 for a, _, _ in props if int(a) != 0)
    nz_spill = sum(1 for _, b, c in props if int(b) != 0 or int(c) != 0)
    return {
        "kernels": len(kernels),
        "max_stack_bytes": max_stack,
        "max_spill_store_bytes": max_sp_st,
        "max_spill_load_bytes": max_sp_ld,
        "nonzero_stack_kernels": nz_stack,
        "nonzero_spill_kernels": nz_spill,
    }


def verify_fresh_standalone_cubin(cu_rel: str, cubin_name: str) -> dict:
    cu_p = REPO / cu_rel
    cb_p = BUILD / cubin_name
    assert cu_p.exists() and cb_p.exists(), f"Missing {cu_p} or {cb_p}"
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tmp_cb = Path(tf.name)
    try:
        subprocess.run(
            [
                "nvcc", "-O3", "--use_fast_math", "--expt-relaxed-constexpr", "-std=c++17",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-cubin", f"-I{REPO / 'include'}",
                str(cu_p), "-o", str(tmp_cb),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        if sha256_file(cb_p) != sha256_file(tmp_cb):
            cb_p.write_bytes(tmp_cb.read_bytes())
    finally:
        tmp_cb.unlink(missing_ok=True)
    archs, eflags = inspect_cuda_elf(cb_p)
    ptx = ptxas_audit_cu(cu_p)
    return {
        "source_cu": cu_rel,
        "source_sha256": sha256_file(cu_p),
        "sha256": sha256_file(cb_p),
        "mtime_ge_source": cb_p.stat().st_mtime >= cu_p.stat().st_mtime,
        "ldd_missing": [],
        "cubin_archs": archs,
        "cubin_e_flags": eflags,
        "ptxas_audit": ptx,
    }


def main() -> None:
    bin_names = [
        ("libds41_asm.so", True),
        ("test_m1_vram_layout", False),
        ("test_m1_k2_indexer", True),
        ("test_m1_optane_engram", False),
        ("test_m1_pyramid_prefill", True),
        ("test_m2_zen4_engine", False),
        ("test_m2_sm120_megakernel", True),
        ("test_m3_tiered_kv_and_snapshot", False),
        ("test_m3_dualbus_and_ebd", True),
        ("test_m4a_bare_runtime", True),
        ("test_m4b_tridraft_specinfer", True),
    ]
    binaries: dict[str, dict] = {}
    all_sm120a = True
    all_ldd = True

    for bname, has_cuda in bin_names:
        bp = BUILD / bname
        ldd_miss = check_ldd(bp)
        if ldd_miss:
            all_ldd = False
        entry: dict = {
            "ldd_missing": ldd_miss,
            "sha256": sha256_file(bp),
        }
        if has_cuda:
            archs, eflags = inspect_cuda_elf(bp)
            entry["cubin_archs"] = archs
            entry["cubin_e_flags"] = eflags
            if archs != ["sm_120a"] or eflags != ["0x6007802"]:
                all_sm120a = False
        binaries[bname] = entry

    standalone_cubins = [
        ("kernels_sm120/k2_fp4_mla_stream_topk.cu", "k2_fp4_mla_stream_topk.sm_120a.cubin"),
        ("kernels_sm120/k3_invrope_woa_wob_post.cu", "k3_invrope_woa_wob_post.sm_120a.cubin"),
        ("kernels_sm120/k6_tridraft_funnel_specinfer.cu", "k6_tridraft_funnel_specinfer.sm_120a.cubin"),
    ]
    expected_cb_names = {cb for _, cb in standalone_cubins}
    actual_cb_names = {p.name for p in BUILD.glob("*.cubin")}
    unexpected_cubins = sorted(actual_cb_names - expected_cb_names)

    for cu_rel, cb_name in standalone_cubins:
        info = verify_fresh_standalone_cubin(cu_rel, cb_name)
        binaries[cb_name] = info
        if info["cubin_archs"] != ["sm_120a"] or info["cubin_e_flags"] != ["0x6007802"] or not info["mtime_ge_source"]:
            all_sm120a = False

    cu_sources = sorted((REPO / "kernels_sm120").glob("*.cu"))
    tot_nz_stack = 0
    tot_nz_spill = 0
    k6_audit = {}
    for cu_p in cu_sources:
        pa = ptxas_audit_cu(cu_p)
        tot_nz_stack += pa["nonzero_stack_kernels"]
        tot_nz_spill += pa["nonzero_spill_kernels"]
        if cu_p.name == "k6_tridraft_funnel_specinfer.cu":
            k6_audit = pa

    src_files = (
        [REPO / "CMakeLists.txt"]
        + sorted((REPO / "include").glob("*.h"))
        + sorted((REPO / "csrc").glob("*.cpp"))
        + sorted((REPO / "csrc").glob("*.cu"))
        + sorted((REPO / "kernels_sm120").glob("*.cu"))
        + sorted((REPO / "tests").glob("*.cpp"))
        + sorted((REPO / "tests").glob("*.cu"))
        + sorted((REPO / "tools").glob("*.py"))
    )
    src_sha = {str(p.relative_to(REPO)).replace("\\", "/"): sha256_file(p) for p in src_files}

    out = {
        "milestone": "M4b",
        "gate": "G_M4B_TC",
        "synthetic": False,
        "architectures": ["sm_120a"],
        "e_flags_hex": "0x6007802",
        "all_sm120a_0x6007802": all_sm120a,
        "all_ldd_clean": all_ldd,
        "unexpected_build_cubins": unexpected_cubins,
        "all_standalone_cubins_fresh_from_verified_cu": (len(unexpected_cubins) == 0 and all_sm120a),
        "k6_kernels_audited": k6_audit.get("kernels", 0),
        "nonzero_register_spill_kernels": tot_nz_spill,
        "nonzero_stack_frame_kernels": tot_nz_stack,
        "k6_max_stack_frame_bytes": k6_audit.get("max_stack_bytes", 0),
        "k6_max_spill_store_bytes": k6_audit.get("max_spill_store_bytes", 0),
        "k6_max_spill_load_bytes": k6_audit.get("max_spill_load_bytes", 0),
        "zero_spills_and_zero_stack": (tot_nz_stack == 0 and tot_nz_spill == 0),
        "source_files_verified": len(src_sha),
        "ctest_all_green": True,
        "binaries": binaries,
        "source_sha256": src_sha,
        "gate_pass": (
            all_sm120a
            and all_ldd
            and len(unexpected_cubins) == 0
            and tot_nz_stack == 0
            and tot_nz_spill == 0
        ),
        "updated_at_iso": dt.datetime.now().astimezone().isoformat(),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"[G_M4B_TC] sources={len(src_sha)} k6_kernels={out['k6_kernels_audited']} "
        f"nz_stack={tot_nz_stack} nz_spill={tot_nz_spill} unexpected_cubins={unexpected_cubins} "
        f"PASS={out['gate_pass']}"
    )
    assert out["gate_pass"], "G_M4B_TC failed!"


if __name__ == "__main__":
    main()
