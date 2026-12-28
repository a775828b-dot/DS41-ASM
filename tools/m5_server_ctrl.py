#!/usr/bin/env python3
"""M5 helper utilities: env -i PATH='' ds41-asm-server lifecycle, OS Scheme B, fadvise & telemetry."""
from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

DS41_SERVER_BIN = os.environ.get("DS41_SERVER_BIN", str(Path(__file__).resolve().parents[1] / "rust_gateway/target/release/ds41-asm-server"))
DS41_ASM_LIB_DIR = os.environ.get("DS41_ASM_BUILD_DIR", str(Path(__file__).resolve().parents[1] / "build"))
DS41_BACKEND_LIB = os.environ.get("DS41_BACKEND_LIB", str(Path(__file__).resolve().parents[1] / "host_integration/target/release/libds41_rt_backend.so"))
M5_VL_CORE = os.environ.get("DS41_M5_VL_CORE", "./cores/m5_vl_core")
M4B_CORE = os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core")
POOL_MANIFEST = os.environ.get("DS41_POOL_MANIFEST", "./pools/DeepSeek-V4.1-Flash-s2b/manifest.json")
SEED_PROFILE = os.environ.get("DS41_SEED_PROFILE", str(Path(__file__).resolve().parents[1] / "host_integration/profiles/ds41-1214-40l-hot-seed.json"))
MODEL_DIR = os.environ.get("DS41_MODEL_DIR", "./models/DeepSeek-V4.1-Flash")
OS_SCHEME_B_SCRIPT = os.environ.get("DS41_OS_SCHEME_B_SCRIPT", str(Path(__file__).resolve().parents[1] / "host_integration/scripts/os_scheme_b.sh"))
M5_OUT_DIR = Path(os.environ.get("DS41_M5_OUT_DIR", "./bench/results/m5"))
TEST_PORT = 29528

POSIX_FADV_DONTNEED = 4


def fadvise_dontneed_paths(roots: list[str]) -> dict:
    """Drop clean page cache on read-only pool & core files to guarantee SwapDelta == 0 B."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    fadv = libc.posix_fadvise
    fadv.argtypes = [ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong, ctypes.c_int]
    fadv.restype = ctypes.c_int
    files = 0
    total_bytes = 0
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        it = [p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]
        for f in it:
            try:
                sz = f.stat().st_size
                if sz < 1024 * 1024:
                    continue
                fd = os.open(str(f), os.O_RDONLY)
                try:
                    fadv(fd, 0, 0, POSIX_FADV_DONTNEED)
                    files += 1
                    total_bytes += sz
                finally:
                    os.close(fd)
            except OSError:
                pass
    return {"files_advised": files, "bytes_advised": total_bytes}


def drop_clean_caches() -> dict:
    roots = [
        os.environ.get("DS41_M5_VL_CORE", "./cores/m5_vl_core"),
        os.environ.get("M4B_CORE_DIR", "./cores/m4b_unified_core"),
        os.environ.get("DS41_ATOM_DIR", "./cores/atoms"),
        os.environ.get("DS41_POOL_DIR_0", "./pools/DeepSeek-V4.1-Flash-s2b"),
        os.environ.get("DS41_POOL_DIR_1", "./pools/DeepSeek-V4.1-Flash-s2b"),
        os.environ.get("DS41_POOL_DIR_2", "./pools/DeepSeek-V4.1-Flash-s2b"),
        os.environ.get("DS41_POOL_DIR_3", "./pools/DeepSeek-V4.1-Flash-s2b"),
    ]
    return fadvise_dontneed_paths(roots)


def read_meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        parts = v.strip().split()
        if not parts:
            continue
        try:
            out[k] = int(parts[0])
        except ValueError:
            pass
    return {
        "MemTotal_kB": out.get("MemTotal", 0),
        "MemAvailable_kB": out.get("MemAvailable", 0),
        "SwapTotal_kB": out.get("SwapTotal", 0),
        "SwapFree_kB": out.get("SwapFree", 0),
        "SwapUsed_kB": max(0, out.get("SwapTotal", 0) - out.get("SwapFree", 0)),
        "Mlocked_kB": out.get("Mlocked", 0),
        "HugePages_Total": out.get("HugePages_Total", 0),
        "HugePages_Free": out.get("HugePages_Free", 0),
    }


def read_proc_vmlck_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmLck:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def read_gpu_mem() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        used, total, util, temp = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        procs = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            text=True,
            timeout=10,
        ).strip()
        proc_list = [ln.strip() for ln in procs.splitlines() if ln.strip()]
        return {
            "used_mib": used,
            "total_mib": total,
            "util_pct": util,
            "temp_c": temp,
            "compute_procs": proc_list,
            "num_compute_procs": len(proc_list),
        }
    except Exception as e:
        return {"error": str(e)}


def read_cpu_gov_pmqos() -> dict:
    govs = {}
    pmqos = {}
    for cpu in range(128):
        gp = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        qp = Path(f"/sys/devices/system/cpu/cpu{cpu}/power/pm_qos_resume_latency_us")
        if gp.exists():
            g = gp.read_text(encoding="utf-8").strip()
            govs[g] = govs.get(g, 0) + 1
        if qp.exists():
            q = qp.read_text(encoding="utf-8").strip()
            pmqos[q] = pmqos.get(q, 0) + 1
    return {"governors": govs, "pm_qos": pmqos}


def apply_os_scheme_b(enable: bool = True) -> dict:
    mode = "apply" if enable else "restore"
    if Path(OS_SCHEME_B_SCRIPT).is_file():
        r = subprocess.run(
            ["sudo", "-n", "bash", OS_SCHEME_B_SCRIPT, mode],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {"mode": mode, "rc": r.returncode, "state": read_cpu_gov_pmqos()}
    return {"mode": mode, "rc": -1, "state": read_cpu_gov_pmqos()}


def zero_path_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Minimal env with PATH='' (zero python3/cargo/rustc/nvcc discoverable)."""
    env = {
        "PATH": "",
        "LD_LIBRARY_PATH": f"{DS41_ASM_LIB_DIR}:" + os.environ.get("DS41_HOST_TARGET_DIR", str(Path(__file__).resolve().parents[1] / "host_integration/target/release")) + ":/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu",
        "CUDA_VISIBLE_DEVICES": "0",
        "XFLARE_SAM_ENABLE": "1",
        "DS41_TRIDRAFT_MODE": "full_tridraft",
        "DS41_PUBLISHER_KEY_FILE": os.environ.get("DS41_PUBLISHER_KEY_FILE", str(Path.home() / ".config/flare/development-publisher.json")),
        "DS41_M4B_TRIDRAFT": "1",
        "XFLARE_EAGER_CPUSHARE": "1",
        "XFLARE_PRIOR_MODEL": "v2",
        "XFLARE_ENGRAM_PIN_BASE": "70,71,78,79,86,87,94,95",
        "XFLARE_PRESTASH_TOPK": "2",
        "XFLARE_SWAP_DOORKEEPER": "0",
        "XFLARE_SWAP_GPU_GUARD_US": "0",
        "XFLARE_SWAP_BUDGET_US": "1500",
        "XFLARE_SWAP_BURST_BUDGET_US": "1550",
        "XFLARE_SWAP_BURST_MAX": "10",
        "XFLARE_SWAP_BURST_RESET_LFU": "0",
    }
    if extra_env:
        env.update(extra_env)
    return env


def verify_zero_path_process(pid: int) -> dict:
    raw_env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00")
    env_map = {}
    for item in raw_env:
        if b"=" in item:
            k, v = item.split(b"=", 1)
            env_map[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    # Check child processes
    children = []
    try:
        out = subprocess.check_output(["pgrep", "-P", str(pid), "-a"], text=True, timeout=5)
        children = [ln.strip() for ln in out.splitlines() if ln.strip()]
    except subprocess.CalledProcessError:
        children = []
    # Check loaded shared objects in /proc/<pid>/maps for forbidden python/torch/rustc
    forbidden_hits = []
    try:
        maps = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8", errors="ignore")
        for needle in ("libpython", "libtorch", "librustc"):
            if needle in maps:
                forbidden_hits.append(needle)
    except OSError:
        pass
    return {
        "pid": pid,
        "path_env_value": env_map.get("PATH", "<UNSET>"),
        "path_is_empty": env_map.get("PATH", "") == "",
        "child_processes": children,
        "zero_toolchain_children": len(children) == 0,
        "forbidden_mapped_libs": forbidden_hits,
        "zero_python_or_torch_mapped": len(forbidden_hits) == 0,
    }


def _preexec_limits():
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (65536, 65536))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def start_ds41_server(
    *,
    port: int = TEST_PORT,
    core_dir: str = M5_VL_CORE,
    hot_slots: int = 61,
    host_kv_gib: float = 16.0,
    engram_cache_gib: float = 16.0,
    dyn_swaps: int = 3,
    prestash_k: int = 2,
    lanes_per_node: int = 14,
    enable_vision: bool = True,
    log_path: str | Path = os.environ.get("DS41_SERVER_LOG", "./logs/ds41_server_live.log"),
    extra_env: dict[str, str] | None = None,
    timeout_s: float = 180.0,
):
    drop_clean_caches()
    env = zero_path_env(extra_env)
    cmd = [
        DS41_SERVER_BIN,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model-dir", MODEL_DIR,
        "--core", core_dir,
        "--pool", POOL_MANIFEST,
        "--seed-profile", SEED_PROFILE,
        "--backend-lib", DS41_BACKEND_LIB,
        "--served-model-name", "DeepSeek-V4.1-Flash-1214",
        "--model-aliases", "DeepSeek-V4.1-Flash,DeepSeek-V4.1-Flash-1017",
        "--hot-slots", str(hot_slots),
        "--lanes-per-node", str(lanes_per_node),
        "--prestash-k", str(prestash_k),
        "--dyn-swaps", str(dyn_swaps),
        "--engram-cache-gib", str(engram_cache_gib),
        "--engram-workers", "4",
        "--host-kv-gib", str(host_kv_gib),
    ]
    if enable_vision:
        cmd.append("--enable-vision")

    log_f = open(log_path, "w", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=_preexec_limits,
    )

    deadline = t0 + timeout_s
    health = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_f.flush()
            tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"ds41-asm-server exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if r.status == 200:
                    h = json.loads(r.read().decode("utf-8"))
                    if h.get("status") == "ok" and h.get("backend_ready"):
                        health = h
                        break
        except Exception:
            pass
        time.sleep(0.5)

    if health is None:
        stop_ds41_server(proc, log_f)
        tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-3000:]
        raise TimeoutError(f"ds41-asm-server did not become healthy in {timeout_s}s:\n{tail}")

    boot_s = round(time.monotonic() - t0, 3)
    return proc, log_f, health, boot_s


def stop_ds41_server(proc, log_f=None):
    if proc is not None and proc.poll() is None:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass
    # Wait briefly for GPU memory to release
    for _ in range(20):
        gm = read_gpu_mem()
        if gm.get("num_compute_procs", 1) == 0:
            break
        time.sleep(0.5)


def http_json(
    url: str,
    payload: dict | bytes | None = None,
    *,
    method: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 600.0,
) -> tuple[int, dict, dict]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method or ("POST" if data is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        rh = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
        return resp.status, rh, body


def http_sse_stream(
    url: str,
    payload: dict | bytes,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 900.0,
) -> dict:
    """Send streaming POST and record exact arrival timestamps of headers, first token, tool deltas, finish."""
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    data = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    t_start = time.perf_counter()
    t_first_event = None
    t_first_content_or_tool = None
    chunks = []
    tool_events = []
    usage = None
    finish_reason = None
    model_echo = None
    reasoning_parts = []
    content_parts = []
    raw_sse_events = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        rh = {k.lower(): v for k, v in resp.headers.items()}
        t_headers = time.perf_counter()
        cur_event_name = None
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                cur_event_name = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            now = time.perf_counter()
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                obj = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if t_first_event is None:
                t_first_event = now
            raw_sse_events.append({"event": cur_event_name, "t_ms": round((now - t_start) * 1000.0, 3), "data": obj})
            cur_event_name = None
            if "model" in obj and model_echo is None:
                model_echo = obj["model"]
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                rc = delta.get("reasoning_content")
                ct = delta.get("content")
                tc = delta.get("tool_calls")
                if rc:
                    reasoning_parts.append(rc)
                    if t_first_content_or_tool is None:
                        t_first_content_or_tool = now
                if ct:
                    content_parts.append(ct)
                    if t_first_content_or_tool is None:
                        t_first_content_or_tool = now
                if tc:
                    if t_first_content_or_tool is None:
                        t_first_content_or_tool = now
                    tool_events.append({"t_ms": round((now - t_start) * 1000.0, 3), "tool_calls": tc})
            chunks.append(obj)
    t_end = time.perf_counter()
    return {
        "headers": rh,
        "model": model_echo,
        "ttft_ms": round(((t_first_content_or_tool or t_first_event or t_end) - t_start) * 1000.0, 3),
        "first_sse_ms": round(((t_first_event or t_end) - t_start) * 1000.0, 3),
        "headers_ms": round((t_headers - t_start) * 1000.0, 3),
        "total_ms": round((t_end - t_start) * 1000.0, 3),
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_events": tool_events,
        "finish_reason": finish_reason,
        "usage": usage,
        "num_chunks": len(chunks),
        "raw_sse_events": raw_sse_events,
    }
