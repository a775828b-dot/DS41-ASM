#!/usr/bin/env bash
# DS41-ASM M0-0 Zero-Code OS Tuning A/B & M0-2 Zen 4 AVX-512 Microkernel + perf stat Suite
# Automatically restores original cpufreq governor and pm_qos_resume_latency_us on exit.
set -euo pipefail

BENCH_BIN="${1:-./m0_zen4_bf16_bench}"
OUT_DIR="${2:-./m0_results}"
mkdir -p "$OUT_DIR"

# Compute 112 compute CPUs (lanes 0..5 physical + lanes 0..5 SMT? Wait: 14 lanes/node = 7 physical + 7 SMT, or 8 physical [0..7] + 6 SMT [64..69] per node!)
COMPUTE_CPUS=()
for node in $(seq 0 7); do
  for l in $(seq 0 7); do
    COMPUTE_CPUS+=($((node * 8 + l)))
  done
  for l in $(seq 0 5); do
    COMPUTE_CPUS+=($((64 + node * 8 + l)))
  done
done

ORIG_GOV=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "schedutil")

restore_os() {
  for c in $(seq 0 127); do
    if [ -w "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" ]; then
      echo "$ORIG_GOV" > "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" 2>/dev/null || true
    fi
    if [ -w "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" ]; then
      echo "n/a" > "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" 2>/dev/null || true
    fi
  done
  echo "[RESTORE] Restored cpu0..127 governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) pm_qos=$(cat /sys/devices/system/cpu/cpu0/power/pm_qos_resume_latency_us)"
}
trap restore_os EXIT

echo "=== [M0-0 A] OS BASELINE (governor=$ORIG_GOV, C2=enabled 800us) ==="
"$BENCH_BIN" --ping-only | tee "$OUT_DIR/m0_0_condA_baseline_ping.jsonl"

echo "=== [M0-0 B] 112 COMPUTE CPUS PER-CORE pm_qos_resume_latency_us=10 (C2 OFF) + performance ==="
for c in "${COMPUTE_CPUS[@]}"; do
  echo "10" > "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us"
  if [ -w "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" ]; then
    echo "performance" > "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor"
  fi
done
echo "Verify cpu0 (compute): gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) pm_qos=$(cat /sys/devices/system/cpu/cpu0/power/pm_qos_resume_latency_us) | cpu70 (IO): gov=$(cat /sys/devices/system/cpu/cpu70/cpufreq/scaling_governor) pm_qos=$(cat /sys/devices/system/cpu/cpu70/power/pm_qos_resume_latency_us)"
"$BENCH_BIN" --ping-only | tee "$OUT_DIR/m0_0_condB_112cpu_pmqos_ping.jsonl"

echo "=== [M0-2] FULL 4096 0-ULP + L3 & COLD DDR5 Me=1..16 SWEEP (UNDER 112-CPU TUNED) ==="
"$BENCH_BIN" | tee "$OUT_DIR/m0_2_cpu_sweep_tuned.jsonl"

echo "=== [M0-2 PERF STAT] BASELINE v0.6.0 L3 (600 x 6E x Me=4) ==="
perf stat -e cycles,instructions,cache-references,cache-misses "$BENCH_BIN" --perf-base-l3 2>&1 | tee "$OUT_DIR/m0_2_perf_base_l3.txt"

echo "=== [M0-2 PERF STAT] DS41-ASM OP-3+OP-4 L3 (600 x 6E x Me=4) ==="
perf stat -e cycles,instructions,cache-references,cache-misses "$BENCH_BIN" --perf-new-l3 2>&1 | tee "$OUT_DIR/m0_2_perf_ds41_l3.txt"

echo "=== [M0-0 C] GLOBAL /dev/cpu_dma_latency=0 + performance ON ALL 128 CPUS ==="
python3 - "$BENCH_BIN" "$OUT_DIR/m0_0_condC_global_dmalat_ping.jsonl" <<'PY'
import struct, subprocess, sys
fd = open("/dev/cpu_dma_latency", "wb", buffering=0)
fd.write(struct.pack("i", 0))
out = subprocess.check_output([sys.argv[1], "--ping-only"], text=True)
print(out, end="")
with open(sys.argv[2], "w") as f:
    f.write(out)
fd.close()
PY
