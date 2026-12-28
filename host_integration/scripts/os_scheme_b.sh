#!/usr/bin/env bash
# DS41-ASM OS Scheme B CPU Governor & C-State Resume Latency Tuner.
# Default topology targets 2-socket 64C/128T 8-NUMA Zen 4 (112 compute CPUs + 16 isolated I/O SMT CPUs).
# For other CPU topologies, set DS41_COMPUTE_CPU_LIST="0,1,..." and DS41_IO_CPU_LIST="..." (see docs/15-PORTING-AND-HARDWARE-RECALIBRATION.md).
set -euo pipefail

MODE="${1:-status}"
TOTAL_CPUS="$(nproc --all)"

COMPUTE_CPUS=()
IO_CPUS=()

if [ -n "${DS41_COMPUTE_CPU_LIST:-}" ] && [ -n "${DS41_IO_CPU_LIST:-}" ]; then
  IFS=',' read -r -a COMPUTE_CPUS <<< "$DS41_COMPUTE_CPU_LIST"
  IFS=',' read -r -a IO_CPUS <<< "$DS41_IO_CPU_LIST"
elif [ "$TOTAL_CPUS" -eq 128 ]; then
  for node in $(seq 0 7); do
    for l in $(seq 0 7); do
      COMPUTE_CPUS+=($((node * 8 + l)))
    done
    for l in $(seq 0 5); do
      COMPUTE_CPUS+=($((64 + node * 8 + l)))
    done
    for l in 6 7; do
      IO_CPUS+=($((64 + node * 8 + l)))
    done
  done
else
  # Generic fallback: reserve last 1/8th logical CPUs (>= 2) for host I/O, rest for compute
  IO_CNT=$(( TOTAL_CPUS / 8 ))
  if [ "$IO_CNT" -lt 2 ]; then IO_CNT=2; fi
  COMP_END=$(( TOTAL_CPUS - IO_CNT - 1 ))
  for c in $(seq 0 "$COMP_END"); do COMPUTE_CPUS+=("$c"); done
  for c in $(seq $((COMP_END + 1)) $((TOTAL_CPUS - 1))); do IO_CPUS+=("$c"); done
fi

if [ "$MODE" = "apply" ]; then
  for c in "${COMPUTE_CPUS[@]}"; do
    [ -w "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" ] &&       echo "performance" > "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" || true
    [ -w "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" ] &&       echo "10" > "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" || true
  done
  for c in "${IO_CPUS[@]}"; do
    [ -w "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" ] &&       echo "schedutil" > "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" || true
    [ -w "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" ] &&       echo "n/a" > "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" || true
  done
  echo "[OS-SCHEME-B APPLIED] compute_cpus=${#COMPUTE_CPUS[@]} io_cpus=${#IO_CPUS[@]}"
elif [ "$MODE" = "restore" ]; then
  for c in $(seq 0 $((TOTAL_CPUS - 1))); do
    [ -w "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" ] &&       echo "schedutil" > "/sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor" || true
    [ -w "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" ] &&       echo "n/a" > "/sys/devices/system/cpu/cpu${c}/power/pm_qos_resume_latency_us" || true
  done
  echo "[OS-RESTORED] total_cpus=${TOTAL_CPUS}"
else
  echo "govs=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | tr '
' ',') pm_qos=$(sort -u /sys/devices/system/cpu/cpu*/power/pm_qos_resume_latency_us 2>/dev/null | tr '
' ',')"
fi
