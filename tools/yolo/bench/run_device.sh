#!/usr/bin/env bash
# Runs bench_tflite on a connected head unit and removes everything it pushed.
# Usage: tools/yolo/bench/run_device.sh SERIAL BUILD_DIR RESULTS_DIR ROUNDS WARMUP RUNS MODEL:INPUT.f32 [MODEL:INPUT.f32 ...]
# Rounds alternate the models (A B A B ...) so drift in load or temperature hits all of them.
# XNNPACK on, one thread (the production interpreter setup). Runs at nice 10, the priority of the daemon's inference thread (DaemonThreads Tier.BACKGROUND).
set -euo pipefail

serial="$1"; build="$2"; results="$3"; rounds="$4"; warmup="$5"; runs="$6"; shift 6
remote=/data/local/tmp/yolo-bench
adb_s() { adb -s "$serial" "$@"; }

mkdir -p "$results"
trap 'adb_s shell rm -rf "$remote" >/dev/null 2>&1 || true' EXIT
adb_s shell mkdir -p "$remote"
adb_s push -q "$build/bench_tflite" "$build/libtensorflowlite_jni.so" "$remote/" >/dev/null
for pair in "$@"; do
    adb_s push -q "${pair%%:*}" "${pair##*:}" "$remote/" >/dev/null
done
adb_s shell chmod 755 "$remote/bench_tflite"

snapshot() {
    adb_s shell 'echo "uptime: $(cat /proc/loadavg)"; for z in /sys/class/thermal/thermal_zone*; do
        case "$(cat $z/type)" in cpuss-0-usr|cpuss-1-usr|cpu-1-0-usr|gpu-usr|cdsp-lowf|xo-therm-adc) echo "$(cat $z/type)=$(cat $z/temp)";; esac; done' \
        | tr '\n' ' '
}

echo "before: $(snapshot)" | tee "$results/device_state.txt"
for round in $(seq 1 "$rounds"); do
    for pair in "$@"; do
        model="$(basename "${pair%%:*}")"; input="$(basename "${pair##*:}")"
        out="${model%.tflite}.out.f32"
        full="$(adb_s shell "cd $remote && LD_LIBRARY_PATH=$remote nice -n 10 ./bench_tflite $model $input $out $warmup $runs 1 1 2>&1")"
        printf '%s\n' "$full" | grep -v '^{' | sed "s/^/round $round $model: /" >> "$results/runtime.log"
        line="$(printf '%s\n' "$full" | grep '^{' | tail -1)"
        [ -n "$line" ] || { echo "no result for $model: $full" >&2; exit 1; }
        echo "{\"round\":$round,\"result\":$line}" | tee -a "$results/bench.jsonl"
        adb_s pull -q "$remote/$out" "$results/$out" >/dev/null
    done
done
echo "after: $(snapshot)" | tee -a "$results/device_state.txt"
