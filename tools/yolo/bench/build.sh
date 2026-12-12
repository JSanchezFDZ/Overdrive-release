#!/usr/bin/env bash
# Builds bench_tflite for arm64 Android against the LiteRT runtime the app ships.
# Usage: tools/yolo/bench/build.sh OUT_DIR
# Needs the Android NDK from local.properties (sdk.dir) and the LiteRT AAR in the
# Gradle cache (any ./gradlew build of the app downloads it).
set -euo pipefail

out="${1:?usage: build.sh OUT_DIR}"
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
litert_version="$(sed -n 's/.*com.google.ai.edge.litert:litert:\([0-9.]*\).*/\1/p' "$repo/app/build.gradle.kts" | head -1)"
[ -n "$litert_version" ] || { echo "LiteRT version not found in app/build.gradle.kts" >&2; exit 1; }
sdk="$(sed -n 's/^sdk.dir=//p' "$repo/local.properties")"
ndk_version="$(sed -n 's/.*ndkVersion *= *"\([^"]*\)".*/\1/p' "$repo/app/build.gradle.kts" | head -1)"
toolchain="$(ls -d "$sdk/ndk/$ndk_version/toolchains/llvm/prebuilt/"*/bin | head -1)"
aar="$(ls "$HOME"/.gradle/caches/modules-2/files-2.1/com.google.ai.edge.litert/litert/"$litert_version"/*/litert-"$litert_version".aar | head -1)"
[ -f "$aar" ] || { echo "LiteRT $litert_version AAR not in the Gradle cache; build the app once" >&2; exit 1; }

mkdir -p "$out"
unzip -o -q -j "$aar" 'jni/arm64-v8a/libtensorflowlite_jni.so' -d "$out"
"$toolchain/clang" --target=aarch64-linux-android29 -O2 -Wall -Wextra -Werror \
    -o "$out/bench_tflite" "$here/bench_tflite.c" -L"$out" -ltensorflowlite_jni -Wl,-rpath,'$ORIGIN'
echo "built $out/bench_tflite against LiteRT $litert_version (NDK $ndk_version)"
