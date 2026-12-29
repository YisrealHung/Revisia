#!/bin/bash
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
# Configure, build and test. B = build folder (default build/).
# DEPS = "x64-linux" folder of a vcpkg installation with Eigen and OpenCV; without it the system's packages are used.
set -e
S=$(cd "$(dirname "$0")/.." && pwd); B=${B:-$S/build}
[ -z "$DEPS" ] || args=(-DVCPKG_MANIFEST_MODE=OFF -DVCPKG_INSTALLED_DIR="$(dirname "$DEPS")"
  -DCMAKE_TOOLCHAIN_FILE="${VCPKG_ROOT:-$HOME/vcpkg}/scripts/buildsystems/vcpkg.cmake")
[ -f "$B/CMakeCache.txt" ] || cmake -S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release "${args[@]}"
cmake --build "$B" -j"${J:-$(nproc)}"
ctest --test-dir "$B" -j6 --output-on-failure
