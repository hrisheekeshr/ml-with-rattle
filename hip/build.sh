#!/bin/bash
# Builds librtcuda.a from rtcuda.hip with hipcc (ROCm + hipBLAS), and (with `test`) the C test harness.
# The AMD twin of cuda/build.sh: the same 51 C entry points (cuda/rtcuda.h), so the Rattle side is unchanged.
#
#   ./build.sh          # -> librtcuda.a
#   ./build.sh test     # also builds and runs shim_test (cuda/shim_test.c)
#
# Needs ROCm at $ROCM_PATH (default /opt/rocm) with hipBLAS. ARCH defaults to gfx1151 (Strix Halo,
# Radeon 8060S); set ARCH for other AMD GPUs.

set -euo pipefail
cd "$(dirname "$0")"
ROCM_PATH=${ROCM_PATH:-/opt/rocm}
ARCH=${ARCH:-gfx1151}

"$ROCM_PATH/bin/hipcc" -O3 -std=c++17 --offload-arch=$ARCH -fPIC -Wno-unused-value -c rtcuda.hip -o rtcuda.o
rm -f librtcuda.a
ar rcs librtcuda.a rtcuda.o
echo "built $(pwd)/librtcuda.a"

if [ "${1:-}" = test ]; then
  gcc -O2 -std=c11 -Wall -Wextra -Wno-unused-parameter -I../cuda ../cuda/shim_test.c librtcuda.a \
      -L"$ROCM_PATH/lib" -Wl,-rpath,"$ROCM_PATH/lib" -lamdhip64 -lhipblas -lstdc++ -lm -o shim_test
  ./shim_test
fi
