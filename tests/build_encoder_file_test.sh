#!/usr/bin/env bash
# Build the offline encode+mux test (needs the GPU, not the cameras).
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-${TMPDIR:-/tmp}/encoder_file_test}
FF=${FFMPEG_DIR:-$HOME/nvidia/ffmpeg/build}
CUDA=${CUDA_DIR:-/usr/local/cuda}
g++ -O2 -std=c++17 -I src -I src/NvEncoder -I nvenc_api/include -I "$CUDA/include" -I "$FF/include" \
    tests/encoder_file_test.cpp src/FFmpegWriter.cpp \
    src/NvEncoder/NvEncoder.cpp src/NvEncoder/NvEncoderCuda.cpp \
    -L "$CUDA/lib64" -L "$FF/lib" -Wl,--disable-new-dtags,-rpath,"$FF/lib" \
    -lavformat -lavcodec -lavutil -lswresample -lnvidia-encode -lcuda -lpthread -ldl -o "$out"
echo "built $out"
