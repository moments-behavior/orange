#!/usr/bin/env bash
# Short live recordings at several AV1 quality levels, to pick a constant-QP
# setting for a rig. Run from a terminal on the recording machine (the `orange`
# launcher asks for the sudo password once and starts PTP if needed):
#
#   tools/av1_live_sweep.sh [PRESET_FOLDER] [OUT_DIR]
#
# Each run opens the cameras of config/local/PRESET_FOLDER, records SECONDS of
# video in CHUNK-second chunks, stops and exits. Results land in
# OUT_DIR/<label>/<timestamp>/chunk_NNNNN/.
set -uo pipefail
PRESET=${1:-danio1}
OUT=${2:-/mnt/data/exp/av1_tests}
SECONDS_PER_RUN=${SECONDS_PER_RUN:-45}
CHUNK=${CHUNK:-20}
# label  codec  nvenc-preset  constqp
RUNS=${RUNS:-"av1_p1_qp30:av1:p1:30 av1_p1_qp50:av1:p1:50 av1_p1_qp70:av1:p1:70 av1_p1_qp90:av1:p1:90 av1_p2_qp50:av1:p2:50"}
LAUNCH=${ORANGE_LAUNCHER:-orange}

mkdir -p "$OUT"
for run in $RUNS; do
    IFS=: read -r label codec encp qp <<<"$run"
    echo
    echo "=== $label: codec $codec, preset $encp, constqp $qp, ${SECONDS_PER_RUN}s ==="
    mkdir -p "$OUT/$label"
    "$LAUNCH" --preset "$PRESET" --codec "$codec" --enc-preset "$encp" \
        --constqp "$qp" --chunk-seconds "$CHUNK" \
        --record-seconds "$SECONDS_PER_RUN" --record-dir "$OUT/$label"
    echo "=== $label exited with code $? ==="
    sleep 2
done
echo
echo "Sweep finished. Recordings are under $OUT"
