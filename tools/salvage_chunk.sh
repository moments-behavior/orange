#!/usr/bin/env bash
# Recover the video of a chunk that was being written when orange (or the
# machine) died. Needs the recording to have been made with
# "fragmented_mp4": true (AV1); a plain mp4 cut short has no index and cannot
# be recovered this way.
#
#   tools/salvage_chunk.sh /path/to/session/chunk_NNNNN
#
# For each Cam*.mp4 in the chunk it writes Cam*_salvaged.mp4 holding every
# complete frame but the last (the final packet of a torn file is usually
# cut). Originals are left untouched. Frame k of the salvaged video is row k
# of Cam*_meta.csv; the csv normally has a few more rows than the video.
set -euo pipefail
chunk=${1:?usage: salvage_chunk.sh CHUNK_DIR}
FF=${FFMPEG_DIR:-$HOME/nvidia/ffmpeg/build}
export LD_LIBRARY_PATH="$FF/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for mp4 in "$chunk"/Cam*.mp4; do
    case "$mp4" in *_salvaged.mp4) continue ;; esac
    n=$("$FF/bin/ffprobe" -v fatal -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$mp4" | tail -1)
    if ! [[ "$n" =~ ^[0-9]+$ ]] || (( n < 2 )); then
        echo "$mp4: not readable (plain mp4, or nothing was written)" >&2
        continue
    fi
    out="${mp4%.mp4}_salvaged.mp4"
    "$FF/bin/ffmpeg" -v fatal -y -i "$mp4" -c copy -frames:v $((n - 1)) "$out"
    kept=$("$FF/bin/ffprobe" -v fatal -select_streams v:0 -count_packets \
        -show_entries stream=nb_read_packets -of csv=p=0 "$out" | tail -1)
    rows=$(( $(wc -l < "${mp4%.mp4}_meta.csv") - 1 ))
    echo "$(basename "$out"): $kept frames kept ($rows rows in the csv)"
done
