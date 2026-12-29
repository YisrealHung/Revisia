#!/bin/bash
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
# bench.sh OUT ROUNDS "seqs" [revisia_run options]: up to JOBS (default 4) runs at once, 4 cores each.
# TUM = folder with the TUM sequences, REC = folder with own recordings orbbec_*, V = vocabulary, B = build folder.
S=$(cd "$(dirname "$0")/.." && pwd); B=${B:-$S/build}; V=${V:-$S/vocabulary/indoor.voc}; TUM=${TUM:-$HOME/tum}; REC=${REC:-$HOME/datasets}
out=$S/out/$1; rounds=$2; seqs=$3; shift 3; mkdir -p "$out"
one() { slot=$1; r=$2; s=$3; shift 3
  case $s in room_loop*) q=$REC/orbbec_$s; rig=orbbec;; *) q=$TUM/rgbd_dataset_freiburg$s; rig=fr${s:0:1};; esac
  t=$out/$s.$r; [ -s "$t.log" ] && return
  taskset -c $((slot * 4))-$((slot * 4 + 3)) "$B/revisia_run" "$q" "$S/config/$rig.txt" "$V" "$t" "$@" > "$t.tmp" 2>&1 || echo "FAIL $t"
  [ -f "$q/groundtruth.txt" ] && python3 "$S/scripts/evaluate.py" "$q/groundtruth.txt" "$t.on" "$t.ref" >> "$t.tmp"
  mv "$t.tmp" "$t.log"; }
for r in $(seq 1 "$rounds"); do for s in $seqs; do echo "$r $s"; done; done > "$out/jobs"
exec 9< "$out/jobs"
for k in $(seq 0 $((${JOBS:-4} - 1))); do ( while flock 8 && read -r a b <&9; do flock -u 8; one "$k" "$a" "$b" "$@"; done 8> "$out/lock" ) & done; wait
