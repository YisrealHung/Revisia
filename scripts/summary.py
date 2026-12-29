#!/usr/bin/env python3
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
"""summary.py OUT_DIR [REFERENCE_DIR] : median [min-max] over the runs of bench.sh.

OUT_DIR holds SEQ.RUN.on / .ref / .log; REFERENCE_DIR holds trajectories SEQ.RUN.orb of another
system, scored by the same code. Sequences without ground truth report the distance between the
first and the last pose instead of an ATE.
"""
import glob
import os
import re
import statistics as st
import sys

import numpy as np

from evaluate import evaluate, load

TUM = os.environ.get('TUM', os.path.expanduser('~/tum'))
ORDER = ['1_xyz', '1_desk', '1_room', '2_xyz', '2_desk', '3_long_office_household', 'room_loop3']


def fmt(v, digits=2):
    v = [x for x in v if x is not None]
    return f'{st.median(v):.{digits}f} [{min(v):.{digits}f}-{max(v):.{digits}f}]' if v else '-'


def score(paths, seq):
    truth = f'{TUM}/rgbd_dataset_freiburg{seq}/groundtruth.txt'
    rows = []
    for p in sorted(paths):
        e = load(p)
        if os.path.exists(truth):
            a, s, r, n, m = evaluate(load(truth), e)
            rows.append((100 * a, 100 * r, 100 * s, len(e)))
        else:
            rows.append((None, None, 100 * np.linalg.norm(e[-1, 1:4] - e[0, 1:4]), len(e)))
    return list(zip(*rows)) if rows else None


out = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else None
print('ATE and RPE in cm, median [min-max]; start = error when only the first pose is aligned (room_loop3: first to last pose)')
for seq in ORDER:
    for name, paths in (('online', glob.glob(f'{out}/{seq}.*.on')), ('refined', glob.glob(f'{out}/{seq}.*.ref')),
                        ('ORB-SLAM3', glob.glob(f'{ref}/{seq}.*.orb') if ref else [])):
        s = score(paths, seq)
        if s:
            print(f'{seq[:12]:12s} {name:10s} n={len(paths)} ATE {fmt(s[0]):22s} RPE1s {fmt(s[1]):20s} start {fmt(s[2]):22s} poses {fmt(s[3], 0)}')
    logs = [open(p).read() for p in sorted(glob.glob(f'{out}/{seq}.*.log'))]
    if logs:
        g = lambda r: [float(m.group(1)) if (m := re.search(r, t)) else None for t in logs]
        print(f'{"":12s} tracked% {fmt(g(r"tracked .*?([0-9.]+)%"), 1)} ms {fmt(g(r"track ms mean ([0-9.]+)"), 1)} p95 {fmt(g(r"p95 ([0-9.]+)"), 1)} '
              f'late {fmt(g(r"late ([0-9]+)"), 0)} kf {fmt(g(r"left ([0-9]+)"), 0)} loops {fmt(g(r"loops ([0-9]+)"), 0)} merges {fmt(g(r"merges ([0-9]+)"), 0)} '
              f'lost {fmt(g(r"lost ([0-9]+)"), 0)} reloc {fmt(g(r"relocalized ([0-9]+)"), 0)} new maps {fmt(g(r"new maps ([0-9]+)"), 0)}')
