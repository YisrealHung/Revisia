#!/usr/bin/env python3
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
"""evaluate_in_map.py MAP_GROUNDTRUTH MAP_RUN GROUNDTRUTH RUN...

Error of poses given in the coordinates of a saved map. MAP_RUN is the run that made the map: its
refined poses fix where the map lies in the ground truth. The later runs are NOT aligned to their
own ground truth, so an error of the map or of finding the start counts in full. The two ground
truths must share one coordinate system, as the sequences of one TUM camera do.
"""
import csv
import sys

import numpy as np

from evaluate import align, load, pair

e, g = pair(load(sys.argv[2] + '.ref'), load(sys.argv[1]))
R, t = align(e[:, 1:4], g[:, 1:4])
print(f'map: {len(e)} poses, rms {100 * np.sqrt(((e[:, 1:4] @ R.T + t - g[:, 1:4]) ** 2).sum(1).mean()):.2f} cm')
truth = load(sys.argv[3])
for run in sys.argv[4:]:
    rows = list(csv.DictReader(open(run + '.frames.csv')))
    on = np.array([float(r['ts']) for r in rows if r['on_map'] == '1' and r['map'] == '0'])
    p = load(run + '.on')
    p = p[p[:, 8] == 0]
    known = np.abs(p[:, 0:1] - on[None, :]).min(1) < 1e-4 if len(on) else np.zeros(len(p), bool)
    out = [f'{run.split("/")[-1]:24s} frames {len(rows)} on map {100 * known.sum() / len(rows):5.1f} %']
    if len(on):
        out.append(f'first after {on[0] - float(rows[0]["ts"]):.2f} s')
    for name, k in (('on map', known), ('beside', ~known)):
        if k.sum() > 1:
            q, h = pair(p[k], truth)
            d = 100 * np.sqrt(((q[:, 1:4] @ R.T + t - h[:, 1:4]) ** 2).sum(1))
            out.append(f'{name}: rms {np.sqrt((d ** 2).mean()):.2f} median {np.median(d):.2f} max {d.max():.2f} cm')
    print(' | '.join(out))
