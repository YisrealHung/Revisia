#!/usr/bin/env python3
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
"""evaluate.py GROUNDTRUTH ESTIMATE... : ATE and 1 s relative error against a TUM ground truth.

Every map in the estimate (9th column) is aligned rigidly on its own, without scale, and the errors
are pooled. 'start' aligns the first pose only: what a robot sees that trusts its starting point.
"""
import sys
import numpy as np


def load(path):
    rows = [[float(v) for v in l.split()] for l in open(path) if l.strip() and l[0] != '#']
    rows = [r + [0.0] * (9 - len(r)) for r in rows if len(r) >= 8]
    a = np.array(rows).reshape(-1, 9)
    _, i = np.unique(a[:, 0], return_index=True)  # one pose per time stamp
    return a[i]


def rot(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def pair(est, gt, limit=0.02):
    j = np.clip(np.searchsorted(gt[:, 0], est[:, 0]), 1, len(gt) - 1)
    j -= est[:, 0] - gt[j - 1, 0] < gt[j, 0] - est[:, 0]
    ok = np.abs(gt[j, 0] - est[:, 0]) < limit
    return est[ok], gt[j[ok]]


def align(p, q):
    cp, cq = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((q - cq).T @ (p - cp))
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return r, cq - r @ cp


def evaluate(gt, est):
    e, g = pair(est, gt)
    sq, st = [], []
    for m in np.unique(e[:, 8]):
        k = e[:, 8] == m
        p, q = e[k, 1:4], g[k, 1:4]
        if len(p) < 3:
            continue
        r, t = align(p, q)
        sq.append(((p @ r.T + t - q) ** 2).sum(1))
        r0 = rot(g[k][:1, 4:8])[0] @ rot(e[k][:1, 4:8])[0].T
        st.append((((p - p[0]) @ r0.T + q[0] - q) ** 2).sum(1))
    re, rg = rot(e[:, 4:8]), rot(g[:, 4:8])
    j = np.searchsorted(e[:, 0], e[:, 0] + 1.0)
    i = np.arange(len(e))
    ok = (j < len(e))
    i, j = i[ok], j[ok]
    ok = (np.abs(e[j, 0] - e[i, 0] - 1) < 0.05) & (e[i, 8] == e[j, 8])
    i, j = i[ok], j[ok]
    de = np.einsum('nji,nj->ni', re[i], e[j, 1:4] - e[i, 1:4])
    dg = np.einsum('nji,nj->ni', rg[i], g[j, 1:4] - g[i, 1:4])
    rpe = np.sqrt(((de - dg) ** 2).sum(1).mean()) if len(i) else float('nan')
    sq = np.concatenate(sq)
    return np.sqrt(sq.mean()), np.sqrt(np.concatenate(st).mean()), rpe, len(sq), len(np.unique(e[:, 8]))


if __name__ == '__main__':
    truth = load(sys.argv[1])
    for path in sys.argv[2:]:
        a, s, r, n, m = evaluate(truth, load(path))
        print(f'{path.split("/")[-1]:28s} ATE {100 * a:6.2f} cm  start {100 * s:6.2f} cm  RPE1s {100 * r:5.2f} cm  poses {n} maps {m}')
