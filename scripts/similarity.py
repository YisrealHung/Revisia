#!/usr/bin/env python3
# Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
"""Compare our C++ sources with another code base WITHOUT showing any text of the other one.

similarity.py --other ORB_SLAM3 --control ANCHORA_DIR OURS_DIR
Prints scores, and file:line positions on OUR side only.

Limits, fixed before the first run:
  names      longest run of identical tokens (names kept) is below 40 tokens
  structure  share of our tokens inside identical runs of >= 30 tokens after replacing every
             name, number and string is at most 2 x the control's share, or below 2 %
  comments   no 6 consecutive words shared; strings: no literal of >= 12 characters shared
Anything found above a limit has to be looked at on our side.
"""
import argparse, pathlib, random, re, sys
from collections import defaultdict

EXT = {'.h', '.hpp', '.cc', '.cpp', '.cxx', '.c'}
TOK = re.compile(r'''(?P<com>//[^\n]*|/\*.*?\*/)|(?P<pre>^[ \t]*\#[^\n]*)|(?P<str>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')'''
                 r'''|(?P<num>\.?\d(?:[\w.]|[eE][+-])*)|(?P<id>[A-Za-z_]\w*)|(?P<ws>\s+)|(?P<op><<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||::|[-+*/%&|^]=|.)''',
                 re.S | re.M)
KEY = set('''auto bool break case catch char class const constexpr continue default delete do double else enum explicit
false float for friend if inline int long mutable namespace new nullptr operator private protected public return short
signed sizeof static struct switch template this throw true try typedef typename unsigned using virtual void volatile while'''.split())

def load(root, skip=()):
    """[(file, exact tokens, structure tokens, lines)], comments, strings"""
    files, coms, strs = [], [], []
    root = pathlib.Path(root)
    for p in sorted(root.rglob('*')):
        if p.suffix not in EXT or any(s in p.relative_to(root).parts for s in skip): continue
        ex, st, ln, line = [], [], [], 1
        for m in TOK.finditer(p.read_text(errors='ignore')):
            k, t = m.lastgroup, m.group()
            if k == 'com': coms.append((p, line, t))
            elif k in ('pre', 'ws'): pass
            else:
                if k == 'str': strs.append((p, line, t))
                ex.append(t); ln.append(line)
                st.append(t if k == 'op' or t in KEY else {'str': 'S', 'num': 'N', 'id': 'I'}[k])
            line += t.count('\n')
        files.append((p, ex, st, ln))
    return files, coms, strs

def runs(ours, other, which, k):
    """Maximal runs of >= k tokens of ours that occur in other: [(length, file, line0, line1)], covered, total"""
    index = defaultdict(list)
    for fi, f in enumerate(other):
        t = f[which]
        for i in range(len(t) - k + 1): index[hash(tuple(t[i:i + k]))].append((fi, i))
    out, covered, total = [], 0, 0
    for f in ours:
        t, i, mark = f[which], 0, bytearray(len(f[which]))
        total += len(t)
        while i <= len(t) - k:
            best = 0
            for fi, j in index.get(hash(tuple(t[i:i + k])), ())[:400]:
                o, n = other[fi][which], 0
                while i + n < len(t) and j + n < len(o) and t[i + n] == o[j + n]: n += 1
                best = max(best, n)
            if best >= k:
                out.append((best, f[0], f[3][i], f[3][i + best - 1]))
                mark[i:i + best] = b'\1' * best
                i += max(1, best - k + 1)
            else: i += 1
        covered += sum(mark)
    return sorted(out, key=lambda r: -r[0]), covered, total

def words(coms, n=6):
    g = defaultdict(list)
    for p, line, t in coms:
        w = re.findall(r'[a-z]+', t.lower())
        for i in range(len(w) - n + 1): g[tuple(w[i:i + n])].append((p, line))
    return g

def score(name, ours, other):
    ex, _, _ = runs(ours[0], other[0], 1, 15)
    st, cov, tot = runs(ours[0], other[0], 2, 30)
    a, b = words(ours[1]), words(other[1])
    com = sorted({x for g in a.keys() & b.keys() for x in a[g]})
    so = {t for _, _, t in other[2]}
    s = [(p, l) for p, l, t in ours[2] if len(t) >= 14 and t in so]
    print(f'{name:34s} tokens {tot:6d} | names: longest {ex[0][0] if ex else 0:3d} | structure: {100 * cov / max(tot, 1):5.2f} % '
          f'longest {st[0][0] if st else 0:3d} | comments {len(com)} strings {len(s)}', flush=True)
    return ex, st, com, s, cov / max(tot, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ours'); ap.add_argument('--other', required=True); ap.add_argument('--control', required=True)
    a = ap.parse_args()
    other = load(a.other, ('build',))
    ours = load(a.ours, ('build', 'out'))
    control = load(a.control, ('build', 'out', 'revisia', 'tests'))
    print('files: ours', len(ours[0]), 'other', len(other[0]), 'control', len(control[0]))
    # Known copies: 60 tokens to a few hundred of the other project hidden in the control, names replaced.
    big = [f for f in other[0] if len(f[1]) > 3000]
    rng, found = random.Random(1), 0
    for q in range(20):
        f, n = rng.choice(big), rng.choice((60, 100, 200))
        i = rng.randrange(len(f[1]) - n)
        fake = [t if t in KEY or not re.match(r'[A-Za-z_]', t) else 'v%d' % (hash(t) % 9999) for t in f[1][i:i + n]]
        st = ['I' if re.match(r'v\d+$', t) else s for t, s in zip(fake, f[2][i:i + n])]
        r, _, _ = runs([(f[0], fake, st, [0] * n)], other[0], 2, 30)
        found += bool(r and r[0][0] >= n - 1)
    print(f'known copies with replaced names found: {found}/20')
    score('control (Anchora) vs other', control, other)
    score('ours vs control (same authors)', ours, control)
    c = score('control again, as limit', control, other)[4]
    ex, st, com, s, cov = score('OURS vs other', ours, other)
    root = pathlib.Path(a.ours)
    show = lambda r: f'{r[0]:3d} tokens  {r[1].relative_to(root)}:{r[2]}-{r[3]}'
    print('longest with names kept:'); [print('  ', show(r)) for r in ex[:8]]
    print('longest by structure:'); [print('  ', show(r)) for r in st[:15]]
    for p, l in com[:10] + s[:10]: print('   shared comment/string at', p.relative_to(root), l)
    ok = (not ex or ex[0][0] < 40) and (cov <= 2 * c or cov < .02) and not com and not s
    print('RESULT', 'within the limits' if ok else 'ABOVE A LIMIT')
    return 0 if ok else 1

if __name__ == '__main__': sys.exit(main())
