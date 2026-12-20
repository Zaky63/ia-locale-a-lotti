#!/usr/bin/env python3
"""Legge le coppie chiave/valore dell'intestazione GGUF (senza dipendenze) e un riepilogo dei tensori.
Uso: python3 -I gguf_meta.py FILE.gguf"""
import struct, sys
from collections import Counter

T = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}

def rd(f, fmt):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

def rstr(f):
    return f.read(rd(f, '<Q')).decode('utf-8', 'replace')

def rval(f, t):
    if t in T:
        return rd(f, T[t])
    if t == 8:
        return rstr(f)
    if t == 9:
        et, n = rd(f, '<I'), rd(f, '<Q')
        vals = [rval(f, et) for _ in range(n)]
        return vals if n <= 8 else f'<array type={et} len={n}>'
    raise ValueError(t)

with open(sys.argv[1], 'rb') as f:
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = rd(f, '<I'), rd(f, '<Q'), rd(f, '<Q')
    print(f'gguf v{ver} tensors={nt} kv={nkv}')
    for _ in range(nkv):
        k = rstr(f); t = rd(f, '<I'); v = rval(f, t)
        if 'tokenizer.ggml.' in k and isinstance(v, str) and v.startswith('<array'):
            pass
        if k == 'tokenizer.chat_template':
            v = f'<{len(v)} chars>'
        print(f'{k} = {v}')
    types = Counter(); exp_layers = set(); recs = []
    for _ in range(nt):
        name = rstr(f); nd = rd(f, '<I'); [rd(f, '<Q') for _ in range(nd)]
        gt = rd(f, '<I'); off = rd(f, '<Q')
        types[gt] += 1; recs.append((off, name))
        if '_exps' in name:
            exp_layers.add(int(name.split('.')[1]))
    import os
    align = 32
    data_start = (f.tell() + align - 1) // align * align
    total = os.path.getsize(sys.argv[1]) - data_start
    recs.sort()
    sizes = {n: (recs[i + 1][0] if i + 1 < len(recs) else total) - o for i, (o, n) in enumerate(recs)}
    exp_by_layer = Counter()
    for n, s in sizes.items():
        if '_exps' in n:
            exp_by_layer[int(n.split('.')[1])] += s
    exp_tot = sum(exp_by_layer.values())
    print('tensor ggml types (id:count):', dict(types))
    print('layers with *_exps tensors:', len(exp_layers), (min(exp_layers), max(exp_layers)) if exp_layers else '')
    print(f'tensor data: {total/2**30:.2f} GiB; routed experts: {exp_tot/2**30:.2f} GiB; rest: {(total-exp_tot)/2**30:.2f} GiB')
    vals = sorted(set(exp_by_layer.values()))
    print('expert bytes per layer (MiB): min %.1f max %.1f' % (vals[0]/2**20, vals[-1]/2**20))
