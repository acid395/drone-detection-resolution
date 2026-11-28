#!/usr/bin/env python3
"""Det-Fly (folders 010 + 020) zero-shot results for the paper: recall of large drones by background,
and N50 on sky-background drones, LRDDv3 val thresholds, block bootstrap over 200-frame blocks."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/drone-res/scripts')
from step2_fit import fit_curve, threshold_at
D_ = '/home/claude/drone-res/data/detfly'
K = [320, 480, 640, 960, 1280, 1920]
EDGES = [0, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60, 1e9]
LRDD = {320: 5.57, 480: 6.18, 640: 5.95, 960: 6.65, 1280: 7.95, 1920: 9.78}
rng = np.random.default_rng(0)

def load(k):
    out = []
    for f in ['010', '020']:
        d = pd.read_csv(f'{D_}/{f}/v_{k}.csv', low_memory=False)
        s = pd.read_csv(f'{D_}/{f}/scene.csv')[['clip_id', 'img_name', 'scene_class']]
        out.append(d.merge(s, on=['clip_id', 'img_name']).assign(folder=f))
    return pd.concat(out, ignore_index=True)
V = {k: load(k) for k in K}

# 1. recall of large drones (N >= 20 at that input) by background, 1920 model, with block-bootstrap CI
B = V[1920][V[1920].N >= 20]
rows = []
for c in ['sky', 'ground', 'water', 'veg', 'built']:
    d = B[B.scene_class == c]
    by = d.groupby('clip_id').found.agg(['sum', 'size'])
    bs = []
    for _ in range(2000):
        p = by.loc[rng.choice(by.index, len(by))]
        bs.append(p['sum'].sum() / p['size'].sum())
    rows.append(dict(background=c, recall=d.found.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                     drones=len(d), blocks=d.clip_id.nunique(),
                     recall_010=d[d.folder == '010'].found.mean(), recall_020=d[d.folder == '020'].found.mean()))
R1 = pd.DataFrame(rows); print(R1.round(2).to_string(index=False)); R1.to_csv(f'{D_}/recall_by_background_1920.csv', index=False)

# 2. N50 on sky drones, each model; cutoff and reliability rule as in step 8
def bins(D):
    b = D.groupby(pd.cut(D.N, EDGES), observed=True).found.agg(['mean', 'size']); return b[b['size'] >= 20]
def cutoff(D):
    b = bins(D); i = int(b['mean'].values.argmax())
    return float(b.index[i].right) if b['mean'].values[i] - b['mean'].values[i:].min() > 0.10 else np.inf
def n50(d, x0=None, lapse=None):
    f = fit_curve(np.log(d.N.values), d.found.values.astype(float), d.w.values, x0=x0, fix_lapse=lapse)
    return f, threshold_at(0.5, f)
rows = []
for k in K:
    D = V[k][(V[k].scene_class == 'sky') & (V[k].N > 0)]; cut = cutoff(D); D = D[D.N <= cut]
    f, v = n50(D); by = dict(list(D.groupby('clip_id'))); cl = list(by)
    bs = []
    for _ in range(500):
        try: bs.append(n50(pd.concat([by[c] for c in rng.choice(cl, len(cl))]), f['x'][:2], f['lapse'])[1])
        except Exception: pass
    b = bins(D); below = float((D.N < v).mean())
    rows.append(dict(input=k, N50=v, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), LRDD_N50=LRDD[k],
                     ceiling=1 - f['lapse'], share_below=below, bin_min=b['mean'].min(), bin_max=b['mean'].max(),
                     n=len(D), blocks=D.clip_id.nunique(), fit_N_max=cut,
                     reliable=below >= 0.10 and b['mean'].min() <= 0.3 and b['mean'].max() >= 0.7))
R2 = pd.DataFrame(rows); print(R2.round(2).to_string(index=False)); R2.to_csv(f'{D_}/sky_n50_combined.csv', index=False)
print('\nsky recall by N bin, 320 / 480 / 640:')
print(pd.DataFrame({k: bins(V[k][V[k].scene_class == 'sky'])['mean'].round(2) for k in [320, 480, 640]}).to_string())
