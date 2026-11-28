#!/usr/bin/env python3
"""Table 2 robustness checks recomputed on all six models (320-1920), so every row uses the same
model set, the same val-tuned thresholds and the same paired flight bootstrap as the headline.
Inputs: data/v_{k}.csv (val threshold) and data/c_{k}.csv (threshold 0.25), the step-7 matched files."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/drone-res/scripts')
from step2_fit import fit_curve, threshold_at

D_ = '/home/claude/drone-res/data'
K = [320, 480, 640, 960, 1280, 1920]; lk = np.log(K)
CUT = {320: 8, 480: 16, 640: 20, 960: 34, 1280: 26, 1920: 60}      # step 7 cutoffs.json
EDGES = [0, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60, 1e9]
LOW, HIGH = [0, 1, 2, 3], [3, 4, 5]
B = int(sys.argv[1]) if len(sys.argv) > 1 else 500
seg = lambda v, idx: 1 - np.polyfit(lk[idx], np.log(np.asarray(v, float)[idx]), 1)[0]
V = {k: pd.read_csv(f'{D_}/v_{k}.csv', low_memory=False) for k in K}
C = {k: pd.read_csv(f'{D_}/c_{k}.csv', low_memory=False) for k in K}

def n50(d, f0=None):
    f = fit_curve(np.log(d.N.values), d.found.values.astype(float), d.w.values,
                  x0=f0['x'][:2] if f0 else None, fix_lapse=f0['lapse'] if f0 else None)
    return f, threshold_at(0.5, f)

def prep(raw, cut, col='found'):
    return {k: raw[k][(raw[k].N > 0) & (raw[k].N <= cut[k])].assign(found=lambda d: d[col]) for k in K}

def run(name, data, boot=True):
    F = {k: n50(data[k]) for k in K}; pt = [F[k][1] for k in K]
    row = dict(check=name, alpha_low=seg(pt, LOW), alpha_high=seg(pt, HIGH))
    if boot:
        clips = sorted(set.intersection(*[set(data[k].clip_id) for k in K]))
        by = {k: dict(list(data[k].groupby('clip_id'))) for k in K}
        rng, A = np.random.default_rng(0), []
        for _ in range(B):
            pick = rng.choice(clips, len(clips))
            v = []
            for k in K:
                try: v.append(n50(pd.concat([by[k][c] for c in pick if c in by[k]]), F[k][0])[1])
                except Exception: v.append(np.nan)
            if np.all(np.isfinite(v)): A.append([seg(v, LOW), seg(v, HIGH)])
        A = np.array(A); d = A[:, 1] - A[:, 0]
        row.update(low_lo=np.percentile(A[:, 0], 2.5), low_hi=np.percentile(A[:, 0], 97.5),
                   high_lo=np.percentile(A[:, 1], 2.5), high_hi=np.percentile(A[:, 1], 97.5),
                   diff=row['alpha_high'] - row['alpha_low'], diff_lo=np.percentile(d, 2.5),
                   diff_hi=np.percentile(d, 97.5), p_drop=np.mean(d < 0), n_boot=len(A))
    row['N50'] = ' '.join(f'{x:.2f}' for x in pt)
    print(f"{name:<34} low {row['alpha_low']:.2f}  high {row['alpha_high']:.2f}", flush=True)
    return row

t0 = time.time(); R = []
R.append(run('Headline: val threshold, centre match', prep(V, CUT)))
R.append(run('Stricter matching: IoU >= 0.5', prep(V, CUT, 'found_iou50')))
R.append(run('Fixed threshold 0.25', prep(C, CUT)))
nar = {k: EDGES[EDGES.index(CUT[k]) - 1] for k in K}
wid = {k: EDGES[EDGES.index(CUT[k]) + 1] for k in K}
R.append(run('Fit range one bin narrower', prep(V, nar)))
R.append(run('Fit range one bin wider', prep(V, wid)))
R.append(run('No fit-range cutoff', prep(V, {k: np.inf for k in K})))

# leave one flight out: point estimates, 35 runs
base = prep(V, CUT); flights = sorted(set.intersection(*[set(base[k].clip_id) for k in K]))
lofo = []
for fl in flights:
    pt = [n50(base[k][base[k].clip_id != fl])[1] for k in K]
    lofo.append((fl, seg(pt, LOW), seg(pt, HIGH)))
L = pd.DataFrame(lofo, columns=['flight', 'alpha_low', 'alpha_high'])
L.to_csv(f'{D_}/lofo6.csv', index=False)
R.append(dict(check=f'Leave one flight out ({len(L)} runs), min-max',
              alpha_low=L.alpha_low.median(), alpha_high=L.alpha_high.median(),
              low_lo=L.alpha_low.min(), low_hi=L.alpha_low.max(), high_lo=L.alpha_high.min(), high_hi=L.alpha_high.max(),
              p_drop=np.mean(L.alpha_high < L.alpha_low)))
print(f"LOFO low {L.alpha_low.min():.2f}-{L.alpha_low.max():.2f}  high {L.alpha_high.min():.2f}-{L.alpha_high.max():.2f}"
      f"  drop in {100*np.mean(L.alpha_high < L.alpha_low):.0f}% of runs")

# 1920 checkpoints (convergence_1920.csv, val threshold): swap the 1920 N50, 960 and 1280 from the headline fit
hd = [float(x) for x in R[0]['N50'].split()]
for ep, n in [('epoch 20', 9.01), ('epoch 30', 9.10), ('epoch 40', 9.47), ('best (49)', 9.78)]:
    v = hd[:5] + [n]
    R.append(dict(check=f'1920 model at {ep}', alpha_low=seg(v, LOW), alpha_high=seg(v, HIGH)))
    print(f"1920 {ep}: high {seg(v, HIGH):.2f}")
pd.DataFrame(R).to_csv(f'{D_}/bend_checks6.csv', index=False)
print(f'done in {time.time()-t0:.0f}s')
