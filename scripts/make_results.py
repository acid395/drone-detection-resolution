#!/usr/bin/env python3
"""Final figures and tables for the resolution-ladder results (LRDDv3 test set, YOLO26m).
Everything measured from per-drone data is recomputed here from matched.csv (val-tuned
thresholds); values from separate runs (mAP, latency, GFLOPs, control checks) are entered
below with the run they came from."""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, NullLocator
sys.path.insert(0, '/home/claude/drone-res/scripts')
from step2_fit import fit_curve, threshold_at, curve

D_ = '/home/claude/drone-res/data'; OUT = '/home/claude/drone-res/figs'
K = [320, 480, 640, 960, 1280, 1920]
TH = {320: 0.09, 480: 0.254, 640: 0.177, 960: 0.373, 1280: 0.48, 1920: 0.417}   # step 7, cell 5
CUT = {320: 8, 480: 16, 640: 20, 960: 34, 1280: 26, 1920: 60}                    # step 7 cutoffs.json
MAP = {320: 0.2085, 480: 0.3825, 640: 0.4806, 960: 0.6232, 1280: 0.6884, 1920: 0.7965}  # eval_map, drone mAP50
GFLOPS = {320: 18.7, 480: 42.1, 640: 75.0, 960: 169.4, 1280: 302.8, 1920: 692.5}        # step2_infer
LAT = {320: (14.04, 17.13), 480: (14.14, 18.21), 640: (13.65, 18.25), 960: (25.31, 20.85),
       1280: (44.16, 26.51), 1920: (104.46, 53.28)}   # T4, batch 1, one session Nov 20: fp32 inference, fp16 total
BAD_RANGE = {'05-06-2025/DJI_0136'}                    # range metadata wrong (confirmed by Knut)
B = 1000
RNG = np.random.default_rng(0)

INK, INK2, GRID, BLUE = '#0b0b0b', '#52514e', '#e6e5e1', '#2a78d6'
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']     # validated categorical slots 1-4
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'figure.dpi': 150, 'savefig.bbox': 'tight'})
def save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(f'{OUT}/{name}.{ext}', dpi=300)
    plt.close(fig)

# ---------- data ----------
RAW = {k: pd.read_csv(f'{D_}/v_{k}.csv', low_memory=False) for k in K}
FIT = {k: RAW[k][(RAW[k].N > 0) & (RAW[k].N <= CUT[k])] for k in K}
clips = sorted(set.intersection(*[set(FIT[k].clip_id) for k in K]))
BY = {k: dict(list(FIT[k].groupby('clip_id'))) for k in K}

def n50(d, f0=None):
    f = fit_curve(np.log(d.N.values), d.found.values.astype(float), d.w.values,
                  x0=f0['x'][:2] if f0 else None, fix_lapse=f0['lapse'] if f0 else None)
    return f, threshold_at(0.5, f)

F = {k: n50(FIT[k]) for k in K}
lk = np.log(K)
def seg(v, idx): return 1 - np.polyfit(lk[idx], np.log(np.asarray(v)[idx]), 1)[0]
LOW, HIGH = [0, 1, 2, 3], [3, 4, 5]           # 320-960, 960-1920 (960 shared)

boots = []
for _ in range(B):                              # paired: the same flights for every model
    pick = RNG.choice(clips, len(clips))
    boots.append([n50(pd.concat([BY[k][c] for c in pick if c in BY[k]]), F[k][0])[1] for k in K])
boots = np.array(boots); ok = np.isfinite(boots).all(1); boots = boots[ok]
N50 = np.array([F[k][1] for k in K]); N50_ci = np.percentile(boots, [2.5, 97.5], axis=0)
a_lo = seg(N50, LOW); a_hi = seg(N50, HIGH)
A = np.array([[seg(b, LOW), seg(b, HIGH)] for b in boots])
a_lo_ci, a_hi_ci = np.percentile(A[:, 0], [2.5, 97.5]), np.percentile(A[:, 1], [2.5, 97.5])
d_ci = np.percentile(A[:, 1] - A[:, 0], [2.5, 97.5]); p_drop = np.mean(A[:, 1] < A[:, 0])
a_all = 1 - np.polyfit(lk, np.log(N50), 1)[0]; a_all_ci = np.percentile([1 - np.polyfit(lk, np.log(b), 1)[0] for b in boots], [2.5, 97.5])

# range in metres (val thresholds, DJI_0136 excluded)
def r50(d, f0=None):
    f = fit_curve(-np.log(d.dist_m.values), d.found.values.astype(float), d.w.values,
                  x0=f0['x'][:2] if f0 else None, fix_lapse=f0['lapse'] if f0 else None)
    t = threshold_at(0.5, f); return f, (1 / t if np.isfinite(t) and t > 0 else np.nan)
R50, R50_ci, RBY, RFIT = {}, {}, {}, {}
for k in K:
    d = RAW[k][RAW[k].dist_m.notna() & (RAW[k].dist_m > 0) & ~RAW[k].clip_id.isin(BAD_RANGE)].copy()
    d['w'] = 1 / d.groupby('clip_id').img_name.transform('size')
    f, R50[k] = r50(d); by = dict(list(d.groupby('clip_id'))); cl = list(by)
    R50_ci[k] = np.nanpercentile([r50(pd.concat([by[c] for c in RNG.choice(cl, len(cl))]), f)[1] for _ in range(500)], [2.5, 97.5])
    RBY[k], RFIT[k] = by, f
# exponent of the measured range, R50 ~ k^e, per segment; paired over flights (own generator, so nothing above or below changes)
RNG_R = np.random.default_rng(1)
rclips = sorted(set.intersection(*[set(RBY[k]) for k in K]))
rseg = lambda v, idx: np.polyfit(lk[idx], np.log(np.asarray(v, float)[idx]), 1)[0]
RB = []
for _ in range(B):
    pick = RNG_R.choice(rclips, len(rclips))
    RB.append([r50(pd.concat([RBY[k][c] for c in pick]), RFIT[k])[1] for k in K])
RB = np.array(RB); RB = RB[np.isfinite(RB).all(1)]
Rv = [R50[k] for k in K]; e_lo, e_hi = rseg(Rv, LOW), rseg(Rv, HIGH)
E = np.array([[rseg(b, LOW), rseg(b, HIGH)] for b in RB])
e_lo_ci, e_hi_ci = np.percentile(E[:, 0], [2.5, 97.5]), np.percentile(E[:, 1], [2.5, 97.5]); e_drop = np.mean(E[:, 1] < E[:, 0])
r_step = RB[:, 5] / RB[:, 3]; r_step_ci = np.percentile(r_step, [2.5, 97.5])    # R50 gain for 960 -> 1920

# ---------- Figure 1: recall vs pixels on target, one panel per resolution ----------
EDGES = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60])
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
for ax, k in zip(axs.flat, K):
    d = RAW[k][RAW[k].N > 0]
    d = d.assign(b=pd.cut(d.N, EDGES))
    rows = []
    for b, g in d.groupby('b', observed=True):
        if len(g) < 20: continue
        gc = dict(list(g.groupby('clip_id'))); cl = list(gc)
        bs = [np.mean(pd.concat([gc[c] for c in RNG.choice(cl, len(cl))]).found) for _ in range(300)]
        rows.append((np.sqrt(b.left * b.right), g.found.mean(), *np.percentile(bs, [2.5, 97.5]), b.right <= CUT[k]))
    r = np.array(rows, dtype=float)
    for used, alpha in ((1, 1.0), (0, 0.35)):
        m = r[:, 4] == used
        ax.errorbar(r[m, 0], r[m, 1], yerr=[r[m, 1] - r[m, 2], r[m, 3] - r[m, 1]], fmt='o', ms=3.5,
                    color=BLUE, alpha=alpha, elinewidth=1, capsize=0, zorder=3)
    xs = np.exp(np.linspace(np.log(1.2), np.log(CUT[k]), 200)); f = F[k][0]
    ax.plot(xs, curve(np.log(xs), f['m'], f['beta'], f['lapse']), color=BLUE, lw=2, zorder=2)
    ax.axvline(F[k][1], color=INK2, lw=1, ls='--', zorder=1)
    ax.text(F[k][1] * 1.08, 0.04, f'N50 = {F[k][1]:.1f} px', color=INK2, fontsize=8)
    ax.set_title(f'{k} px input'); ax.set_xscale('log'); ax.set_ylim(0, 1.02); ax.set_xlim(1.2, 70)
    ax.set_xticks([2, 5, 10, 20, 50]); ax.set_xticklabels(['2', '5', '10', '20', '50'])
    ax.xaxis.set_minor_locator(NullLocator())
fig.supxlabel('Pixels on target, N (√(w·h) at model input, log scale)', fontsize=9, color=INK, y=0.02)
for ax in axs[:, 0]: ax.set_ylabel('Recall')
fig.suptitle('Recall rises with pixels on target at every resolution', x=0.02, ha='left', fontsize=10.5, fontweight='bold', color=INK)
fig.text(0.02, -0.04, 'Points: binned recall, 95% flight-bootstrap CI (faded bins lie above each model\'s fitted range). '
         'Line: psychometric fit at the model\'s val-tuned threshold.', fontsize=7.5, color=INK2)
save(fig, 'fig1_recall_vs_pixels')

# ---------- Figure 2: the bend ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1))
x = np.array(K, float)
a1.errorbar(x, N50, yerr=[N50 - N50_ci[0], N50_ci[1] - N50], fmt='o', ms=5, color=BLUE, elinewidth=1.2, capsize=0, zorder=3)
for idx, a in ((LOW, a_lo), (HIGH, a_hi)):
    c = np.polyfit(lk[idx], np.log(N50[idx]), 1); xx = np.exp(np.linspace(lk[idx][0], lk[idx][-1], 50))
    a1.plot(xx, np.exp(np.polyval(c, np.log(xx))), color=INK2, lw=1.2, ls='--', zorder=2)
a1.text(560, 9.2, f'α = {a_lo:.2f}\n[{a_lo_ci[0]:.2f}, {a_lo_ci[1]:.2f}]', color=INK, fontsize=8, ha='center')
a1.text(1450, 4.4, f'α = {a_hi:.2f}\n[{a_hi_ci[0]:.2f}, {a_hi_ci[1]:.2f}]', color=INK, fontsize=8, ha='center')
a1.set_xscale('log'); a1.set_xticks(K); a1.set_xticklabels(K); a1.minorticks_off()
a1.set_xlabel('Input resolution (px, long side)'); a1.set_ylabel('N50 (pixels on target)')
a1.set_title('Pixels needed: flat to 960, then rising', loc='left'); a1.set_ylim(0, 12)
r = np.array([R50[k] for k in K]); rc = np.array([R50_ci[k] for k in K]).T
a2.errorbar(x, r, yerr=[r - rc[0], rc[1] - r], fmt='o', ms=5, color=BLUE, elinewidth=1.2, capsize=0, zorder=3)
a2.plot(x, r[0] * x / x[0], color=INK2, lw=1, ls=':', zorder=1)
a2.text(700, 4.0, 'dotted: range ∝ resolution', color=INK2, fontsize=7.5)
a2.set_xscale('log'); a2.set_yscale('log'); a2.set_xticks(K); a2.set_xticklabels(K); a2.minorticks_off()
a2.set_ylim(1.8, 60); a2.set_yticks([2, 5, 10, 20, 40]); a2.set_yticklabels(['2', '5', '10', '20', '40']); a2.yaxis.set_minor_locator(NullLocator())
a2.set_xlabel('Input resolution (px, long side)'); a2.set_ylabel('50% detection range (m)')
a2.set_title('Range: grows with resolution, then flattens', loc='left')
fig.text(0.02, -0.14, f'95% flight-bootstrap CIs. Left: dashed lines are power-law fits per segment; the drop in α '
         f'({a_hi - a_lo:+.2f}, CI [{d_ci[0]:+.2f}, {d_ci[1]:+.2f}]) appears in {100*p_drop:.0f}% of paired resamples. '
         'Right: flight DJI_0136 excluded (bad range metadata).', fontsize=7.5, color=INK2, wrap=True)
save(fig, 'fig2_bend')

# ---------- Figure 3: range vs cost ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, xv, xl, xlog in ((a1, [LAT[k][1] for k in K], 'Latency, fp16 end to end (ms, T4, batch 1)', False),
                         (a2, [GFLOPS[k] for k in K], 'Compute per frame (GFLOPs)', True)):
    ax.plot(xv, r, color=BLUE, lw=2, marker='o', ms=5, zorder=3)
    for xi, yi, k in zip(xv, r, K):
        ax.annotate(f'{k}', (xi, yi), textcoords='offset points', xytext=(-8, 8) if k == 960 else ((6, -12) if k in (320, 480, 1280) else (6, 3)), fontsize=7.5, color=INK2)
    ax.set_xlabel(xl)
    if xlog:
        ax.set_xscale('log'); ax.set_xticks([20, 50, 100, 200, 500]); ax.set_xticklabels(['20', '50', '100', '200', '500'])
        ax.xaxis.set_minor_locator(NullLocator())
a1.set_ylabel('50% detection range (m)'); a1.set_ylim(0, 45)
a1.set_title('Range bought per millisecond', loc='left'); a2.set_title('Range bought per GFLOP', loc='left')
fig.text(0.02, -0.08, 'Labels: input resolution. Up to 1280 every model runs in under 27 ms (fp16); 1920 doubles '
         'the latency for 6 m more range.', fontsize=7.5, color=INK2)
save(fig, 'fig3_range_vs_cost')

# ---------- Figure 4: background ----------
S = pd.read_csv(f'{D_}/scene_labels_35.csv')[['clip_id', 'img_name', 'scene_class']]
CL = ['built', 'veg', 'water', 'sky']; NAME = {'built': 'Buildings', 'veg': 'Vegetation', 'water': 'Water', 'sky': 'Sky'}
bg = {c: [] for c in CL}; allD = []
for k in K:
    d = FIT[k].merge(S, on=['clip_id', 'img_name'], how='left'); d['model'] = str(k); allD.append(d)
    for c in CL:
        g = d[d.scene_class == c]
        bg[c].append(n50(g, F[k][0])[1] if len(g) >= 60 else np.nan)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for c, col in zip(CL, CAT):
    ax.plot(K, bg[c], color=col, lw=2, marker='o', ms=4.5)
    ax.text(1920 * 1.06, bg[c][-1], NAME[c], color=INK, fontsize=8, va='center')
ax.set_xscale('log'); ax.set_xticks(K); ax.set_xticklabels(K); ax.minorticks_off(); ax.set_xlim(290, 2600)
ax.set_xlabel('Input resolution (px, long side)'); ax.set_ylabel('N50 (pixels on target)')
ax.set_title('Sky needs the fewest pixels; every background\nneeds more at 1920', loc='left')
fig.text(0.02, -0.11, 'Point estimates at each model\'s val threshold. Water (13% of drones) and sky (10%)\nare noisier; within-flight effects with CIs are in Table 3.', fontsize=7.5, color=INK2)
save(fig, 'fig4_background')

import statsmodels.api as sm, statsmodels.formula.api as smf
Dd = pd.concat(allD); Dd = Dd[Dd.scene_class.isin(CL)].copy(); Dd['y'] = Dd.found.astype(int); Dd['logN'] = np.log(Dd.N)
m = smf.glm('y ~ C(model):logN + C(model) + C(scene_class, Treatment("built")) + C(clip_id)', Dd,
            family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Dd.clip_id)[0]})
beta = m.params[[x for x in m.params.index if 'logN' in x]].mean()
FE = {}
for x in m.params.index:
    if 'scene_class' in x:
        b, se = m.params[x], m.bse[x]; c = x.split('[T.')[1].rstrip(']')
        FE[c] = (np.exp(-b / beta), np.exp(-(b + 1.96 * se) / beta), np.exp(-(b - 1.96 * se) / beta))
share = S.scene_class.value_counts(normalize=True)

# ---------- tables ----------
ci = lambda v, lo, hi, p=2: f'{v:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]'
T1 = pd.DataFrame([{
    'Input (px)': k, 'Val threshold': TH[k], 'N50 (px)': ci(N50[i], N50_ci[0][i], N50_ci[1][i]),
    'Ceiling': f'{1 - F[k][0]["lapse"]:.2f}', 'Drone mAP50': f'{MAP[k] + 1e-9:.3f}',
    '50% range (m)': ci(R50[k], *R50_ci[k], p=1), 'GFLOPs': f'{GFLOPS[k]:.0f}',
    'Latency fp32 inf. (ms)': f'{LAT[k][0]:.1f}', 'Latency fp16 total (ms)': f'{LAT[k][1]:.1f}'} for i, k in enumerate(K)])
BC = pd.read_csv(f'{D_}/bend_checks6.csv')       # scripts/bend_checks6.py: all six models, val thresholds, 500 paired resamples
T2 = [['Headline: paired bootstrap, power law per segment', ci(a_lo, *a_lo_ci), ci(a_hi, *a_hi_ci), f'{100*p_drop:.0f}%'],
      ['Fit B on each segment (step 7)', '0.92 [0.71, 1.22]', '0.51 [0.37, 0.69]', '-']]
for r in BC.iloc[1:6].itertuples():
    T2.append([r.check, ci(r.alpha_low, r.low_lo, r.low_hi), ci(r.alpha_high, r.high_lo, r.high_hi), f'{100*r.p_drop:.0f}%'])
r = BC.iloc[6]
T2.append([r.check.replace(', min-max', ''), f'{r.low_lo:.2f}-{r.low_hi:.2f}', f'{r.high_lo:.2f}-{r.high_hi:.2f}', f'{100*r.p_drop:.0f}% of runs'])
T2.append(['1920 model at epoch 20 / 30 / 40 / best (49)', '-', ' / '.join(f'{x:.2f}' for x in BC.iloc[7:11].alpha_high), '-'])
T2.append([f'Measured R50 in place of N50 ({len(rclips)} flights with range)', ci(e_lo, *e_lo_ci), ci(e_hi, *e_hi_ci), f'{100*e_drop:.0f}%'])
T2 = pd.DataFrame(T2, columns=['Check', 'alpha, 320-960', 'alpha, 960-1920', 'Drop in resamples'])
T2_note = (f'Difference (high - low) {a_hi - a_lo:+.2f} [{d_ci[0]:+.2f}, {d_ci[1]:+.2f}], drop in {100*p_drop:.1f}% of '
           f'{len(boots)} paired resamples. Single alpha over all six: {a_all:.2f} [{a_all_ci[0]:.2f}, {a_all_ci[1]:.2f}]. '
           'All rows use the six models; checks use 500 paired flight resamples. Narrower fit range leaves 320 at its own '
           'cutoff: one bin lower (6 px) puts its 50% point outside the fitted data. Leave-one-out runs over the 33 flights '
           'with drones in every model\'s fit range. Checkpoint rows swap in the 1920 checkpoint\'s N50 (point estimates). '
           f'Last row: exponent of the measured 50% range, R50 ~ k^e, {len(RB)} paired resamples; '
           f'R50 gain from 960 to 1920 px is {Rv[5] / Rv[3]:.2f}x [{r_step_ci[0]:.2f}, {r_step_ci[1]:.2f}].')
T3 = pd.DataFrame([{'Background': NAME[c], 'Share of drones': f'{100*share.get(c, 0):.0f}%',
    **{f'N50 @{k}': f'{bg[c][i]:.1f}' for i, k in enumerate(K)},
    'Within-flight N50 vs buildings': ('1 (reference)' if c == 'built' else ci(*FE[c]))} for c in CL])
T4 = pd.DataFrame([
    ['Architecture at 960: YOLO11m vs YOLO26m (threshold 0.25)', 'N50 6.32 vs 6.33 px; difference +0.01 [-0.23, +0.15]; same latency'],
    ['Training seed at 960: seed 0 vs seed 1 (threshold 0.25)', 'N50 6.33 vs 6.20 px (2%); drone mAP50 0.6232 vs 0.6237'],
    ['1920 checkpoints: epoch 20 / 30 / 40 / best (49)', 'N50 9.01 / 9.10 / 9.47 / 9.78 px (val threshold): rises with training'],
    ['First 1280 run (diverged after epoch 14) vs clean rerun', 'Drone mAP50 0.691 vs 0.688; rerun used in all results'],
], columns=['Control', 'Result'])
# Table 5: Det-Fly zero-shot (scripts/detfly_combined.py; folders 010 + 020, 200-frame block bootstrap)
DF5a = pd.read_csv(f'{D_}/detfly/recall_by_background_1920.csv')
DF5b = pd.read_csv(f'{D_}/detfly/sky_n50_combined.csv').set_index('input')
LRDD_SKY = {320: (3.35, 2.80, 3.92), 480: (3.58, 3.24, 3.97), 640: (3.21, 2.89, 3.81)}   # LRDDv3 sky drones, free fit, flight bootstrap
NAME5 = {'sky': 'Sky', 'ground': 'Ground', 'water': 'Water', 'veg': 'Vegetation', 'built': 'Buildings'}
T5 = pd.DataFrame([{'Background': NAME5[r.background], 'Recall, large drones at 1920': ci(r.recall, r.lo, r.hi),
                    'Drones': int(r.drones)} for r in DF5a.itertuples()])
T5b = pd.DataFrame([{'Input': k, 'Det-Fly sky N50 (px)': ci(DF5b.N50[k], DF5b.lo[k], DF5b.hi[k]),
                     'LRDDv3 sky N50 (px)': ci(*LRDD_SKY[k])} for k in (320, 480, 640)])
for name, t in (('table1_by_resolution', T1), ('table2_bend_checks', T2), ('table3_background', T3), ('table4_controls', T4),
                ('table5a_detfly_background', T5), ('table5b_detfly_sky_n50', T5b)):
    t.to_csv(f'{OUT}/{name}.csv', index=False)
    t.to_latex(f'{OUT}/{name}.tex', index=False, escape=True)
with open(f'{OUT}/tables.md', 'w') as fh:
    for title, t, note in (('Table 1. Results by input resolution (YOLO26m, 35 test flights)', T1,
                            'N50 and range at each model\'s val-tuned threshold, 95% flight-bootstrap CIs; range excludes DJI_0136.'),
                           ('Table 2. The bend at 960 px', T2, T2_note),
                           ('Table 3. Background behind the drone', T3,
                            'N50 per background at each model\'s val threshold (rising limb, ceiling shared with the model\'s pooled fit). '
                            'Last column: within-flight effect from a logistic model with flight fixed effects, cluster-robust 95% CI.'),
                           ('Table 4. Controls', T4, ''),
                           ('Table 5a. Det-Fly zero-shot: recall of large drones by background', T5,
                            'Folders 010 and 020, LRDDv3 val thresholds, no retraining; large = at least 20 px at 1920 input; '
                            '95% CIs from 200-frame block bootstrap. Background from SegFormer (ADE20K), as for LRDDv3.'),
                           ('Table 5b. N50 on sky-background drones, Det-Fly vs LRDDv3', T5b,
                            'Sky drones only. 960 and above are not reported: fewer than 10% of Det-Fly sky drones lie below their N50, '
                            'so those fits are not constrained.')):
        fh.write(f'## {title}\n\n{t.to_markdown(index=False)}\n\n{note}\n\n')
print(open(f'{OUT}/tables.md').read())
