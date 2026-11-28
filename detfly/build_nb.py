import json, sys
C = []
md = lambda s: C.append(dict(cell_type='markdown', metadata={}, source=s))
code = lambda s: C.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s))

md("""# Step 8: Det-Fly 020, zero-shot test of the six LRDDv3 models

Runtime → **T4 GPU**, then run the cells in order. About 1.5–2 hours, mostly copying images from Drive.
1. Setup · 2. Sample + copy (~40 min) · 3. Predictions (~45 min) · 4. N50 fits + coverage check · 5. α · 6. Save

No retraining: the models trained on LRDDv3 are run on Det-Fly as they are. Thresholds are the LRDDv3 val thresholds (Det-Fly has no val split of its own); fixed 0.25 is the check. Det-Fly has no range data, so this is pixels on target only.

If Colab disconnects: rerun cell 1 and continue. Finished steps are skipped; copies resume where they stopped.""")

code("""# 1. SETUP
from google.colab import drive
drive.mount('/content/drive', force_remount=False)
import os, sys, json, shutil, subprocess, time
import numpy as np, pandas as pd
!pip -q install -U "ultralytics>=8.4"

BASE  = '/content/drive/.shortcut-targets-by-id/1XQfDP0kFB_FDFbVRLV8lp5SCdj2u7KNP/iMAPLE'
DF    = f'{BASE}/Det-Fly/020'
BK    = f'{BASE}/LRDDv3_audit/step2_backup'
OUT   = f'{BK}/step8_detfly020'
MP    = f'{BASE}/Multi-resolution Project'
WORK  = '/content/step8'
LS    = '/content/scripts'
W = lambda n: f'{MP}/{n}/weights/best.pt'
MODELS = {                                    # the same six models as step 7
    'v26_320':  (320,  W('lrdd3_320_50ep_v26m.pt')),
    'v26_480':  (480,  W('lrdd3_480_50ep_v26m.pt')),
    'v26_640':  (640,  W('lrdd3_640_50ep_v26m.pt')),
    'v26_960':  (960,  W('lrdd3_960_50ep_v26m.pt')),
    'v26_1280': (1280, W('lrdd3_1280_50ep_v26m_run2.pt')),
    'v26_1920': (1920, W('lrdd3_1920_50ep_v26m.pt')),
}
IMG_W, IMG_H = 3840, 2160   # Det-Fly frames (checked on every copied image in cell 2)
BLOCK = 200                 # bootstrap unit: 200 consecutive frame numbers (Det-Fly has no sequence ids)
SMALL, N_REST = 20, 800     # keep every drone with N < 20 px at 1920 input, plus 800 larger ones spread over the frames

os.makedirs(LS, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(WORK, exist_ok=True)
for f in ['step2_infer.py', 'step2_fit.py']:
    shutil.copy(f'{BASE}/scripts/{f}', LS)
sys.path.insert(0, LS)

def run(*args, quiet=False):
    p = subprocess.Popen([sys.executable, '-u', *map(str, args)], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    lines = []
    for l in p.stdout:
        lines.append(l)
        if not quiet: print(l, end='')
    if p.wait():
        print(''.join(lines[-30:])); raise RuntimeError(f'{os.path.basename(str(args[0]))} failed')
    return lines

from PIL import Image
def readable(p):
    try:
        with Image.open(p) as im: im.load()
        return True
    except Exception:
        return False

def copy_ok(src, dst):
    for _ in range(3):
        shutil.copy(src, dst)
        if readable(dst): return True
    return False

for t, (k, w) in MODELS.items():
    print(f'{t:<9} {k:>5}  {"ok" if os.path.isfile(w) else "MISSING " + w}')
print('Det-Fly 020:', len(os.listdir(f'{DF}/images')), 'images,', len(os.listdir(f'{DF}/labels')), 'labels')
print('GPU:', subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip() or 'NONE -- switch to T4')""")

code("""# 2. SAMPLE + COPY (~40 min, resumes after a disconnect)
#    Recall is fitted as a function of N, so keeping more small drones does not bias N50;
#    it puts data where the curve rises for the high-resolution models.
S = f'{WORK}/sample'; os.makedirs(f'{S}/images', exist_ok=True)
if not os.path.exists(f'{S}/sample.csv'):
    rows = []
    for f in sorted(os.listdir(f'{DF}/labels')):
        if f.endswith('.txt'):
            for l in open(f'{DF}/labels/{f}'):
                p = l.split()
                if len(p) >= 5:
                    rows.append(dict(stem=f[:-4], cls=int(p[0]), cx_n=float(p[1]), cy_n=float(p[2]),
                                     w_n=float(p[3]), h_n=float(p[4])))
    L = pd.DataFrame(rows)
    imgs = {os.path.splitext(x)[0]: x for x in os.listdir(f'{DF}/images') if x.lower().endswith('.jpg')}
    L = L[L.stem.isin(imgs) & (L.cls == 0)].copy()
    L['img_name'] = L.stem.map(imgs); L['frame'] = L.stem.astype(int)
    L['clip_id'] = 'blk' + (L.frame // BLOCK).astype(str)
    L['img_w'], L['img_h'] = IMG_W, IMG_H
    L['box_w_px'], L['box_h_px'] = L.w_n * IMG_W, L.h_n * IMG_H
    L['box_geo_px'] = np.sqrt(L.box_w_px * L.box_h_px)
    small = L[L.box_geo_px * 1920 / IMG_W < SMALL]
    rest = L.drop(small.index).sort_values('frame')
    s = pd.concat([small, rest.iloc[::max(1, len(rest) // N_REST)]]).sort_values('frame')
    s['local_path'] = f'{S}/images/' + s.img_name
    s.drop(columns=['stem', 'w_n', 'h_n']).to_csv(f'{S}/sample.csv', index=False)
    print(f'{len(L)} drones in 020; sample {len(s)} ({len(small)} with N<{SMALL} at 1920 + {len(s)-len(small)} larger)')
s = pd.read_csv(f'{S}/sample.csv')
todo = s[~s.local_path.map(os.path.exists)]
t0, bad = time.time(), []
for i, r in enumerate(todo.itertuples(), 1):
    if not copy_ok(f'{DF}/images/{r.img_name}', r.local_path): bad.append(r.img_name)
    if i % 200 == 0: print(f'  {i}/{len(todo)}  {time.time()-t0:.0f}s', flush=True)
sizes = {Image.open(p).size for p in s.local_path}
print(f'{len(s)} images, {s.clip_id.nunique()} blocks, {len(bad)} unreadable, image sizes {sizes}')
print('N at each input, percentiles 5/25/50/75/95:')
for k in [320, 480, 640, 960, 1280, 1920]:
    print(f'  {k:>5}', np.percentile(s.box_geo_px * k / IMG_W, [5, 25, 50, 75, 95]).round(1))
assert not bad and sizes == {(IMG_W, IMG_H)}""")

code("""# 3. PREDICTIONS: each model on the sampled images at its own input size (~45 min); saved to Drive as they finish
for t, (k, w) in MODELS.items():
    out = f'{WORK}/preds_{t}'
    if not os.path.exists(f'{out}/timings.csv') and os.path.exists(f'{OUT}/preds_{t}/timings.csv'):
        shutil.copytree(f'{OUT}/preds_{t}', out, dirs_exist_ok=True)
    if os.path.exists(f'{out}/timings.csv'):
        print(f'{t}: using saved predictions'); continue
    run(f'{LS}/step2_infer.py', '--sample', f'{WORK}/sample/sample.csv', '--models', f'{k}={w}',
        '--out-dir', out, '--conf', 0.001, '--batch', 4 if k >= 1920 else 8, quiet=True)
    shutil.copytree(out, f'{OUT}/preds_{t}', dirs_exist_ok=True)
    print(f'{t}: done', flush=True)""")

code("""# 4. N50 FITS + COVERAGE CHECK, at the LRDDv3 val thresholds and at 0.25 (~10 min)
from step2_fit import fit_curve, threshold_at
TH = json.load(open(f'{BK}/step7_ladder6/val_thresholds.json'))
LRDD = {320: 5.57, 480: 6.18, 640: 5.95, 960: 6.65, 1280: 7.95, 1920: 9.78}   # LRDDv3 N50, val thresholds
EDGES = [0, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60, 1e9]

def fit(t, conf, tag):
    rd = f'{WORK}/results_{t}_{tag}'
    if not os.path.exists(f'{rd}/matched.csv'):
        run(f'{LS}/step2_fit.py', '--sample', f'{WORK}/sample/sample.csv', '--preds', f'{WORK}/preds_{t}',
            '--out-dir', rd, '--conf', conf, '--boot', 1, '--weight-clips', quiet=True)
    return pd.read_csv(f'{rd}/matched.csv', low_memory=False)

def bins(D):
    b = D.groupby(pd.cut(D.N, EDGES), observed=True).found.agg(['mean', 'size'])
    return b[b['size'] >= 20]

def cutoff(D):
    b = bins(D); i = int(b['mean'].values.argmax())
    return float(b.index[i].right) if b['mean'].values[i] - b['mean'].values[i:].min() > 0.10 else np.inf

def n50(d, x0=None, lapse=None):
    f = fit_curve(np.log(d.N.values), d.found.values.astype(float), d.w.values, x0=x0, fix_lapse=lapse)
    return f, threshold_at(0.5, f)

def n50_ci(d, n=300):
    f, v = n50(d)
    rng = np.random.default_rng(0); by = dict(list(d.groupby('clip_id'))); cl = list(by)
    bs = [n50(pd.concat([by[c] for c in rng.choice(cl, len(cl))]), f['x'][:2], f['lapse'])[1] for _ in range(n)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return v, lo, hi, 1 - f['lapse']

CUT, ROWS = {}, []
for t, (k, _) in MODELS.items():
    CUT[t] = cutoff(fit(t, 0.25, 'c25'))
    for conf, tag in ((TH[t], 'val'), (0.25, 'c25')):
        D = fit(t, conf, tag); D = D[(D.N > 0) & (D.N <= CUT[t])]
        v, lo, hi, ceil = n50_ci(D)
        b = bins(D)
        below = float((D.N < v).mean())
        # the rising limb is observed only if some bins sit low and some high, with drones on both sides of N50
        ok = below >= 0.10 and b['mean'].min() <= 0.3 and b['mean'].max() >= 0.7
        ROWS.append(dict(model=t, imgsz=k, threshold=tag, conf=conf, N50=round(v, 2), lo=round(lo, 2), hi=round(hi, 2),
                         ceiling=round(ceil, 3), LRDD_N50=LRDD[k], share_below_N50=round(below, 3),
                         bin_recall_min=round(b['mean'].min(), 2), bin_recall_max=round(b['mean'].max(), 2),
                         n=len(D), fit_N_max=CUT[t], reliable=ok))
N = pd.DataFrame(ROWS)
print(N.drop(columns=['conf']).to_string(index=False)); N.to_csv(f'{WORK}/n50_detfly020.csv', index=False)

print('\\nrecall by N bin, val thresholds (bins with >= 20 drones):')
R = {k: bins(fit(t, TH[t], 'val'))['mean'].round(2) for t, (k, _) in MODELS.items()}
print(pd.DataFrame(R).to_string())""")

code("""# 5. ALPHA: paired block bootstrap (the same resampled blocks for every model), val thresholds
LOW, HIGH = [0, 1, 2, 3], [3, 4, 5]   # 320-960 and 960-1920
K = [k for k, _ in MODELS.values()]; lk = np.log(K)
V = {t: (lambda D: D[(D.N > 0) & (D.N <= CUT[t])])(fit(t, TH[t], 'val')) for t in MODELS}
P = {t: n50(V[t]) for t in MODELS}
seg = lambda v, idx: 1 - np.polyfit(lk[idx], np.log(np.asarray(v)[idx]), 1)[0]
pt = [P[t][1] for t in MODELS]
blocks = sorted(set().union(*[set(V[t].clip_id) for t in MODELS]))
by = {t: dict(list(V[t].groupby('clip_id'))) for t in MODELS}
rng, bl, bh = np.random.default_rng(0), [], []
for _ in range(500):
    pick = rng.choice(blocks, len(blocks))
    v = [n50(pd.concat([by[t][c] for c in pick if c in by[t]]), P[t][0]['x'][:2], P[t][0]['lapse'])[1] for t in MODELS]
    bl.append(seg(v, LOW)); bh.append(seg(v, HIGH))
bl, bh = np.array(bl), np.array(bh)
rel = N[N.threshold == 'val'].set_index('imgsz').reliable
print(f'alpha 320-960:  {seg(pt, LOW):.2f}  [{np.nanpercentile(bl, 2.5):.2f}, {np.nanpercentile(bl, 97.5):.2f}]'
      f'   all four fits reliable: {bool(rel[[K[i] for i in LOW]].all())}')
print(f'alpha 960-1920: {seg(pt, HIGH):.2f}  [{np.nanpercentile(bh, 2.5):.2f}, {np.nanpercentile(bh, 97.5):.2f}]'
      f'   all three fits reliable: {bool(rel[[K[i] for i in HIGH]].all())}')
d = bh - bl
print(f'difference (high - low): {np.nanmedian(d):+.2f} [{np.nanpercentile(d, 2.5):+.2f}, {np.nanpercentile(d, 97.5):+.2f}],'
      f' drop in {100 * np.nanmean(d < 0):.0f}% of resamples')
print('LRDDv3 for comparison: 0.86 [0.74, 1.24] and 0.45 [0.33, 0.59]')
print('A segment that contains an unreliable fit should not be reported as a test of the bend.')
pd.DataFrame(dict(alpha_low=bl, alpha_high=bh)).to_csv(f'{WORK}/alpha_boot_detfly020.csv', index=False)""")

code("""# 6. SAVE to Drive and confirm it landed
json.dump(CUT, open(f'{WORK}/cutoffs.json', 'w'))
for x in os.listdir(WORK):
    src = f'{WORK}/{x}'
    if x == 'sample':
        shutil.copy(f'{src}/sample.csv', OUT); continue
    (shutil.copytree(src, f'{OUT}/{x}', dirs_exist_ok=True) if os.path.isdir(src) else shutil.copy(src, OUT))
time.sleep(5)
ok = all(os.path.getsize(f'{OUT}/{f}') == os.path.getsize(f'{WORK}/{f}') for f in ['n50_detfly020.csv', 'alpha_boot_detfly020.csv'])
print('saved to', OUT, 'OK' if ok else '** FAILED -- Drive full?')""")

nb = dict(cells=C, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4', provenance=[]),
          kernelspec=dict(name='python3', display_name='Python 3'), language_info=dict(name='python')),
          nbformat=4, nbformat_minor=0)
for c in nb['cells']:
    c['source'] = [l + '\n' for l in c['source'].split('\n')]; c['source'][-1] = c['source'][-1].rstrip('\n')
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
