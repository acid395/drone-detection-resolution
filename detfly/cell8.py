# 8. SKY-ONLY CHECK: label the background behind each drone (SegFormer, as for LRDDv3), refit N50 on sky drones (~15 min)
#    Needs the copied images (cell 2) and cells 4 and 5 run in this session. After a reset: rerun cells 1-5 first.
shutil.copy(f'{BASE}/scripts/scene_labels.py', LS)
s = pd.read_csv(f'{WORK}/sample/sample.csv')
assert s.local_path.map(os.path.exists).all(), 'images missing locally -- rerun cell 2'
sl = f'{WORK}/scene_labels_detfly.csv'
if not os.path.exists(sl):
    hw, hh = s.box_w_px / 2, s.box_h_px / 2
    s.assign(x1=s.cx_n * s.img_w - hw, x2=s.cx_n * s.img_w + hw, y1=s.cy_n * s.img_h - hh, y2=s.cy_n * s.img_h + hh
             )[['clip_id', 'img_name', 'x1', 'y1', 'x2', 'y2', 'cls']].to_csv(f'{WORK}/manifest_detfly.csv', index=False)
    run(f'{LS}/scene_labels.py', '--manifest', f'{WORK}/manifest_detfly.csv', '--sample', f'{WORK}/sample/sample.csv',
        '--sample-only', '--out', sl, quiet=True)
SC = pd.read_csv(sl)[['clip_id', 'img_name', 'scene_class', 'sky_frac']]
print('background behind the drone:', SC.scene_class.value_counts().to_dict())

def scene(t, conf, tag):
    return fit(t, conf, tag).merge(SC, on=['clip_id', 'img_name'], how='inner')

# how much of the ceiling is the background? big drones, 1920 model, val threshold
B = scene('v26_1920', TH['v26_1920'], 'val'); B = B[B.N >= 20]
print('\nrecall of big drones (N>=20) at 1920 by background:',
      B.groupby('scene_class').found.agg(['mean', 'size']).round(2).to_dict('index'))

SROWS, SKY = [], {}
for t, (k, _) in MODELS.items():
    for conf, tag in ((TH[t], 'val'), (0.25, 'c25')):
        D = scene(t, conf, tag); D = D[(D.scene_class == 'sky') & (D.N > 0)]
        cut = cutoff(D); D = D[D.N <= cut]
        if tag == 'val': SKY[t] = D
        try:
            v, lo, hi, ceil = n50_ci(D)
        except Exception as e:
            print(f'{t} {tag}: fit failed ({e})'); continue
        b = bins(D); below = float((D.N < v).mean())
        ok = below >= 0.10 and b['mean'].min() <= 0.3 and b['mean'].max() >= 0.7
        SROWS.append(dict(model=t, imgsz=k, threshold=tag, N50=round(v, 2), lo=round(lo, 2), hi=round(hi, 2),
                          ceiling=round(ceil, 3), LRDD_N50=LRDD[k], share_below_N50=round(below, 3),
                          bin_recall_min=round(b['mean'].min(), 2), bin_recall_max=round(b['mean'].max(), 2),
                          n=len(D), blocks=D.clip_id.nunique(), fit_N_max=cut, reliable=ok))
NS = pd.DataFrame(SROWS)
print('\nSKY-BACKGROUND DRONES ONLY')
print(NS.to_string(index=False)); NS.to_csv(f'{WORK}/n50_detfly020_sky.csv', index=False)
print('\nrecall by N bin, sky only, val thresholds (bins with >= 20 drones):')
print(pd.DataFrame({k: bins(SKY[t])['mean'].round(2) for t, (k, _) in MODELS.items()}).to_string())

# alpha on sky drones, paired block bootstrap as in cell 5
P = {t: n50(SKY[t]) for t in MODELS}
pt = [P[t][1] for t in MODELS]
blocks = sorted(set().union(*[set(SKY[t].clip_id) for t in MODELS]))
by = {t: dict(list(SKY[t].groupby('clip_id'))) for t in MODELS}
rng, bl, bh = np.random.default_rng(0), [], []
for _ in range(500):
    pick = rng.choice(blocks, len(blocks))
    v = []
    for t in MODELS:
        part = [by[t][c] for c in pick if c in by[t]]
        try: v.append(n50(pd.concat(part), P[t][0]['x'][:2], P[t][0]['lapse'])[1] if part else np.nan)
        except Exception: v.append(np.nan)
    bl.append(seg(v, LOW)); bh.append(seg(v, HIGH))
bl, bh = np.array(bl), np.array(bh)
rel = NS[NS.threshold == 'val'].set_index('imgsz').reliable
for name, idx, bb in (('320-960', LOW, bl), ('960-1920', HIGH, bh)):
    print(f'sky alpha {name}: {seg(pt, idx):.2f}  [{np.nanpercentile(bb, 2.5):.2f}, {np.nanpercentile(bb, 97.5):.2f}]'
          f'   all fits reliable: {bool(rel.reindex([K[i] for i in idx]).fillna(False).all())}')
d = bh - bl
print(f'difference (high - low): {np.nanmedian(d):+.2f} [{np.nanpercentile(d, 2.5):+.2f}, {np.nanpercentile(d, 97.5):+.2f}],'
      f' drop in {100 * np.nanmean(d < 0):.0f}% of resamples')
print('LRDDv3 for comparison: 0.86 [0.74, 1.24] and 0.45 [0.33, 0.59]; LRDDv3 sky-only N50 by model: 3.3 3.5 3.1 3.4 4.0 6.5')
for f in ['scene_labels_detfly.csv', 'n50_detfly020_sky.csv']:
    shutil.copy(f'{WORK}/{f}', OUT)
print('saved to', OUT, 'OK' if all(os.path.getsize(f'{OUT}/{f}') == os.path.getsize(f'{WORK}/{f}')
                                   for f in ['scene_labels_detfly.csv', 'n50_detfly020_sky.csv']) else '** FAILED')
