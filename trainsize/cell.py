# TRAINING-SIZE CHECK: where does each model's N50 sit in the drone sizes it learned from?
# Runs on labels only (no GPU, ~5-10 min reading small files). Uses the val split as a stand-in until
# Knut shares the train labels; set SPLIT = 'train' and SRC to their folder then.
from google.colab import drive
drive.mount('/content/drive')
import os, numpy as np, pandas as pd
from PIL import Image
BASE  = '/content/drive/.shortcut-targets-by-id/1XQfDP0kFB_FDFbVRLV8lp5SCdj2u7KNP/iMAPLE'
SPLIT = 'val'
SRC   = f'{BASE}/LRDDv3-test/{SPLIT}'
OUT   = f'{BASE}/LRDDv3_audit/step2_backup/step9_trainsize'; os.makedirs(OUT, exist_ok=True)
N50 = {320: 5.57, 480: 6.18, 640: 5.95, 960: 6.65, 1280: 7.95, 1920: 9.78}   # val thresholds, Table 1

rows = []
for date in sorted(os.listdir(SRC)):
    for fl in sorted(os.listdir(f'{SRC}/{date}')):
        d = f'{SRC}/{date}/{fl}'
        ldir = next((f'{d}/{x}' for x in ('labels', 'final_labels') if os.path.isdir(f'{d}/{x}')), None)
        if ldir is None or not os.path.isdir(f'{d}/images'): continue
        imgs = sorted(os.listdir(f'{d}/images'))
        if not imgs: continue
        W, H = Image.open(f'{d}/images/{imgs[0]}').size          # one frame per flight for the size
        for f in os.listdir(ldir):
            if not f.endswith('.txt'): continue
            for l in open(f'{ldir}/{f}'):
                p = l.split()
                if len(p) >= 5 and p[0] == '0':                    # drones only
                    rows.append((f'{date}/{fl}', W, H, float(p[3]) * W, float(p[4]) * H))
        print(f'{date}/{fl}: {W}x{H}, {len(rows)} drones so far', flush=True)
L = pd.DataFrame(rows, columns=['flight', 'W', 'H', 'w_px', 'h_px'])
L['geo'] = np.sqrt(L.w_px * L.h_px)
L.to_csv(f'{OUT}/drone_sizes_{SPLIT}.csv', index=False)

print(f'\n{SPLIT}: {len(L)} drones in {L.flight.nunique()} flights; image sizes {L.groupby(["W","H"]).size().to_dict()}')
out = []
for k, n50 in N50.items():
    N = L.geo * k / L[['W', 'H']].max(axis=1)                        # pixels on target at model input
    out.append(dict(input=k, N50=n50, median_N=round(N.median(), 1), p10_N=round(N.quantile(.1), 1),
                    share_below_N50=round((N < n50).mean(), 3),
                    drones_N50_half_to_N50=int(((N >= n50 / 2) & (N < n50)).sum()),
                    drones_below_8px=int((N < 8).sum())))
R = pd.DataFrame(out); print(R.to_string(index=False)); R.to_csv(f'{OUT}/n50_vs_sizes_{SPLIT}.csv', index=False)
print('\nIf share_below_N50 shrinks steadily from 320 to 1920 while N50 rises, the high-resolution models saw few')
print('drones as small as their N50 in training: a plausible, data-driven cause of the bend (not a proof).')
print('Caveat: Ultralytics scale augmentation (default 0.5) shrinks and enlarges images during training, so the sizes')
print('the model actually saw are spread wider than these labels.')
