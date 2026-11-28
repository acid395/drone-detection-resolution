import json, os, sys, shutil, numpy as np, pandas as pd
from PIL import Image
T = '/home/claude/drone-res/detfly/t'
B = f'{T}/iMAPLE'; DF = f'{B}/Det-Fly/020'
for d in ['images', 'labels']: os.makedirs(f'{DF}/{d}', exist_ok=True)
os.makedirs(f'{B}/scripts', exist_ok=True); shutil.copy('/home/claude/drone-res/scripts/step2_fit.py', f'{B}/scripts')
open(f'{B}/scripts/step2_infer.py','w').write('')
os.makedirs(f'{B}/LRDDv3_audit/step2_backup/step7_ladder6', exist_ok=True)
TH = {'v26_320':0.09,'v26_480':0.254,'v26_640':0.177,'v26_960':0.373,'v26_1280':0.48,'v26_1920':0.417}
json.dump(TH, open(f'{B}/LRDDv3_audit/step2_backup/step7_ladder6/val_thresholds.json','w'))
rng = np.random.default_rng(1)
blank = Image.new('RGB', (3840, 2160)); 
n = 1500
frames = 200001 + np.sort(rng.choice(7000, n, replace=False))
for fr in frames:
    N1920 = np.exp(rng.normal(np.log(25), 0.6)); wpx = N1920*2*1.3; hpx = N1920*2/1.3
    open(f'{DF}/labels/0{fr}.txt','w').write(f'0 {rng.uniform(.1,.9):.6f} {rng.uniform(.1,.9):.6f} {wpx/3840:.6f} {hpx/2160:.6f}\n')
    blank.save(f'{DF}/images/0{fr}.jpg', quality=20)
nb = json.load(open('step8_detfly020.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
s1 = src[0].replace("from google.colab import drive\ndrive.mount('/content/drive', force_remount=False)\n",'').replace('!pip -q install -U "ultralytics>=8.4"','')
s1 = s1.replace("'/content/drive/.shortcut-targets-by-id/1XQfDP0kFB_FDFbVRLV8lp5SCdj2u7KNP/iMAPLE'", repr(B)).replace("'/content/step8'", repr(f'{T}/work')).replace("'/content/scripts'", repr(f'{T}/scripts'))
s1 = s1.replace("subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],", "subprocess.run(['echo', 'test'],")
s1 = s1.replace("SMALL, N_REST = 20, 800", "SMALL, N_REST = 20, 300")
g = {}
exec(s1, g); exec(src[1], g)
# fake predictions: detect with prob from logistic in log N around per-model N50 (bigger at high res)
s = pd.read_csv(f'{T}/work/sample/sample.csv')
TRUE = {320:6,480:6.5,640:7,960:8,1280:10,1920:13}
for t,(k,w) in g['MODELS'].items():
    out = f'{T}/work/preds_{t}'; os.makedirs(out, exist_ok=True)
    Nk = s.box_geo_px*k/3840
    p = 0.95/(1+np.exp(-3*(np.log(Nk)-np.log(TRUE[k]))))
    hit = rng.random(len(s)) < p
    rows = s[hit].assign(size=k, cls=0, conf=0.9, w_n=s.box_w_px/3840, h_n=s.box_h_px/2160)[['clip_id','img_name','size','cls','conf','cx_n','cy_n','w_n','h_n']]
    rows.to_csv(f'{out}/preds_{k}.csv', index=False); open(f'{out}/timings.csv','w').write('x\n')
exec(src[2], g); exec(src[3], g); exec(src[4], g); exec(src[5], g)

import random
s = pd.read_csv(f'{T}/work/sample/sample.csv')
r = np.random.default_rng(3)
cls = np.where(r.random(len(s)) < 0.5, 'sky', 'veg')
pd.DataFrame(dict(clip_id=s.clip_id, img_name=s.img_name, scene_class=cls, sky_frac=np.where(cls=='sky',0.95,0.1))).to_csv(f'{T}/work/scene_labels_detfly.csv', index=False)
shutil.copy('/home/claude/drone-res/scripts/step2_fit.py', f'{B}/scripts/scene_labels.py')
exec(open('/home/claude/drone-res/detfly/cell8.py').read(), g)
