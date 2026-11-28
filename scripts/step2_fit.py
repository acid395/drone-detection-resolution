#!/usr/bin/env python3
"""
STEP 2c -- match predictions to drones and fit the recall-vs-N curve.

Matching: a drone is found if some prediction's centre lands within
max(--min-px, --diag-frac * box diagonal) of it, in THAT model's own pixels.
IoU 0.5 is reported alongside, never as the primary rule: on a 4 px box a
one-pixel shift drops IoU below threshold and would manufacture a collapse at
small sizes.

Fit: a psychometric function with a lapse rate, so the ceiling is estimated
rather than assumed to be 1.

    p(N) = (1 - lapse) / (1 + exp(-beta * (log N - m)))

N50 exists when lapse < 0.5; N90 only when lapse < 0.1. When the fitted ceiling
sits below 0.9, N90 is reported as "not reached" instead of extrapolated.

Intervals resample whole CLIPS, never frames.

Usage:
  python3 step2_fit.py --sample /content/step2/sample.csv \
      --preds /content/step2/preds --out-dir /content/step2/results
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

EPS = 1e-9


# ------------------------------------------------------------------ the curve
def curve(logN, m, beta, lapse):
    return (1.0 - lapse) / (1.0 + np.exp(-np.clip(beta * (logN - m), -40, 40)))


def nll(theta, logN, y, w):
    m, beta, lapse = theta
    p = np.clip(curve(logN, m, beta, lapse), EPS, 1 - EPS)
    return -float(np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))))


def fit_curve(logN, y, w, x0=None, fix_lapse=None):
    """MLE for (midpoint, slope, lapse).

    fix_lapse pins the ceiling. A subset whose N never reaches the plateau
    cannot identify the lapse rate on its own -- it will trade a low ceiling
    against a steep slope and report nonsense. The lapse is a property of the
    data (occlusion, motion blur, label error), not of input resolution, so the
    pooled estimate is shared across per-size fits.
    """
    if len(logN) < 25 or len(np.unique(y)) < 2:
        return None
    lo, hi = float(logN.min()) - 5, float(logN.max()) + 5
    lb = (fix_lapse, fix_lapse) if fix_lapse is not None else (0.0, 0.49)
    bounds = [(lo, hi), (0.05, 50.0), lb]
    l0 = fix_lapse if fix_lapse is not None else 0.05
    starts = ([[x0[0], x0[1], l0]] if x0 is not None
              else [[np.percentile(logN, q), b, l0]
                    for q in (35, 55, 75) for b in (1.5, 4.0)])
    best = None
    for st in starts:
        st = [min(max(st[0], lo), hi), min(max(st[1], 0.05), 50.0),
              min(max(st[2], lb[0]), lb[1])]
        try:
            r = minimize(nll, st, args=(logN, y, w), method="L-BFGS-B",
                         bounds=bounds, options=dict(maxiter=300))
        except Exception:
            continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None
    return dict(m=float(best.x[0]), beta=float(best.x[1]), lapse=float(best.x[2]),
                x=[float(v) for v in best.x])


def threshold_at(p, f):
    """N where the fitted curve reaches level p, or nan if the ceiling is below it."""
    if f is None:
        return np.nan
    ceiling = 1.0 - f["lapse"]
    if ceiling <= p + 1e-6:
        return np.nan
    q = p / ceiling
    return float(np.exp(f["m"] + np.log(q / (1 - q)) / f["beta"]))


def boot_clips(df, stat, n=200, seed=0, span=None):
    """Resample whole clips. span=(lo, hi) discards replicates whose threshold
    falls far outside the observed N range -- a resample that happens to drop
    the large-N clips can put the midpoint at 1e20, which is an artefact of
    that replicate, not a tail of the sampling distribution."""
    rng = np.random.default_rng(seed)
    clips = df.clip_id.unique()
    by = {c: g for c, g in df.groupby("clip_id", sort=False)}
    keep_lo, keep_hi = (span[0] / 10.0, span[1] * 10.0) if span else (-np.inf, np.inf)
    vals, degenerate = [], 0
    for _ in range(n):
        pick = rng.choice(clips, size=len(clips), replace=True)
        v = stat(pd.concat([by[c] for c in pick], ignore_index=True))
        if v is None or not np.isfinite(v):
            continue
        if keep_lo <= v <= keep_hi:
            vals.append(v)
        else:
            degenerate += 1
    if len(vals) < n * 0.4:
        return (np.nan, np.nan)
    out = tuple(np.round(np.percentile(vals, [2.5, 97.5]), 2))
    if degenerate > n * 0.05:
        print(f"      ({degenerate}/{n} bootstrap replicates fell outside the "
              f"observed N range and were dropped)")
    return out


# ------------------------------------------------------------------ matching
def match(gt, pred, size, min_px, diag_frac, drone_cls=0):
    p = pred[pred.cls == drone_cls]
    by_img = {k: g for k, g in p.groupby(["clip_id", "img_name"], sort=False)}
    found, iou_found, conf = [], [], []

    for r in gt.itertuples():
        k = size / r.img_w
        ar = r.img_h / r.img_w
        g = by_img.get((r.clip_id, r.img_name))
        if g is None or len(g) == 0:
            found.append(False); iou_found.append(False); conf.append(0.0); continue

        gx, gy = r.cx_n * size, r.cy_n * size * ar
        px = g.cx_n.values * size
        py = g.cy_n.values * size * ar
        tol = max(min_px, diag_frac * np.hypot(r.box_w_px, r.box_h_px) * k)
        hit = np.hypot(px - gx, py - gy) <= tol
        found.append(bool(hit.any()))
        conf.append(float(g.conf.values[hit].max()) if hit.any() else 0.0)

        # secondary: IoU 0.5, for the sensitivity note
        gw, gh = r.box_w_px * k, r.box_h_px * k
        pw, ph = g.w_n.values * size, g.h_n.values * size * ar
        ix = np.maximum(0, np.minimum(gx + gw / 2, px + pw / 2)
                        - np.maximum(gx - gw / 2, px - pw / 2))
        iy = np.maximum(0, np.minimum(gy + gh / 2, py + ph / 2)
                        - np.maximum(gy - gh / 2, py - ph / 2))
        inter = ix * iy
        union = gw * gh + pw * ph - inter
        iou_found.append(bool((inter / np.maximum(union, EPS) >= 0.5).any()))

    out = gt.copy()
    out["size"] = size
    out["k"] = size / out.img_w
    out["N"] = out.box_geo_px * out.k
    out["found"] = found
    out["found_iou50"] = iou_found
    out["match_conf"] = conf
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--preds", required=True, help="dir of preds_<size>.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="provisional threshold; the real one comes from val")
    ap.add_argument("--min-px", type=float, default=2.0)
    ap.add_argument("--diag-frac", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--weight-clips", action="store_true",
                    help="weight each drone by 1/frames-in-its-clip")
    ap.add_argument("--max-n", type=float, default=0, metavar="PX",
                    help="fit only drones with N <= PX. A psychometric function "
                         "assumes recall rises to a plateau; a detector that is "
                         "scale-specialised FALLS again above its training range, "
                         "and fitting through that drags the ceiling down and "
                         "inflates N90. The binned table always shows all data.")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    gt = pd.read_csv(a.sample)
    gt = gt[gt.box_geo_px.notna()]

    files = sorted(glob.glob(os.path.join(a.preds, "preds_*.csv")),
                   key=lambda f: -int(os.path.basename(f)[6:-4]))
    if not files:
        sys.exit(f"no preds_*.csv in {a.preds}")

    parts = []
    for f in files:
        size = int(os.path.basename(f)[6:-4])
        p = pd.read_csv(f)
        p = p[p.conf >= a.conf]
        mm = match(gt, p, size, a.min_px, a.diag_frac)
        parts.append(mm)
        print(f"  {size:>5}px  conf>={a.conf}  recall {mm.found.mean():.3f}  "
              f"(IoU50 rule: {mm.found_iou50.mean():.3f})  median N {mm.N.median():.1f}px")
    D = pd.concat(parts, ignore_index=True)
    if a.weight_clips:
        n_per = D.groupby(["size", "clip_id"]).img_name.transform("size")
        D["w"] = 1.0 / n_per
    else:
        D["w"] = 1.0
    D.to_csv(os.path.join(a.out_dir, "matched.csv"), index=False)

    # --- model-free recall vs N ------------------------------------------
    print("\n=== recall by pixels on target (model-free) ===")
    edges = [0, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 26, 34, 45, 60, 1e9]
    D["N_bin"] = pd.cut(D.N, edges)
    piv = D.pivot_table(index="N_bin", columns="size", values="found",
                        aggfunc="mean", observed=True).round(3)
    cnt = D.pivot_table(index="N_bin", columns="size", values="found",
                        aggfunc="size", observed=True)
    print(piv.to_string())
    print("\ncounts:")
    print(cnt.to_string())
    piv.to_csv(os.path.join(a.out_dir, "recall_by_N.csv"))

    # --- is the curve monotonic? -----------------------------------------
    print("\n=== monotonicity check (psychometric fits assume a plateau) ===")
    warn = False
    for sz, g in D.groupby("size"):
        b = g.groupby("N_bin", observed=True).agg(r=("found", "mean"),
                                                  n=("found", "size"))
        b = b[b.n >= 20]
        if len(b) < 4:
            continue
        peak_i = int(np.argmax(b.r.values))
        tail = b.r.values[peak_i:]
        drop = float(b.r.values[peak_i] - tail.min())
        where = b.index[peak_i]
        print(f"  {int(sz):>5}px  peak recall {b.r.values[peak_i]:.3f} at {where}, "
              f"falls {drop:.3f} above it")
        if drop > 0.10:
            warn = True
    if warn and not a.max_n:
        print("  ** recall FALLS above the peak: the detector is scale-specialised")
        print("     beyond its training range. The ceiling and N90 below are biased.")
        print("     Re-run with --max-n set near the peak to fit the rising limb.")

    FIT = D if not a.max_n else D[D.N <= a.max_n]
    if a.max_n:
        print(f"\n  fitting on N <= {a.max_n} px: {len(FIT)} of {len(D)} drones")

    # --- the fit ----------------------------------------------------------
    print("\n" + "=" * 70)
    print("FIT A -- psychometric, with an estimated ceiling")
    print("=" * 70)

    def one(sub, x0=None, fix_lapse=None):
        s = sub[sub.N > 0]
        return fit_curve(np.log(s.N.values), s.found.values.astype(float),
                         s.w.values, x0=x0, fix_lapse=fix_lapse)

    pooled = one(FIT)
    if pooled is None:
        sys.exit("pooled fit failed -- too few matched drones")
    shared = pooled["lapse"]
    print(f"  pooled ceiling {1-shared:.3f}; per-size fits share it, because a size "
          f"whose\n  N never reaches the plateau cannot identify its own.\n")

    rows = []
    groups = [("pooled", FIT, None)] + [(f"{int(s)}px", g, shared)
                                       for s, g in FIT.groupby("size")]
    for name, sub, fl in groups:
        f = one(sub, fix_lapse=fl)
        if f is None:
            print(f"  {name}: fit failed"); continue
        n50, n90 = threshold_at(0.5, f), threshold_at(0.9, f)
        x0 = f["x"]
        span = (float(sub.N[sub.N > 0].min()), float(sub.N.max()))
        lo50, hi50 = boot_clips(
            sub, lambda d: threshold_at(0.5, one(d, x0, fl)), a.boot, 0, span)
        if np.isfinite(n90):
            lo90, hi90 = boot_clips(
                sub, lambda d: threshold_at(0.9, one(d, x0, fl)), a.boot, 1, span)
        else:
            lo90 = hi90 = np.nan
        rows.append(dict(group=name, n=len(sub),
                         ceiling=round(1 - f["lapse"], 3), slope=round(f["beta"], 2),
                         N50=round(n50, 2), N50_lo=lo50, N50_hi=hi50,
                         N90=(round(n90, 2) if np.isfinite(n90) else "not reached"),
                         N90_lo=lo90, N90_hi=hi90))
    A = pd.DataFrame(rows)
    print(A.to_string(index=False))
    A.to_csv(os.path.join(a.out_dir, "fitA.csv"), index=False)

    ceil_pooled = A.loc[A.group == "pooled", "ceiling"]
    print("\n  Johnson gives a human observer ~1.5-2 px for detection.")
    if len(ceil_pooled) and ceil_pooled.iloc[0] < 0.9:
        print(f"  Ceiling {ceil_pooled.iloc[0]:.3f} < 0.9: N90 does not exist for this")
        print("  detector. Report N50 and the ceiling, not an extrapolated N90.")

    # --- does the curve move with k? (preview of Fit B) -------------------
    if FIT["size"].nunique() > 1:
        print("\n" + "=" * 70)
        print("Does the curve move with resolution? (preview of Fit B)")
        print("=" * 70)
        lo, hi = FIT.N.quantile(.05), FIT.N.quantile(.95)
        ov = FIT[(FIT.N >= lo) & (FIT.N <= hi)]
        print(f"  overlap region N in [{lo:.1f}, {hi:.1f}] px, {len(ov)} drones")
        for s, g in ov.groupby("size"):
            f = one(g, fix_lapse=shared)
            if f:
                print(f"    {int(s):>5}px  N50 {threshold_at(0.5, f):6.2f}  "
                      f"ceiling {1-f['lapse']:.3f}  n {len(g)}")
        print("\n  N50 roughly equal across sizes -> pixel count explains detection.")
        print("  N50 rising as size falls -> something beyond pixel count (H2).")

    print(f"\nwrote results to {a.out_dir}/")


if __name__ == "__main__":
    main()
