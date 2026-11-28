## Table 1. Results by input resolution (YOLO26m, 35 test flights)

|   Input (px) |   Val threshold | N50 (px)           |   Ceiling |   Drone mAP50 | 50% range (m)     |   GFLOPs |   Latency fp32 inf. (ms) |   Latency fp16 total (ms) |
|-------------:|----------------:|:-------------------|----------:|--------------:|:------------------|---------:|-------------------------:|--------------------------:|
|          320 |           0.09  | 5.57 [5.16, 8.36]  |      1    |         0.209 | 6.4 [2.0, 8.8]    |       19 |                     14   |                      17.1 |
|          480 |           0.254 | 6.18 [5.39, 8.23]  |      0.9  |         0.383 | 9.9 [5.7, 12.7]   |       42 |                     14.1 |                      18.2 |
|          640 |           0.177 | 5.95 [4.91, 7.77]  |      0.86 |         0.481 | 15.9 [12.1, 21.3] |       75 |                     13.7 |                      18.2 |
|          960 |           0.373 | 6.65 [5.62, 7.82]  |      0.95 |         0.623 | 25.9 [20.4, 35.8] |      169 |                     25.3 |                      20.9 |
|         1280 |           0.48  | 7.95 [6.57, 9.24]  |      0.99 |         0.688 | 29.7 [23.4, 42.1] |      303 |                     44.2 |                      26.5 |
|         1920 |           0.417 | 9.78 [8.27, 11.22] |      0.99 |         0.797 | 36.2 [30.3, 48.3] |      692 |                    104.5 |                      53.3 |

N50 and range at each model's val-tuned threshold, 95% flight-bootstrap CIs; range excludes DJI_0136.

## Table 2. The bend at 960 px

| Check                                                | alpha, 320-960    | alpha, 960-1920           | Drop in resamples   |
|:-----------------------------------------------------|:------------------|:--------------------------|:--------------------|
| Headline: paired bootstrap, power law per segment    | 0.86 [0.74, 1.24] | 0.45 [0.33, 0.59]         | 100%                |
| Fit B on each segment (step 7)                       | 0.92 [0.71, 1.22] | 0.51 [0.37, 0.69]         | -                   |
| Stricter matching: IoU >= 0.5                        | 0.85 [0.72, 1.17] | 0.49 [0.36, 0.66]         | 100%                |
| Fixed threshold 0.25                                 | 0.96 [0.85, 1.39] | 0.42 [0.32, 0.55]         | 100%                |
| Fit range one bin narrower (320 unchanged)           | 0.87 [0.74, 1.26] | 0.44 [0.33, 0.57]         | 100%                |
| Fit range one bin wider                              | 0.90 [0.72, 1.25] | 0.44 [0.34, 0.57]         | 100%                |
| No fit-range cutoff                                  | 0.95 [0.75, 1.30] | 0.42 [0.32, 0.55]         | 100%                |
| Leave one flight out (33 runs)                       | 0.81-0.90         | 0.42-0.47                 | 100% of runs        |
| 1920 model at epoch 20 / 30 / 40 / best (49)         | -                 | 0.57 / 0.56 / 0.50 / 0.45 | -                   |
| Measured R50 in place of N50 (32 flights with range) | 1.30 [0.89, 2.31] | 0.48 [0.33, 0.66]         | 100%                |

Difference (high - low) -0.41 [-0.82, -0.23], drop in 100.0% of 1000 paired resamples. Single alpha over all six: 0.70 [0.61, 0.96]. All rows use the six models; checks use 500 paired flight resamples. Narrower fit range leaves 320 at its own cutoff: one bin lower (6 px) puts its 50% point outside the fitted data. Leave-one-out runs over the 33 flights with drones in every model's fit range. Checkpoint rows swap in the 1920 checkpoint's N50 (point estimates). Last row: exponent of the measured 50% range, R50 ~ k^e, 1000 paired resamples; R50 gain from 960 to 1920 px is 1.40x [1.26, 1.57].

## Table 3. Background behind the drone

| Background   | Share of drones   |   N50 @320 |   N50 @480 |   N50 @640 |   N50 @960 |   N50 @1280 |   N50 @1920 | Within-flight N50 vs buildings   |
|:-------------|:------------------|-----------:|-----------:|-----------:|-----------:|------------:|------------:|:---------------------------------|
| Buildings    | 42%               |       10.2 |        8.7 |        7.5 |        7.7 |         8.4 |         9.8 | 1 (reference)                    |
| Vegetation   | 28%               |        5.6 |        5.7 |        6   |        7   |         8.8 |        10.7 | 0.81 [0.66, 1.00]                |
| Water        | 13%               |        6.4 |        4.8 |        3.3 |        4.6 |         5.6 |         7.3 | 0.76 [0.51, 1.13]                |
| Sky          | 10%               |        3.3 |        3.5 |        3.1 |        3.4 |         4   |         6.5 | 0.32 [0.25, 0.43]                |

N50 per background at each model's val threshold (rising limb, ceiling shared with the model's pooled fit). Last column: within-flight effect from a logistic model with flight fixed effects, cluster-robust 95% CI.

## Table 4. Controls

| Control                                                  | Result                                                                |
|:---------------------------------------------------------|:----------------------------------------------------------------------|
| Architecture at 960: YOLO11m vs YOLO26m (threshold 0.25) | N50 6.32 vs 6.33 px; difference +0.01 [-0.23, +0.15]; same latency    |
| Training seed at 960: seed 0 vs seed 1 (threshold 0.25)  | N50 6.33 vs 6.20 px (2%); drone mAP50 0.6232 vs 0.6237                |
| 1920 checkpoints: epoch 20 / 30 / 40 / best (49)         | N50 9.01 / 9.10 / 9.47 / 9.78 px (val threshold): rises with training |
| First 1280 run (diverged after epoch 14) vs clean rerun  | Drone mAP50 0.691 vs 0.688; rerun used in all results                 |



## Table 5a. Det-Fly zero-shot: recall of large drones by background

| Background   | Recall, large drones at 1920   |   Drones |
|:-------------|:-------------------------------|---------:|
| Sky          | 0.95 [0.92, 0.97]              |     1070 |
| Ground       | 0.49 [0.34, 0.63]              |      373 |
| Water        | 0.42 [0.18, 0.75]              |      137 |
| Vegetation   | 0.15 [0.09, 0.22]              |      955 |
| Buildings    | 0.03 [0.01, 0.05]              |      356 |

Folders 010 and 020, LRDDv3 val thresholds, no retraining; large = at least 20 px at 1920 input; 95% CIs from 200-frame block bootstrap. Background from SegFormer (ADE20K), as for LRDDv3.

## Table 5b. N50 on sky-background drones, Det-Fly vs LRDDv3

|   Input | Det-Fly sky N50 (px)   | LRDDv3 sky N50 (px)   |
|--------:|:-----------------------|:----------------------|
|     320 | 3.32 [3.11, 3.56]      | 3.35 [2.80, 3.92]     |
|     480 | 4.63 [4.05, 5.36]      | 3.58 [3.24, 3.97]     |
|     640 | 5.69 [4.37, 7.20]      | 3.21 [2.89, 3.81]     |

Sky drones only. 960 and above are not reported: fewer than 10% of Det-Fly sky drones lie below their N50, so those fits are not constrained.

