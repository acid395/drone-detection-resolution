# drone-detection-resolution

Code and paper source for a study of how YOLO26m input resolution affects
drone detection range on LRDDv3. We trained one model at each of 320, 480,
640, 960, 1280 and 1920 px and measured, for each, the pixels on target
(N50) and the range (R50) at which recall is 50%, along with latency on a T4.

## Layout

- `scripts/` - analysis. `make_results.py` builds every table and figure in
  the paper. `step2_fit.py` matches predictions to drones and
  fits the recall curve. `bend_checks6.py`
  runs the robustness checks.
- `detfly/` - zero-shot evaluation on Det-Fly (Colab notebooks).
- `trainsize/` - compares each model's N50 with the drone sizes in the
  training labels (Colab).
- `figs/` - generated figures and tables (CSV and LaTeX).
- `paper/` - LaTeX sections and bibliography.

## Running

Needs Python 3 with numpy, pandas, scipy, statsmodels and matplotlib.
Training and the Det-Fly runs were done in Google Colab.

The per-flight detection files from LRDDv3 are not included here. If you
have them, set `D_` (input folder) and `OUT` (output folder) at the top of
`scripts/make_results.py`, then run:

    python scripts/make_results.py

## Authors

Vincent Huang, Knut Peterson, David Han (Drexel University)
