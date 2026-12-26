# Figures Manifest (Neurocomputing Revision R2)

All figures are generated from packaged numerical outputs or deterministic graph/architecture definitions using the colorblind-safe Okabe-Ito palette with redundant line/marker/hatch encodings. Zero bitmap image-generation models were used.

## Main Manuscript Figures (`01_Manuscript/figures/`)

| Fig. | File stem | Type | Source / Tool | Packaged Data Inputs (relative to `04_Experiments/`) | Deliverables in `03_Figures/` |
|---|---|---|---|---|---|
| Fig. 1 | `01_reversal` | Experimental data (2x2) | `plot.py` (Matplotlib) | `new/designs.csv`, `new/radius.json`, `r2/out/ties.csv`, `r2/out/bounds.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 2 | `08_nbfnet_arch` | Model architecture schematic | `build_diagrams.py` + draw.io Desktop | Model equations in Section 3.1 / S9 | `.drawio`, `.drawio.svg`, `.pdf`, 300 DPI `.png` |
| Fig. 3 | `07_neural` | Experimental data (1x3) | `neural_plot.py` + `make_stage2_figures.py` | `unified/results/{designs,path_LC,path_LM}.csv`, `supplementary_scaleup/results/task2_longmemeval_m/{designs,path_LMM}.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 4 | `02_tree` | Theorem 2 witness + recurrence (1x2) | `plot.py` (Matplotlib); companion editable `.drawio` in `02_tree_schematic` | Theorem 2 analytic recurrence (`m = 1..5` even hops) | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 5 | `05_common` | Experimental data (1x2) | `plot.py` (Matplotlib) | `new/pairs.csv`, `revision_work/NC_integrated/analysis/results.json`, `balanced.json` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 6 | `06_transfer` | Experimental data (1x2) | `plot.py` (Matplotlib) | `new/lists.csv`, `new/long.json`, `new/long_extra.json` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 7 (Sec. 9.3) | `09_qmsum_scale` | Experimental data (A / B1–B2) | `make_stage2_figures.py` (Matplotlib) | `new/designs.csv`, `r2/out/edges.csv`, `supplementary_scaleup/results/task1_qmsum/{table6_fixed_designs,tie_decomposition}.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 8 | `03_bounds` | Experimental data (1x2) | `plot.py` (Matplotlib) | `new/perturb.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. 9 | `04_pool` | Experimental data (1x2) | `plot.py` (Matplotlib) | `revision_work/NC_integrated/analysis/coupling_grid.json` | `.pdf`, `.svg`, 300 DPI `.png` |

## Supplementary Figures (`02_Supplementary/figures/`) & Editable Companion

| Fig. | File stem | Type | Source / Tool | Packaged Data Inputs (relative to `04_Experiments/`) | Deliverables in `03_Figures/` |
|---|---|---|---|---|---|
| Fig. S1 | `S1_study_framework` | Two-track study overview | `build_diagrams.py` + draw.io Desktop | Manuscript structure (Sections 3–8) | `.drawio`, `.drawio.svg`, `.pdf`, 300 DPI `.png` |
| Fig. S2 | `S2_learned_mrr_seeds` | Experimental data (A1/A2/B) | `neural_plot.py` (Matplotlib) | `unified/results/mrr.csv`, `unified/results/networks.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Fig. S3 | `S3_negative_matching_mechanism` | Mechanism & tie stratification | `build_diagrams.py` + draw.io Desktop | Turn matching & `r2/out/ties.csv`, `bounds.csv` | `.drawio`, `.drawio.svg`, `.pdf`, 300 DPI `.png` |
| Fig. S4 | `S4_fairness_open_bounds` | Experimental data (1x2) | `plot.py` (Matplotlib) | `r2/out/metrics.csv`, `r2/out/classes.csv`, `r2/out/bounds.csv` | `.pdf`, `.svg`, 300 DPI `.png` |
| Companion | `02_tree_schematic` | Editable Theorem 2 tree diagram | `05_Reproducibility/drawio_tmp/02_tree_schematic/02_tree_schematic.yaml` + draw.io Desktop | Theorem 2 witness (`c`, `u_a`, `u_b`, `a`, `b`, `f`, even-hop gap) | `.drawio`, `.drawio.svg`, `.pdf`, 300 DPI `.png` |

## Replay Commands

From `04_Experiments/`:

```powershell
python -B ../03_Figures/plot.py
python -B ../03_Figures/neural_plot.py
python -B supplementary_scaleup/scripts/make_stage2_figures.py
```

Note: `neural_plot.py` generates Fig. S2 and the 2-panel baseline of Fig. 3, whereas `supplementary_scaleup/scripts/make_stage2_figures.py` (run afterward) generates the final 3-panel Fig. 3 (`07_neural`) and Fig. 7 (`09_qmsum_scale`).

The editable `.drawio` diagrams are regenerated via `python -B ../03_Figures/build_diagrams.py` (and `02_tree_schematic.yaml` via the draw.io CLI) and exported using draw.io Desktop.
