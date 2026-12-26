# Graph Memory Depth Evaluation & Negative-Selection Diagnostics

Reproducible code, derived numeric records, optimization witnesses, and figure-generation scripts accompanying the manuscript:

> **When does propagation depth improve graph memory retrieval? Negative selection in fixed and learned retrievers**  
> Wei Wang and Ming Zhao  
> School of Computer Science and Engineering, Shenyang Jianzhu University, Shenyang 110168, China

## Repository Layout

- `03_Figures/` — Vector figure generation scripts (`plot.py`, `neural_plot.py`, `build_diagrams.py`), editable `.drawio` source diagrams, and rendered PDF/SVG/PNG figures. See `03_Figures/README.md`.
- `04_Experiments/unified/` — Trained session retriever pipeline (NBFNet, GATv2, GATv2+BM25), 45 task-specific `.safetensors` checkpoints, numeric `.npz` feature archives (`LC`, `LM`, `LT`), exact common-tilt envelope sweep, and output-perturbation bounds. See `04_Experiments/unified/README.md`.
- `04_Experiments/r2/` — Fixed-walk turn-level matching-bound MILP replay, one-hop tie stratification, minimum-edit reversal radius, timestamp/encoder ablations, and bipartite null diagnostics. See `04_Experiments/r2/README.md`.
- `04_Experiments/supplementary_scaleup/` — Large-scale external validation scripts (`task1_qmsum_eval.py`, `task2_lmm_features_infer_eval.py`, `make_stage2_figures.py`) and CSV/JSON outputs for QMSum (232 meetings, 1,576 queries) and zero-shot LongMemEval-M (470 queries).
- `SHA256_RELEASE.txt` — SHA-256 checksums covering the packaged computational supplement files.

## Tiered Offline Replay & Verification

Because upstream redistribution terms and derived feature sizes differ across benchmarks, verification operates at three levels (run from `04_Experiments/` with `PYTHONUTF8=1`, `PYTHONDONTWRITEBYTECODE=1`, and single-threaded BLAS `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`):

1. **Primary benchmarks — full offline solver, sweep, and figure replay** (no raw texts, book corpora, or pretrained encoder weights required):

```bash
# Trained session protocol (LC/LM/LT), common-tilt sweep, and Figure S2 / 2-panel Fig. 3 baseline
python -B unified/envelope.py
python -B unified/evaluate.py
python -B unified/robust.py
python -B unified/secondary.py
python -B ../03_Figures/neural_plot.py

# Fixed-walk turn-level MILP bounds, tie diagnostics, and Figures 1, 4--6, 8--9, S4
python -B r2/replay.py
python -B ../03_Figures/plot.py
```

2. **Large-scale external validations (QMSum and LongMemEval-M) — archived summary, edge/path, and publication figure replay**:

`04_Experiments/supplementary_scaleup/results/` archives the aggregate CSV/JSON summaries, QMSum MILP bound/edit-radius outputs, and LongMemEval-M edge/path tables (`edges_LMM*.csv`, `path_LMM*.csv`). Run `make_stage2_figures.py` **after** `neural_plot.py` to render the final 3-panel Figure 3 (`07_neural`) and Figure 7 (`09_qmsum_scale`):

```bash
python -B supplementary_scaleup/scripts/make_stage2_figures.py
```

3. **Source-level reconstruction** (re-solving QMSum MILPs from raw turns, encoding LongMemEval-M `.npz` features, or replaying individual checkpoints on `LMM`): requires downloading the upstream datasets and third-party pretrained encoder weights listed below under their respective licenses; see `04_Experiments/unified/README.md`, `04_Experiments/r2/README.md`, and `04_Experiments/README.md`.

## Upstream Datasets and Pretrained Models

To respect upstream redistribution terms and privacy boundaries, raw dialogue/book texts and third-party pretrained model weights are **not** included in this repository and must be obtained directly from their original providers:

- **LoCoMo** (`snap-research/locomo`): CC BY-NC 4.0
- **LongMemEval** (`xiaowu0162/longmemeval-cleaned`): MIT License
- **QMSum** (`Yale-LILY/QMSum`): MIT License
- **Project Gutenberg**: Public Domain
- **E5-small-v2** (`intfloat/e5-small-v2`): MIT License
- **all-MiniLM-L6-v2** (`sentence-transformers/all-MiniLM-L6-v2`): Apache-2.0 License

The included `.npz` and `.safetensors` files contain only numeric features, standardized scores, binary evidence masks, alphanumeric IDs, and weights trained from scratch on numeric session graphs.

## License

- Original code and plotting/analysis scripts: **MIT License** (see `LICENSE`, Part I).
- Derived numeric archives and trained checkpoints: **CC BY-NC 4.0** (see `LICENSE`, Part II).

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the authors used Gemini for coding assistance and language editing, and OpenAI Codex for manuscript translation and literature searches. The figures are reproducible from the numerical records or the stated plotting and graph construction methods. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication.
