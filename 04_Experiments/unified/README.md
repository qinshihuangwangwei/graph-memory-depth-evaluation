# Session graph retrieval and supported matching

Use a fresh working copy of the archive. Run all commands below from 04_Experiments. The delivered records are a snapshot. Regeneration overwrites the corresponding working-copy outputs. Disable Python optimization and set PYTHONDONTWRITEBYTECODE=1, PYTHONUTF8=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1 and OMP_NUM_THREADS=1. No API, text download or LLM is needed for numerical replay or refitting the session models.

## 1. Recompute the paper tables, Figure 3, and Supplementary Figure S2

Use Python 3.13.5 with requirements-analysis.txt. Keep the supplied turn.csv for the optional transfer comparison.

```
python unified/envelope.py
python unified/evaluate.py
python unified/robust.py
python unified/secondary.py
python ../03_Figures/neural_plot.py
python supplementary_scaleup/scripts/make_stage2_figures.py
```

The first command uses 160 exhaustive small-instance checks. The next computes eligibility, assignments, the rational sweep, uniform comparisons, and complete-list statistics. The third independently intersects half-lines to verify the sweep and calculates perturbation bounds. The fourth recomputes architectural controls and reads the separate turn transfer. `neural_plot.py` renders Supplementary Figure S2 and the two-panel Figure 3 baseline, and `supplementary_scaleup/scripts/make_stage2_figures.py` renders the final three-panel Figure 3 (`07_neural`) and Figure 7 (`09_qmsum_scale`) from archived `task1_qmsum` and `task2_longmemeval_m` outputs (`LMM.npz` is omitted from the supplement due to upstream-derived feature size and can be rebuilt with the Stage 2 preparation scripts). Use check_release.py and ../03_Figures/plot.py for the preceding turn, external and mechanism analyses. See EXTENSIONS.md for those experiments.

## 2. Inference replay or refitting

Use CPU Python 3.11.18 with the versions in requirements-dialogue.txt. For this numerical step only NumPy, SciPy, safetensors and PyTorch are needed. Install the pinned CPU PyTorch wheel from the CPU wheel index. Check the supplied checkpoints first.

```
python unified/train.py --predict
python unified/attention.py --predict --cpu
```

To retrain, omit --predict, first for train.py, then attention.py. The primary fits use a single CPU thread. The published attention run used the CUDA environment below. Use --cpu to fit attention on CPU when CUDA is unavailable. The training scripts write splits, losses, selected checkpoints and standardized scores. Run step 1 again in the analysis environment. Fits may differ on another device or software build. Do not mix refitted checkpoints with previously computed turn transfer scores when interpreting new results.

## 3. Optional private text reconstruction

Use a separate copy. See EXTENSIONS.md and the archived README for source locations. Supply the verified LoCoMo file at code/ivrc_r9/data/locomo10.json and the cleaned LongMemEval-S file longmemeval_s_cleaned.json, config.json, vocab.txt and model.safetensors for E5-small-v2 in 04_Experiments. Do not replace the archived E5 passage cache with session vectors.

1. Run python unified/prepare.py with the dialogue interpreter. It audits inputs, overlap, and evidence mapping. It creates private neural_inputs.json.
2. Run python unified/encode.py with the CUDA environment or dialogue CPU interpreter. It creates private neural_e5.npy. A shared tokenizer is used by both reference paths. This is a numerical check on a subset.
3. Run python unified/features.py in the dialogue environment. Then retrain both models as in step 2 above.
4. To refresh turn transfer, first rebuild e5.npz with python encode_e5.py as in EXTENSIONS.md. With new/pairs.csv in place run python unified/turn.py in the dialogue environment. Its columns g1 and g2 refer to the first and second readouts, at depths one and three respectively.
5. Recompute the analyses in step 1. Do not redistribute working copies with private caches or upstream models.

## Records and interpretation

- LC denotes held-out LoCoMo, LM denotes LongMemEval-S, LT its date-restricted sensitivity subset with all evidence available. Files in data/ named LC, LM or LT store numeric inputs and index identifiers. Inspect them with numpy.load(..., allow_pickle=False). Fields include the true length n, evidence mask y, query projection, cosine scores, BM25 and directed neighbors. Padded nodes are excluded. No message or question text is included.
- pred_* contains seed by fold by question by readout by node scores. Its five readouts are boundary, one, three, one deleted and three deleted. LoCoMo test predictions occupy one held-out slot per question. attention_* and hybrid_* average eligible folds within seed and omit the boundary. The ensemble averages standardized scores before applying pair credits. Each model has 15 selected checkpoints. Seeds in filenames are base seeds. Add 1000 times the fold index for training.
- results/designs.csv gives primary W, alternate L/B/N, intersection and last-target refits. D and H denote distance and balance. The sign is one minus three. Strict reversal requires a negative product. results/edges_* contains zero-based endpoints, costs and imbalances scaled by one million, score gaps and assignment indicators. path_* includes vertex ties. See robustness.csv for fixed-rule output-box bounds, loco.csv for dialogue omissions and uniform.csv for integrated alternative negatives.
- full.csv, mrr.csv, networks.csv, network_rr.csv and group_MRR.csv cover complete lists, architectural comparisons, signed credits and group summaries. turn.csv retains both legacy assignments and the transferred model gaps. A change in the sign of a list metric is a different comparison from switching pair selectors.
- PLAN.md and ROBUSTNESS.md describe local exploratory decisions. POSTHOC.md documents later checks. The authors knew the legacy results. There was no prospective registration. Unlabeled sessions may be relevant. Neither histories nor overlapping training folds are independent replicates.

