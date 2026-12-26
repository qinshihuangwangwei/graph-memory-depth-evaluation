# Computational supplement for fixed and trained retrieval

Start with [the R2 instructions](r2/README.md) for the revised analyses and clean numerical replay. See [the session study](unified/README.md) for the neural experiments, Table and Figure reproduction and data dictionary. The complete paper has nine figures. For Figures 1 and 4--6, 8--9 and earlier analyses see [the preceding experiments](EXTENSIONS.md). The original README follows. Its figure numbers, checksums and evaluation instructions apply to the original baseline only. Use SHA256_RELEASE.txt at the archive root to check this edition.

## Tiered replay scope (primary vs. large-scale external validations)

1. **Full offline solver, sweep, and figure replay (primary benchmarks):** All LoCoMo turn/session, LongMemEval-S (`LC`/`LM`/`LT`), synthetic, and Gutenberg tables, MILP matching bounds, common-tilt sweeps, and figures can be fully recomputed offline from the packaged derived records without raw texts or pretrained weights.
2. **Archived summary, edge, and figure replay (QMSum and LongMemEval-M):** `supplementary_scaleup/results/` provides the archived aggregate tables, QMSum MILP summaries, and `LMM` edge/path records needed to verify reported summaries and regenerate the final 3-panel Figure 3 (`07_neural`) and Figure 7 (`09_qmsum_scale`) via `python -B supplementary_scaleup/scripts/make_stage2_figures.py` (run after `../03_Figures/neural_plot.py`).
3. **Source-level reconstruction:** Re-solving QMSum MILPs from raw turns or encoding LongMemEval-M `.npz` features and replaying individual GATv2/NBFNet checkpoints on `LMM` requires obtaining the upstream datasets and pretrained encoder weights under their original licenses.

# Computational supplement

## Replay without text, model weights or network access

Unpack the archive, enter revision_work/NC_integrated/analysis and use Python 3.11 with NumPy and SciPy. We used NumPy 2.4.6 and SciPy 1.17.1. Matplotlib is needed only for the three figure commands. Run in an extracted working copy since these commands regenerate their respective outputs.

```
python replay.py
python balanced.py
python diagnostics.py
python verify.py
python hop_path.py
python check_extended.py
python figures.py
python integrated_figures.py
python coupling_figure.py
```

The raw-input modules are unnecessary for these steps. The figures are written to the sibling paper/figures directory. The numerical replay begins at the saved admissible edges for dialogue and the saved per-probe results for the narratives. This permits checking the reported comparisons independently of owner-specific storage paths. The first assignment protocol in protocol.md records an exploratory plan. The aggregate limits, uniform-negative controls, fixed-row length relaxation, hop-order checks and narrative sensitivity comparisons are subsequent exploratory analyses.

## Reading the files

* edges.json contains dialogue IDs and numeric records. The within-dialogue index q selects a question in the valid filtered order. js holds candidate turn indices, ref the anchor negative, cost the joint distance, z the target hop ranks, dz their differences, and gap the target-minus-negative score differences. rr, first and uniform are per-query metrics. No answer text is included.
* The primary suite is heterogeneous_operational. original_inspired drops length. The relaxed rows hold the primary questions fixed when length is removed. MB denotes the mean-targeted reference. Numeric keys denote distance minimization at each hop tolerance.
* G, One, Sym, PPR, Rec, Dense and Hybrid follow the paper. Every pooled vector in results.json gives the unrestricted minimum, minimum under per-row distance caps, reference, maximum under per-row caps, unrestricted maximum. The second and fourth entries are extra diagnostics. Per-row caps differ from the aggregate budgets in the paper. Results also include descriptive sensitivity outputs outside the main comparisons. No separate hypothesis-testing claims rely on them.
* distance.json, mean.json and balanced.json correspond to the distance budget, signed mean budget and both. Each entry includes optimizing negative indices for each dialogue. diagnostics.json records the partial order, full-list results, deletion checks and common narrative probes. verification.json includes the fixed-question length relaxation.
* books.json contains per-probe triples in minimum, nearest, maximum order. Each t is a zero-based retained stream position within one text and regime. No negative capacity is shared across prefixes. books.py rebuilds these records from the texts.
* verify.py compares the solvers to exhaustive enumeration, validates each saved constrained assignment and recalculates narrative aggregates. It will raise an exception if a check fails. Leave Python assertions enabled.

## Optional reconstruction from source inputs

The archive contains only the necessary code modules and a corpus manifest. The original data, annotated text, cached representations, and model files are excluded. The raw reconstruction additionally needs scikit-learn (1.9.1 in our runs). Use one thread for MKL, OpenBLAS and OpenMP. Source paths below are relative to the archive root.

1. For dialogue place the LoCoMo file from the [dataset repository](https://github.com/snap-research/locomo) at code/ivrc_r9/data/locomo10.json. The loader verifies its SHA-256 from config.py. Supply ner_primary.json and minilm_exp4_embeddings.npz in exp4_hetero_agent_audit/cache, or regenerate them with rebuild_cache.py in a clean working copy. The latter requires spaCy 3.8.18, en_core_web_sm 3.8.0, PyTorch CPU and safetensors. Place the [encoder files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) config.json, vocab.txt and model.safetensors with the hashes specified in config.py in ~/.cache/ivrc_minilm. The reference used cached representations. Re-encoding may differ numerically between hardware or library versions.
2. Run python collect.py from the analysis directory. It reconstructs edges.json. Rerun the replay sequence after any change. Run python linking.py to recompute both initialization checks. The exact matching solution can depend on tie behavior in the numerical libraries.
3. For narratives supply the 18 NLTK Gutenberg files in code/ivrc_r9/data/nltk_data/corpora/gutenberg and the 26 additional Gutenberg texts in code/ivrc_r9/data/gutenberg_extended. Use corpus_manifest.json for file IDs and SHA-256. The loader checks all 44 sources and the evaluation uses 12 of the 18 NLTK texts plus the 26 additional texts. Run python books.py, then diagnostics.py and verify.py. To regenerate the switch experiment from text, also supply the LoCoMo file and run python prefix_null.py with Numba, NumPy and SciPy installed. Use the saved probe order. The included numeric prefix_draws.json contains 96 gaps for each of the 2,264 retained comparisons. check_extended.py recomputes the table directly without Numba.

## Four experiments

The code tree contains the original retrieval and stream implementations. The analysis directory contains additional checks specific to this paper. The reference inputs are fixed. Any regeneration should be done on a separate copy.

* **Experiments 1 and 2**. Run python synthetic.py from the analysis directory under Python 3.13 with NumPy, SciPy and scikit-learn. Its default runs both synthetic studies and creates synthetic_rerun. The bundled code/outputs/confirm_results.json supplies the earlier 150-seed comparison. The reference files for the six synthetic analyses are under results/synthetic. Run python coupling_grid.py for the ten-condition replication in Tables 5 and 6, then python coupling_figure.py to draw Figure 5 and check the nine Holm-adjusted interaction tests. Run python bridge_distances.py for shortest-path distances and the shared-bridge control. Both files are included as saved JSON for direct numerical review. The baseline SVD at zero coupling is sensitive to the numerical environment. The reference uses single-thread numerical libraries.
* **Experiment 3**. The original summaries, cluster statistics and sweep are under Neurocomputing/results/exp3_g38. The probe records are also in the analysis directory. The text inputs described above are required to regenerate the underlying graphs. For the auxiliary neural word controls, run python code/ivrc_r9/build_minilm_cache_g38.py from the extracted root with pretrained weights available locally. This updates the local corpus manifest with the regenerated embedding checksum. The archive version skips only the historical overlap check when a prior word cache is absent. Then run python code/ivrc_r9/exp3_g38_audit.py. Keep the original manifest for comparison as the cache checksum may change.
* **Experiment 4**. The base numerical summaries are under exp4_hetero_agent_audit/results. The results_rev directory contains the revised per-draw null estimates and the conversation deletion checks used in the paper. Use those per-draw estimates in preference to early ensemble diagnostics. The original entry points, in order, are python -m exp4_hetero_agent_audit.run_exp4 and python -m exp4_hetero_agent_audit.run_stage1b_null_and_loco from the extracted root. These require the raw inputs and models and can take several minutes. The supplied JSON omits machine-specific paths. Run python selection.py from the analysis directory with the LoCoMo source to verify the category and covariate shifts for the retained questions.
* **Extended checks**. hop_path.py sweeps the global coefficient by updating individual edge credits. check_extended.py checks all threshold points and intervening intervals independently with integer arithmetic, checks the four deletion exceptions, recalculates the prefix table and verifies the seed aggregates. Seed totals are in linking.json. Rebuilding these totals or edges.json requires the raw inputs and precomputed representations.

The original module names and result keys reflect earlier analyses. Where code comments refer to matching blindness, the intended meaning is that the reference rule does not optimize downstream win credits. Evidence annotations define the targets, and walk ranks are used. The results files do not include question, answer or dialogue text.

The figures generated by the three figure commands are stages, structure, pairs, assignment seed_sensitivity and coupling. The other manuscript figures are supplied as finished vector files in the LaTeX source bundle. SHA256SUMS.txt covers the archive files before any regeneration.

