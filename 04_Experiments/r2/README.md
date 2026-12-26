# R2 numerical audit

Use the root manifest before writing any result. Work in a fresh extraction from 04_Experiments with Python optimization disabled and the analysis environment in requirements-analysis.txt. Set PYTHONUTF8=1, PYTHONDONTWRITEBYTECODE=1 and OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. All R2 investigations are exploratory. PLAN.md records the initial plan after historical results were known. AFTER.md describes additional checks.

## Offline replay

```
python r2/replay.py
python ../03_Figures/plot.py
python ../03_Figures/neural_plot.py
python supplementary_scaleup/scripts/make_stage2_figures.py
```

Note that `neural_plot.py` renders Supplementary Figure S2 and the two-panel baseline of Figure 3; run `supplementary_scaleup/scripts/make_stage2_figures.py` afterward to render the final three-panel Figure 3 (`07_neural`) and Figure 7 (`09_qmsum_scale`).

Replay recalculates the new summaries, class extrema and 4,400 solver endpoints. It compares the objective values to the archive, checks primal witnesses independently and runs 64 toy extrema. Worker memory and solver times will change. Different optimal witnesses can have different class counts. In that case keep the records produced together. For a quick audit without reoptimizing use python r2/replay.py --stored. A solver time limit yields a status, feasible solution (the reference if needed) and certificate bound in witness.csv. The strict verification step then stops, so a partial solution cannot pass as an optimum. Use the supplied SciPy version for the bundled HiGHS interface.

## Reading the records in out/

- frame.csv retains every answerable question, target index, annotated indices, admissible degree and category. edges.csv has the full score gaps and One endpoint scores. Lowercase h is signed imbalance and uppercase H is a selection flag. Use case-sensitive readers. D is the *fixed* G design of new/pairs.csv and H the fixed mean-targeted assignment. The native G set differs. Cardinality is checked per dialogue. Edge IDs in witness.csv and class_witness.csv count from zero after the header, in the original file order.
- In bounds.csv and classes.csv G denotes Graph-P credit alone. Other goals are differences against Graph-P on the same assignment. The score is a sum and rate divides by the total number selected. Class zero denotes all rows. A class score uses its own maximizing or minimizing witness subject to global capacities, and its count can change. Category count extrema optimize counts directly. Never subtract or add bounds from different assignments. Composition includes local budget usage and membership. A mean near zero makes the relative change unstable. Use absAdd and absScaled as well.
- In ties.csv each D or H prefix is followed by the outcome for One and then Graph-P (L loss, T tie, W win). The three-letter fields give all nine cells. For sessions they refer to one and three NBFNet updates. session_ties.csv also checks both attention variants and the seed results. The turn migration study uses unified/results/turn.csv. Sec. 3 of the article uses W and allows reuse.
- Metrics use integrated tie blocks. The archived C1 comparisons retain their original randomized ranks. S1 uses dense entity linking, S2 lexical matching, S3 dual seeding. The text prefix indicates a caption-free rebuild. offS3 regenerates the dual seed without the timestamp. In E5 the Dense label means E5. In offS3 all Dense and BM25 scores omit time. Otherwise NoTime and BM0 remove it. A plus indicates equal standardized fusion and a tilde indicates rank fusion. Pooled entity shares give intrusion among 5 or 10 slots. The exclude pool drops seed entities only. Lists for the 446 distractors use a distinct denominator. The strata export is restricted to cells present in the historical JSON. See metrics.csv for new computations. contrasts.csv uses the first method minus the second, CR1 intervals and descriptive sign tests. There is no family-wide inferential claim for these post-hoc comparisons.
- s1.csv and interaction.csv cover synthetic contrasts, arm1.csv and strict.csv cover controlled edits, families.csv covers four overlapping historical test families. Prefix, spacing and hybrid summaries use book or dialogue clusters. Each hybrid entry in hybrid.json contains a semantic-only credit, 96 per-draw credits and one ensemble credit. The numeric feature arrays in topodata.json hold target, matched and random controls in that order. Topo training control 2 is random and 1 matched. Feature indices 0 to 4 are frequency, distance, degree, strength and path length. runtime.csv reports a separate profiling run.

## Optional private rebuild

Use a local data root with the original hierarchy from EXTENSIONS.md. It needs code/ivrc_r9/data/locomo10.json, the verified exp4_hetero_agent_audit/cache directory (both mention modes and MiniLM vectors), the frozen MiniLM weights in the location specified by the original loader and e5.npz at the root. Supply the Gutenberg and word-vector cache in code/ivrc_r9/data. Make an empty private scratch directory. Replace DATA, SCRATCH and WORDDATA (DATA/code/ivrc_r9/data) by actual paths. Do not publish the scratch directory. The following first four commands use the dialogue interpreter.

```
python r2/encode.py DATA SCRATCH
python r2/recover.py DATA SCRATCH
python r2/lists.py DATA SCRATCH S1 S2 textS1 textS2 E5 S3 offS3
python r2/profile_cost.py DATA
```

Then switch to the analysis environment.

```
python r2/topodata.py WORDDATA
python r2/weighted.py WORDDATA
python r2/hybrid.py WORDDATA
python r2/replay.py
```

The historical P draws stored in revision_work/NC_integrated/analysis/prefix_draws.json are verified by the hybrid script. No new training is needed. For other session artifacts see unified/README.md. Do not use the manuscript-generation code from earlier versions.
