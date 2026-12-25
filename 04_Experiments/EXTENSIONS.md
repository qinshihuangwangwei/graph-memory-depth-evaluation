# Replaying the revised study

Run in a working copy. The archive includes aggregate, query-level and edge-level records. The private review worksheets, source texts, unredacted annotations and pretrained encoder weights are excluded from this computational directory. Never redistribute cached embeddings containing strings. See the inherited README for the original experiments. Its original paper numbering and checksums describe the frozen baseline, archived separately. Figures 1 and 4 through 8 plus Supplementary Figure S4 use plot.py. See [the session study](unified/README.md) for Figure 3, Supplementary Figure S2, trained weights and unified evaluation. Figure 2, Supplementary Figures S1 and S3, and the Theorem 2 companion schematic use editable draw.io sources built by `03_Figures/build_diagrams.py` and the draw.io CLI.

## Quick verification

From 04_Experiments run `python check_release.py` in the Python 3.13.5 environment specified by requirements-analysis.txt. For complete endpoint replay run the original scripts under revision_work/NC_integrated/analysis in the Python 3.11.18 dialogue environment. Use replay.py, balanced.py, diagnostics.py, verify.py, hop_path.py and check_extended.py in that order. Install the CPU wheel for torch from the PyTorch CPU index. Disable Python optimization. Set MKL_NUM_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. The frozen encoder explicitly uses four CPU threads.

## Additional raw-input analyses

Use separate working copies for rebuilding the input cache and replaying the numerical archive. Acquire LoCoMo and the MiniLM and spaCy inputs as in the archived instructions, run rebuild_cache.py if needed and run collect.py first. The published comparison used existing primary NER and MiniLM caches. Working from new encodings can change edge ties.

Place config.json, vocab.txt and model.safetensors from [E5-small-v2](https://huggingface.co/intfloat/e5-small-v2/tree/ffb93f3bd4047442299a41ebb6fa998a38507c52) directly under 04_Experiments. Place [longmemeval_s_cleaned.json](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f) there as well. Both model and dataset cards list MIT. The scripts enforce SHA-256. Do not use the oracle or medium index.

Run from 04_Experiments with the dialogue interpreter, in order.

```
python encode_e5.py
python experiments.py
python perturb.py
python long_eval.py
python long_time.py
python audit_dates.py
python long_overlap.py
python uniform_extra.py
python radius.py
```

Next use the analysis interpreter for `python summarize.py` and `python verify_new.py`. Rebuilt records are created in the current directory so the archived new/ records are left intact. For an offline replay of the summaries alone, run summarize.py from within a working copy of new/. Regenerate the first six PDF and SVG figures with `python ../03_Figures/plot.py` from 04_Experiments. The plotter reads new/ and the archived analysis directory. To plot fresh results replace only the corresponding numerical files in a working copy of new/. Use the standard elsarticle-num BibTeX workflow and two or more final PDFLaTeX passes. Compile the stand-alone supplement twice.

## Data dictionary

* pairs.csv contains identifiers, designated target t, selected negative b, signed hop differences and credits. Rows with the same uid can represent different designs. OG is One minus Graph-P. GJ is Graph-P minus the sign proxy. A suffix 5 denotes E5. p0 to p4 and m0 to m4 are local z scores for the two sides. Witnesses store within-dialogue negative indices in increasing filtered question order. Sign +1 minimizes, −1 maximizes.
* designs.csv reports native, fixed-757, intersected native (subset) and newly assigned common-178 (refit) populations. J is a diagnostic column on the same assignments. Its coverage and balance are identical to those of the rows on which it is evaluated. Suffix lo/hi gives a CR1 interval. Suffix min/max gives attainable assignment endpoints. H5 is the E5-rebuilt assignment, with G5 and One5 giving its E5 credits and E5_bounds.csv the E5 bounds. The ordinary G columns always use MiniLM.
* profile.csv orders all 2,008 reference-eligible edges. radius.json uses zero-based indices into that file. expected.csv integrates independent uniform negatives. uniform_draws.csv gives the totals of 2,000 injections per scope and dialogue. lists.csv contains expected reciprocal ranks. types.csv is the external question-type breakdown. All time sensitivities are retained in long_extra.json.
* perturb.csv reports per-pair timing and separate peak traced memory, with no graph build time. perturb_summary.csv stratifies by graph, depth and swap. nearZero excludes small denominators only from individual ratios. inference.csv stores paired statistics and margin decisions. book_clusters.csv contains the supplementary table in machine-readable form.
* Run `python offline_tests.py` in 04_Experiments with the analysis environment to select the 120 historical tests executable without private inputs. It lists the seven external-input tests explicitly. To collect all 127, supply the original dialogue and Gutenberg files and minilm_vocab_cache.npz and minilm_vocab_cache_g38.npz under code/ivrc_r9/data, then run `python -m pytest -q` from code. The legacy word cache is an original project input. The historical invariance comparison also returns early unless both revision_2026-11-30 reference results exist. A passing test count alone does not verify these historical results. The 11 leakage tests run via `python -m pytest -q exp4_hetero_agent_audit/tests` in the dialogue environment with source assets supplied. Check the raw-data paths before running the original full pipeline. Its historical output names can overwrite earlier results in a working copy.

