# Exploratory extension to the frozen LoCoMo study

This is a retrospective design recorded before executing this extension. The original diagnostic results and earlier audits were known. No new confirmatory family or dataset is claimed.

1. Reconstruct both local feature sets and the legacy mean-targeted assignment on all 1,536 valid queries. Check the primary count (757) and pooled Graph-P win (0.5238 rounded).
2. Keep the selected queries fixed within each dialogue. Over injective assignments satisfying the same edge calipers, compute sharp extrema of half-tie wins and paired differences (Dense, one-hop propagation, symmetric diffusion, PPR, receiver scaling, hybrid versus Graph-P). These are score-aware diagnostics. Mean targeting selects a reference, not an additional feasibility constraint. Also restrict each edge to be no farther than the chosen reference in joint distance. Report counts, pooled quantities and dialogue sensitivity.
3. Repeat without mean targeting at coordinate widths 0.50, 0.35, 0.25, 0.15 per prior design. Mark limited overlap below 30% retention or fewer than 15 pairs in any dialogue. Keep all settings. Report paired discrepancies and retention. Do not tune on a win rate.
4. Check whether the same methods differ in unfiltered utterance retrieval using all evidence turns, with expected reciprocal rank under uniform ties. This is a separate task from the first-evidence paired comparison.
5. Validate assignment bounds against exhaustive enumeration on small instances, compare reconstruction against stored results and save edge-level data without dialogue text for replay.
