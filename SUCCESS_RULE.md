# v2 experiment: rule fixed before any v2 result was seen (20 December 2026)

Design: every model gets the same recipe (300 epochs, AdamW, cosine decay from 1e-3, batch 8, no accumulation), data, split, and seeds 0-4.
One recipe only. No model is tuned separately, no run is dropped, and all results are reported whatever they show.

| Test | Pass condition |
|---|---|
| G1 training gate | validation MSE and reflectance SAM below the patch-mean oracle (0.0083, 0.0125), band scaling, per model and seed |
| T1 attention | TriadS minus LateMatchedS, paired by seed: 95% t-interval (n = 5) excludes zero, for R2 of the 1 um depth, R2 of the 2 um depth, and agreement between seeds (ARI) |
| T2 context | the same comparison of TriadS with the unimodal 2D-CNN AE; and correct against shuffled context |
| T3 interpretation | albedo scaling: reflectance explained by the units below 0.90, FeO explained not lower than with band scaling |

Silhouette, Davies-Bouldin, and Calinski-Harabasz are reported for all models but are not a success criterion: in the submitted results they were highest for
constant and shuffled context. PCA baselines (no training) are reported beside the networks.

Added to the supplied plan before the start: shuffled-context runs for TriadS and LateMatchedS, and the late-fusion and 3D-CNN baselines.

Addendum, after the results of the 145 runs were seen (17:20): 20 post hoc control runs (stage `v2post`) test whether the separability of the two-token
TriadFormer with albedo scaling depends on correct context. They are labelled post hoc wherever they are used.
