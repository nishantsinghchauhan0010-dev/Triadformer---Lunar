# Confirmation of the Silhouette comparison: rule fixed before any run of stage `v3` (21 December 2026)

Origin of the hypothesis: in the extended experiment (seeds 0-4) TriadFormer had the highest Silhouette Score of eight networks with albedo-normalized input.
That comparison was not among the criteria of `SUCCESS_RULE.md`. It is therefore tested again here on ten training seeds that were never used (5-14).

| Item | Fixed choice |
|---|---|
| Input | albedo-normalized; same 201 patches, same split, lambda 0.1 for every model |
| Networks | Unimodal 2D-CNN, early fusion, late fusion, capacity-matched fusion, TriadFormer, TriadFormer-R; same recipe for all, none tuned |
| Metric | Silhouette at K = 10, mean over 20 K-means initializations, as in all other tables |
| Primary test | TriadFormer minus Unimodal 2D-CNN AE, 300-epoch recipe, paired by seed: confirmed if the 95% t-interval (n = 10) lies above zero |
| Secondary | the same difference against each other network; Davies-Bouldin; the same comparisons with the 65-epoch recipe of the main experiment |
| Controls | TriadFormer with shuffled FeO, with shuffled DEM and FeO, and with constant context, both recipes |

A win with controls that score as high is reported as a property of the architecture and not as a benefit of fusion.
All runs are reported whatever they show. If the primary test fails, the paper says that the result did not replicate. No further configuration is tried.
