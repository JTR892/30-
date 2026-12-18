# Online Resource 2 · Data behind the figures

**From Local Responses to Global Clusters: Limits of Spatial Gating in Self-Supervised Weld Radiograph Clustering**

December 19, 2026. All 42 tables are UTF-8 CSV files. See index.csv for the paths and exact row counts. Blank fields mean unavailable or inapplicable. Statistics retain the source precision. Repeated observations of an image, image pairs sharing an endpoint, fits sharing training images, and evaluations reusing a seed do not provide independent replicates. Tables document study reference categories, not certified weld acceptance.

## S1 · Formal evaluation and partition diagnostics

- **pairs** gives the integer components for each model. **paired** subtracts baseline (A) from spatial gating (B) at each seed and fit. **fit_shift** instead compares full minus common for a fixed encoder and for the model contrast. All 36 registered paired comparisons are present, including three identical-fit rows per scoring population at size 1,104. Fig. 3 plots those once per seed.
- **size** counts distinct training image contents. **common** uses the same 1,104 image identities for each encoder to estimate its own nine centers. **own** uses all images at that size. **defect_ari** scores the 959 named defects among the same 2,209 original assignments scored by **ari**. There is no refit after filtering.
- **same** = number of pairs with a common reference, **different** = pairs of unlike references, **kept** = same reference and same cluster, **split** = same reference but different clusters, **merged** = different references but same cluster. Rates are proportions. Convert a rate change to percentage points by multiplying by 100.
- **occupancy** gives the cluster sizes in descending order. **overlap** encodes each 9 by 9 table as 81 space-separated integers by row, common ranks first and full ranks second. The companion same_pairs field counts same-reference pairs within cells. **transitions** compares partitions. The minimum disagreement follows a maximum-overlap one-to-one match. The four transition counts sum to changed_pairs. Its denominator is all possible image pairs in the scored population.

## S2 · Training-side readouts and spatial controls

- **threefold** has three queries of 51, 71 and 70 images. **expanded** has 1,011 images from one recorded group. The 192 earlier queries become training anchors in the latter task. Eight centers were fitted to named training anchors, with no reference class given to the clustering algorithm. When available, the seven-type scores exclude porosity at scoring only.
- **readout** keeps the three paired seeds of spatial_ab (256 × 384, cosine assignment) separate from the 32 paired runs of detail_depth (128 × 192, Euclidean assignment). Columns no_gate, uniform and native denote A, U and B in Fig. 5. The full contrast equals the sum of the readout contrast B minus U and the backbone contrast U minus A. Each uses the corresponding original fitted centers.
- **geometry** compares the two directions from B4p (U) and B4 (B). Each row holds the starting centers fixed. The three counts short, missed_direction and crossed partition n queries. The fraction pair_rate uses the number of unordered within-fold pairs. The separately fitted native_pair_rate repeats across the two directions and must be counted once. Compute each rate within a fold, then average the folds equally within a run and the runs equally.
- Source filenames preserve the specific protocols for training budget, additional seeds, kernel size, gate learning, feature depth, placement and spatial readout. A/B/F in gate learning denote no gate, learned gate and a kernel held at initialization. For the angle rows in the look table, adjusted subtracts the other queries’ mean difference at matched positions. The unit is degrees. A confidence interval indexed by seed resamples paired training runs. One indexed by group resamples recorded query components within folds.

## S3 · Porosity, incomplete penetration and the supervised reference

- **pore** uses study, arm, scope and seed together. N, Z, M, G and R in oriented_gate are ungated, original, centered, gradient and orientation configurations. C in cross_stage_gate gives the two stages equal weight. L and R in readout_balance use 25% and 75% stage-3 contributions. R therefore has two different meanings. For each of cross, ip and pore divide hits by pairs within a seed. Only pairs in the same fold enter the numerator and denominator.
- **external** contains the selected frozen-reference checks. The three complete frozen_reference tables include all contrasts, scores and decision checks. In Fig. S1 only, P and U refer to ImageNet-supervised ResNet-18 with or without its input normalization. B1–B9 are the weld-trained models. The triplet order is whole field, selected area and rotated area. The 2,000 group resamples apply to three folds. The single group has no between-group interval.

## S4 · Windowing, loss and spatial controls

- The gray_fields subset for Fig. S2 is rc_train, boxes, absolute or ratio, for 气孔 and 未焊透. Counts are per image. Absolute is the magnitude of the local mean difference. Ratio divides this magnitude by the surrounding standard deviation. A window is based on the 1st and 99th percentiles before padding.
- F1 and F2 use the original loss without and with the gate. G1 and G2 use the same checkpoints on windowed images. F3 and F4 use decoupled learning without and with the gate. Suffix 0 selects a uniform readout and s the displaced readout. J is (G2−G1)−(F2−F1). I is (F4−F3)−(F2−F1).
- pair_rates reports eight-class query co-assignment for two reference types. The eleven directions rows define the testing family. p_joint is the larger one-sided paired win-test probability across the two scopes. p_holm adjusts the eleven joint probabilities. The three contextual contrasts are in contrasts only. Practical and combined decisions retain the registered criteria.

## S5 · Projection audit

- **query_counts** reports the eight study-reference counts by task. Column order after n is concavity, undercut, poor profile, incomplete penetration, lack of fusion, porosity, the local overlap label and crack. English terms are descriptive renderings of 内凹, 咬边, 成形不良, 未焊透, 未熔合, 气孔, 焊瘤 and 裂纹.
- **projection_audit** contains 4 tasks × 3 readouts × 4 settings. Each row summarizes all 32 pre-existing training runs. A4, B4p and B4 correspond to A, U and B. Each projection uses one task, one readout and one paired run. at_cap counts fits reaching 2,000 iterations. KL is an optimization diagnostic within a projection, not an index of defect separation.
- For each query, compare its five nearest other queries in the 512-dimensional and two-dimensional spaces. Sum the intersection sizes and divide by five times n. first_kept and first_total give the numerator and denominator for the first paired run. This geometric check uses no classes and differs from the anchor-based type agreement in Table 3. No point coordinates, image identifiers, proprietary images or individual reference records are included.
