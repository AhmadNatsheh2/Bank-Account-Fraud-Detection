# Hyperparameter selection and interpretation

This document explains the actual choices in Ahmad Natsheh's BAF experiment. The figures are the saved, executed notebook outputs, and the numbers are from the original Drive report. Academic supervisor: Dr. Emma Qumsiyeh.

## 1. How the parameters were selected

A **hyperparameter** is a setting chosen outside the model fitting process (e.g., regularization, tree depth or number of trees). A model parameter (e.g., an LR coefficient or a tree split learned from training) is estimated from data. The two are different.

The original experiment used **chronological training (months 0–5), validation (month 6) and test (month 7)**. Parameters were selected on validation average precision (AP). AP evaluates how well fraud cases are ranked without requiring one operating threshold and is especially useful for the 1.10%-fraud dataset. LR also had to satisfy recorded convergence and feasibility checks. The fraud-class F1 threshold was selected on validation; the test set was not used for tuning. The limited, pre-defined grids reflect the available CPU/RAM/time budget, not proof of universal optimality.
 
### Why these candidates rather than every possible number?

For the positive LR regularization values, the grid uses **multiplicative factors of ten** (a logarithmic search). Regularization effects can span orders of magnitude, so this tests very strong, moderate and very weak penalties with eight candidates per engine instead of spending computation on very closely spaced arbitrary numbers. Spark additionally includes zero as the explicit unregularized reference. The grid was fixed before the new trial results were inspected. A candidate such as Python C=0.16 is not mathematically forbidden: it lies between 0.1 and 1, but was **not tested**. We cannot claim it would necessarily perform worse. A follow-up could define a tighter search around 0.01 (e.g., 0.003, 0.02, 0.03, 0.05, and the originally tested candidates), using validation only and an independent future test if confirming an improved model. Those are proposed values, not results of this study.

For DT, depths 5–20 in steps of five provide shallow, intermediate and deeper structures; minimum leaf sizes 5, 20, 50 cover small, moderate and more constrained leaves. There are 12 combinations per engine, sufficient for a controlled coarse comparison within the study's compute budget. Depth 12 or leaf 32 could also be reasonable; they were not evaluated. For RF, 25, 50, and 100 provide a simple doubling sequence to compare increasing ensemble size and cost without exhaustively training many expensive forests. None of these ranges proves a global optimum.

### AP, Recall, Precision and F1 have different jobs

- **Recall = TP / (TP + FN):** the proportion of actual fraud cases detected. This is especially important because missed fraud is the target risk.
- **Precision = TP / (TP + FP):** the proportion of predicted fraud cases that actually are fraud; false alerts can consume investigation resources.
- **F1 = 2 × Precision × Recall / (Precision + Recall):** the harmonic mean of fraud precision and recall. It guards against selecting a system that detects many frauds by flagging nearly everything, or has high precision while missing most frauds. F1 is a more complete single operating-point measure than precision alone.
- **AP:** summarizes the precision-recall tradeoff across ranked scores/thresholds. It is the actual hyperparameter selection metric in this experiment. F1 is used to select the operating threshold on validation; Recall and Precision are then reported to interpret the tradeoff. The code did **not** optimize a combined AP/F1/Recall objective.

For example, Python C=0.1 obtained higher validation Recall (0.325517) and slightly higher F1 (0.236710) than C=0.01 (Recall 0.316552 and F1 0.235808), yet C=0.01 had higher AP (0.161916 vs 0.160700). That is why C=0.01 was selected under the pre-specified rule. Likewise, Spark regParam=0.000001 had slightly better validation Recall and F1 than 0.00001, but 0.00001 had the highest AP. If a higher recall target or higher F1 were selected instead of AP, the winning setting might be different; that would be a different selection protocol. A strong illustration is the Spark DT candidate depth=5, leaf=50: validation Recall=1.000, but Precision=0.013405 and F1=0.026456, approximately the fraud prevalence. Recall alone is therefore not a reliable sole hyperparameter objective in this experiment.


## 2. Logistic Regression (LR)

LR models the fraud log-odds as a linear combination of the features, and converts the result to a probability using the sigmoid. A regularization penalty discourages large coefficients and reduces sensitivity to noisy or correlated inputs.

### L2 (ridge regularization)

For coefficients **w**, L2 penalizes the squared magnitude of the coefficients. In schematic form:

`objective = mean weighted logistic loss + (lambda / 2) * sum(w_j^2)`

The penalty shrinks coefficients rather than explicitly forcing them to zero. L2 is appropriate here as a conventional, stable regularization choice for many encoded and correlated features (83 inputs) when the goal is classification rather than sparse feature selection. L1 and elastic-net alternatives were not compared, so we do not claim L2 is empirically superior to them.

- Python: `penalty='l2'`, `solver='lbfgs'`.
- Spark: `elasticNetParam=0.0` means pure L2, not no regularization; `regParam` controls its strength.
- Extra numerical scaling was fitted on original Training only: RobustScaler first, then LR-only StandardScaler(with_mean=False). The latter was retained as part of the convergence-oriented protocol; it changes the coordinate system of the penalty. Spark `standardization=False` avoids a second internal standardization and keeps both engines on the same supplied coordinates.

### Python C

`C` controls the inverse regularization strength. Smaller C gives stronger L2 shrinkage, reducing model flexibility; larger C gives weaker shrinkage. Excessively strong shrinkage may underfit; excessively weak shrinkage may harm generalization. In this study, the pre-defined orders-of-magnitude search spans strong to weak penalties:

| Candidate | Validation AP | Validation F1 | Validation Recall | Validation Precision |
|---:|---:|---:|---:|---:|
| 0.0001 | 0.131876 | 0.208422 | 0.237241 | 0.185845 |
| 0.001 | 0.158360 | 0.234677 | 0.293103 | 0.195672 |
| **0.01** | 0.161916 | 0.235808 | 0.316552 | 0.187884 |
| 0.1 | 0.160700 | 0.236710 | 0.325517 | 0.185973 |
| 1 | 0.160643 | 0.237091 | 0.294483 | 0.198420 |
| 10 | 0.160645 | 0.237091 | 0.294483 | 0.198420 |
| 100 | 0.160647 | 0.237091 | 0.294483 | 0.198420 |
| 1000 | 0.160647 | 0.237091 | 0.294483 | 0.198420 |

**Why C=0.01?** It had the highest recorded baseline validation AP in the grid. The procedure also checked feasibility of the selected regularization across the nine imbalance settings (one class-weighting setting, four SMOTE-NC settings, and four Hybrid settings; the baseline was evaluated separately). It balanced the high-shrinkage underfitting seen at smaller values with the plateau at weaker penalties. The value was selected using validation, not because it is the library default or because it achieved the best test score.

### Spark regParam

Spark exposes the regularization coefficient directly. Larger regParam means stronger regularization, while zero removes the penalty. Its numeric values must not be treated as the same parameter as Python C.

| Candidate | Validation AP | Validation F1 | Validation Recall | Validation Precision |
|---:|---:|---:|---:|---:|
| 1 | 0.102368 | 0.176078 | 0.200000 | 0.157267 |
| 0.1 | 0.106269 | 0.181358 | 0.173103 | 0.190440 |
| 0.01 | 0.136115 | 0.212522 | 0.204828 | 0.220818 |
| 0.001 | 0.159566 | 0.234828 | 0.265517 | 0.210498 |
| 0.0001 | 0.162786 | 0.237475 | 0.326897 | 0.186467 |
| **1e-05** | 0.163027 | 0.240676 | 0.333793 | 0.188180 |
| 1e-06 | 0.162931 | 0.241082 | 0.337931 | 0.187380 |
| 0 | 0.162848 | 0.240905 | 0.337931 | 0.187166 |

**Why 0.00001?** It obtained the best baseline validation AP among the tested Spark settings and passed the notebook's feasibility procedure. A tiny positive penalty performed slightly better than zero on this validation split. The small difference is not proof of significance.

### Solver, stopping controls and seed

| Control | Actual setting | Function / rationale |
|---|---|---|
| Solver | Python LBFGS | Quasi-Newton optimization for a smooth L2-regularized logistic loss; Spark uses its own optimizer implementation. |
| `max_iter` / `maxIter` | 1000 | Maximum optimization iterations. This is a convergence ceiling, not an instruction to run 1000 iterations and not early stopping on validation. |
| `tol` | 1e-4 | Numerical convergence tolerance. Smaller tolerance generally requires a tighter numerical solution and may increase cost. |
| `fitIntercept` | True | Learns a bias term rather than forcing the decision boundary through the origin. |
| `family` | binomial (Spark) | Binary fraud versus legitimate classification. |
| `seed` / `random_state` | 42 | Reproducibility; only one seed is evaluated, not a multiple-seed robustness study. |

Python convergence checks inspect warnings, finite coefficients and iterations below the cap. Spark uses iteration/objective-history diagnostics (a proxy, not an identical convergence flag). The common cap and scaling follow the historical convergence investigation; 1000 and 1e-4 were not themselves exhaustively optimized.

### Actual hyperparameter curves

These original figures show training and validation AP for LR regularization, DT depth/leaf size and RF tree count.

![Python LR, DT and RF hyperparameter curves](../figures/diagnostics/overfitting_python.png)

![Spark LR, DT and RF hyperparameter curves](../figures/diagnostics/overfitting_spark.png)

See [LR grid results](../results/drive_report/LR_grid_results.csv).

### Why the matched benchmark changes Python C

The original (optimized) comparison tunes each implementation independently. In the separately controlled comparison, effective L2 coefficients are matched instead of equating the numerical values of C and regParam. The original script uses:

`C_matched = 1 / (regParam * S)`

where S is the number of training rows for the unweighted objective, or the sum of sample weights for a weighted objective. The matched Python values therefore vary by strategy, while Spark regParam remains 0.00001:

| Strategy | Matched Python C |
|---|---:|
| Baseline | 0.12578790398 |
| Class weighting | 0.12578790398 |
| SMOTE-NC | 0.11553734687 |
| Hybrid | 0.02361510941 |

This matches the specified effective coefficient under the mean weighted objective. Different optimizers, stopping rules and numerical implementations remain. See [controlled benchmark code](../BAF_Controlled_Benchmark_Cell.py).

## 3. Decision Tree (DT)

A DT recursively partitions training examples by feature splits that reduce node impurity. Here both engines use the Gini criterion: `Gini = 1 - sum(p_class^2)`. A pure node has Gini 0. Gini is a standard, computationally practical criterion for classification trees; entropy was not separately tuned.

| Hyperparameter | Search or fixed setting | Function and rationale |
|---|---|---|
| `max_depth` / `maxDepth` | 5, 10, 15, 20 | Limits tree depth. Shallow trees may underfit; deeper trees can capture nonlinear interactions but overfit small leaves. |
| `min_samples_leaf` / `minInstancesPerNode` | 5, 20, 50 | Requires a minimum number of records in terminal/child nodes, discouraging tiny partitions and unstable rules. |
| `criterion` / `impurity` | Gini | Selects splits by impurity reduction; held constant for comparability. |
| Python `splitter` | best | Searches the best available split (within the implementation). |
| Spark `maxBins` | 32 | Limits the discretized split candidates; fixed for computational cost. Not the same split search as scikit-learn. |
| Seed | 42 | Reproducible estimator settings. |

There are 4 depths × 3 minimum leaf sizes = 12 candidates per engine.

| Engine | Selected depth | Minimum leaf | Validation AP | F1 | Recall | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Python | **10** | **50** | **0.101894** | 0.182885 | 0.257931 | 0.141667 |
| Spark | **15** | **5** | **0.091626** | 0.167960 | 0.253793 | 0.125512 |

**Why these values?** They achieved the highest recorded validation AP in their respective grids. For example, the Python depth-20/leaf-5 candidate scored just 0.045086, compared with 0.101894 for depth 10/leaf 50. This supports stronger constraints on the Python tree in the tested grid, not a general rule that all deeper trees overfit. Spark's best setting differs because its splitting/discretization and optimization implementation differs. In the matched experiment, Python adopts Spark's depth 15, leaf 5; this comparisons makes common numerical settings explicit, not identical trees.

![Actual Decision Tree grid-search curves](../figures/diagnostics/dt_grid_search_curve.png)

[Full Decision Tree grid search](../results/drive_report/DT_grid_results.csv).

## 4. Random Forest (RF)

RF aggregates many randomized decision trees, reducing the variance of one tree. Trees use bootstrap samples and a randomized subset of features at each split; these choices decorrelate trees and increase ensemble diversity.

| Setting | Actual choice or candidates | Role / reason |
|---|---|---|
| `n_estimators` / `numTrees` | 25, 50, 100 | Number of trees. Larger ensembles may improve stability and AP, but increase training/prediction cost. |
| Depth and minimum leaf | Inherit chosen DT setting in each engine | Reduces the search budget while retaining the tree-growth settings selected on validation; not a full joint RF search. |
| `max_features` / `featureSubsetStrategy` | sqrt | Uses a subset of input features for candidate splits, creating diversity. |
| `bootstrap` | True | Samples training observations with replacement for individual trees. |
| Spark `subsamplingRate` | 1.0 | Uses the full sampling fraction for tree sampling, with bootstrap enabled. |
| Gini, maxBins=32 for Spark, seed=42 | Held fixed | Common impurity, stable reproducibility context, bounded Spark split discretization. |

| Engine | Trees | Validation AP | F1 | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Python | 25 | 0.153148 | 0.233162 | 0.266207 | 0.207415 |
| Python | 50 | 0.156655 | 0.233577 | 0.253793 | 0.216343 |
| Python | **100** | **0.160028** | **0.239712** | 0.275172 | 0.212347 |
| Spark | 25 | 0.147986 | 0.230748 | 0.282069 | 0.195227 |
| Spark | 50 | 0.153247 | 0.228824 | 0.268276 | 0.199487 |
| Spark | **100** | **0.160886** | **0.233035** | 0.251034 | 0.217443 |

**Why 100 trees?** Among the three evaluated sizes, both engines had the highest validation AP with 100 trees. Spark 25 trees had higher Recall than Spark 100 trees on validation, but lower AP, F1 and Precision. This also took more time; the study did not test 200, 500, etc. and cannot assert 100 is the globally optimal count.

At 83 features, the original Python sqrt configuration used 9 candidate features while Spark used 10. The controlled benchmark sets Python's feature count to the observed Spark effective value (10), uses 100 trees, depth 15 and leaf 5. This reduces an implementation-dependent difference but does not force identical learned trees.

![Actual supplementary RF test AP](../figures/rf_supplementary/test_AP.png)

[Full Random Forest grid search](../results/drive_report/RF_grid_results.csv).

## 5. SMOTE-NC and class weights

SMOTE-NC creates synthetic minority records using numerical interpolation and categorical neighborhood selection. Standard SMOTE is not used on one-hot-encoded categories because interpolation could produce invalid fractional category indicators.

- `sampling_strategy` = 0.10 or 1.00: the target minority/majority ratio, not the fraction of all records that are synthetic. 0.10 tests partial rebalancing; 1.00 tests complete balance.
- `k_neighbors` = 5 or 10: controls the neighborhood for synthetic samples. 5 is a conventional default; 10 tests a broader neighborhood and possible smoothing/cost trade-offs.
- `random_state` = 42: deterministic generation where supported.
- The same generated dataset is shared by both engines. The selection rule uses mean validation AP across the four primary LR/DT model-engine combinations, not test performance and not RF.

| Ratio | K | Mean validation AP |
|---:|---:|---:|
| **0.10** | **5** | **0.105514** |
| 0.10 | 10 | 0.099652 |
| 1.00 | 5 | 0.095508 |
| 1.00 | 10 | 0.087320 |

**Why the 10% ratio and five neighbors?** This was the best validation AP of the four candidates. It adds 70,532 cases instead of over 778,000 at full balance, and retains a more realistic imbalance. The recorded selected synthetic dataset has zero exact overlaps with original and held-out feature patterns after correction. This checks exact equality only, not all near-duplicate leakage.

![Actual SMOTE-NC configuration comparison](../figures/diagnostics/smote_selection.png)

[SMOTE-NC configuration results](../results/drive_report/smote_selection.csv).

### Class weighting and Hybrid

Class-weight values were computed from original training counts as `w_c = N / (2 * N_c)`. This initially equalizes the total mass of the two classes. The original weights were legitimate **0.5051795922** and fraud **48.7663476874**. Fraud cases are penalized more heavily when misclassified. Hybrid retains these original weights after synthetic resampling, rather than recalculating them on the oversampled distribution. This was the actual research hypothesis; it also creates a much larger aggregate fraud weight mass.

For the selected 10% SMOTE candidate, the diagnostic measured original Hybrid fraud-weight mass **90.61%**; a separate balanced-mass alternative used 50%, and uniform mass 9.09%. Validation AP for the three was 0.130672, 0.124256, 0.121082 respectively. This supplementary analysis tests one aspect of the imbalance policy; it does not modify the final test models.

![Actual Hybrid versus SMOTE validation comparison](../figures/diagnostics/hybrid_delta_AP.png)

[Weight-mass diagnostics](../results/drive_report/weight_mass_comparison.csv).

## 6. Decision threshold and evaluation

The decision threshold converts predicted fraud probability to a class label. The notebook maximizes fraud-class F1 on validation (highest threshold as tie-break), then freezes that threshold for test. It is not an LR regularization parameter. With only about 1% fraud, using the fixed default 0.5 can be overly conservative, and accuracy alone is misleading.

The original Python LR thresholds for Baseline, CW, SMOTE-NC and Hybrid were 0.074066, 0.903089, 0.437270 and 0.991769. The different thresholds are a result of distinct score distributions after training with different imbalance treatments. They are not directly comparable probability calibration guarantees. ROC-AUC and AP evaluate ranking; Precision, Recall, F1 and confusion matrices describe an operating point.

![Original LR ROC and precision-recall curves](../figures/original/original_LR_ROC_PR.png)

## 7. Where in the notebook?

- **Section 2:** configuration grids, seed, thread count, solver cap, tolerance.
- **Sections 5–10:** chronological split, train-only preprocessing, IQR audit, class weights, SMOTE-NC, indicator repair and additional LR scaling.
- **Section 12:** convergence and fit controls.
- **Sections 14–15:** Python and Spark estimator implementations.
- **Section 19:** grid search and shared SMOTE-NC selection.
- **Sections 20–21A:** final selection, Hybrid and RF tree-count search.
- **Controlled benchmark script:** L2 coefficient matching, common depth/leaf and tree-feature settings.
- **Sections 22–24:** frozen-parameter test and post hoc reporting.

Relevant references are linked in the main README and notebook references section. The original code and recorded results are preserved; no models were retrained to prepare this documentation.
