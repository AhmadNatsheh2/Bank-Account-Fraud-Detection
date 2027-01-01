# Recorded results, literature comparison and curve interpretation

This companion to the [project README](../README.md) uses the actual saved [optimized results](../results/drive_report/original_complete_results.csv) and [matched results](../results/drive_report/matched_complete_results.csv), along with the studies cited in the research. The charts are the original notebook outputs. All project metrics below refer to fraud (positive class) on the held-out test month unless explicitly stated. Values are rounded directly from recorded CSVs.

## 1. Final results — optimized benchmark

All six optimized model/engine pairs have their highest AP and fraud F1 under baseline training. This table reports their complete metrics at their individual validation-selected F1 thresholds; it does not merge separate winning configurations.

| Engine | Model | Strategy | Precision | Recall | F1 | AP | ROC-AUC | PR-AUC (trapezoidal) | FPR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Python | LR | Baseline | 0.2471 | 0.2836 | 0.2641 | 0.1915 | 0.8891 | 0.1911 | 1.29% |
| Python | DT | Baseline | 0.1892 | 0.2745 | 0.2240 | 0.1301 | 0.8328 | 0.1313 | 1.76% |
| Spark | LR | Baseline | 0.2412 | 0.2934 | 0.2648 | 0.1923 | 0.8895 | 0.1920 | 1.38% |
| Spark | DT | Baseline | 0.1635 | 0.2745 | 0.2050 | 0.1208 | 0.8248 | 0.1243 | 2.10% |
| Python | RF | Baseline | 0.2551 | 0.2829 | 0.2683 | 0.1951 | 0.8827 | 0.1947 | 1.24% |
| Spark | RF | Baseline | 0.2638 | 0.2815 | 0.2724 | 0.1934 | 0.8797 | 0.1930 | 1.18% |

The overall optimized winner for recall and ROC-AUC is Spark LR baseline; Spark RF baseline has the highest F1; Python RF baseline has the highest AP. The highest optimized precision is Python LR CW (0.2814), with lower recall (0.2367). See the complete CSV for all 24 final configurations.

## 2. Matched benchmark

| Engine | Model | Strategy | Precision | Recall | F1 | AP | ROC-AUC | PR-AUC (trapezoidal) | FPR |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Python | LR | Baseline | 0.2400 | 0.2892 | 0.2623 | 0.1896 | 0.8884 | 0.1892 | 1.37% |
| Spark | LR | Baseline | 0.2412 | 0.2934 | 0.2648 | 0.1923 | 0.8895 | 0.1920 | 1.38% |
| Python | DT | Baseline | 0.0995 | 0.2731 | 0.1458 | 0.0687 | 0.6722 | 0.0728 | 3.70% |
| Spark | DT | Baseline | 0.1635 | 0.2745 | 0.2050 | 0.1208 | 0.8248 | 0.1243 | 2.10% |
| Python | RF | Baseline | 0.2271 | 0.3340 | 0.2704 | 0.1922 | 0.8756 | 0.1918 | 1.70% |
| Spark | RF | Baseline | 0.2638 | 0.2815 | 0.2724 | 0.1934 | 0.8797 | 0.1930 | 1.18% |

The matched benchmark aligns comparable Python parameters to chosen Spark settings, without rerunning Spark. Implementation differences remain. Python RF baseline detects 477 fraud cases versus 404 in the optimized Python RF baseline. This means 73 additional detections, alongside 443 additional false positives (1,623 versus 1,180). It increases recall, but does not win every metric: AP falls from 0.1951 to 0.1922 and precision falls from 0.2551 to 0.2271.

## 3. Comparison against prior research

| Prior study/model | Ours (optimized unless stated) | Recall: prior → ours | Precision: prior → ours | F1: prior → ours | AP: prior → ours | Observed comparison |
|---|---|---:|---:|---:|---:|---|
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — LR | Spark LR baseline | 0.01 → 0.2934 | 0.46 → 0.2412 | 0.01 → 0.2648 | — → 0.1923 | Higher recall and F1; lower precision. |
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — RF (weighted) | Python RF baseline | 0.06 → 0.2829 | 0.24 → 0.2551 | 0.10 → 0.2683 | — → 0.1951 | Higher recall, F1 and precision; different training strategy. |
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — RF (weighted) | Python RF CW | 0.06 → 0.2612 | 0.24 → 0.2161 | 0.10 → 0.2365 | — → 0.1685 | Higher recall and F1 with CW; lower precision. |
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — GRU | Spark RF baseline | 0.78 → 0.2815 | 0.05 → 0.2638 | 0.09 → 0.2724 | — → 0.1934 | Higher precision and F1; GRU detects more fraud; different architecture. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — LR original | Spark LR baseline | 0.459 → 0.2934 | 0.160 → 0.2412 | 0.237 → 0.2648 | 0.187 → 0.1923 | Higher AP, precision and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — RF original | Python RF baseline | 0.541 → 0.2829 | 0.117 → 0.2551 | 0.192 → 0.2683 | 0.180 → 0.1951 | Higher AP, precision and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — LR class weight | Spark LR CW | 0.450 → 0.2395 | — → 0.2734 | 0.241 → 0.2553 | 0.184 → 0.1900 | Higher AP and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — RF class weight | Python RF CW | 0.373 → 0.2612 | — → 0.2161 | 0.216 → 0.2365 | 0.130 → 0.1685 | Higher AP and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — LR SMOTENC | Python LR SMOTE-NC | 0.400 → 0.2486 | — → 0.2014 | 0.215 → 0.2225 | 0.145 → 0.1473 | Higher AP and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — RF SMOTENC | Python RF SMOTE-NC | 0.464 → 0.2696 | — → 0.2048 | 0.210 → 0.2328 | 0.154 → 0.1521 | Higher F1; lower AP and recall. |
| [Bhuiyan et al. (2026)](https://www.mdpi.com/2674-1032/5/3/77) — LR weighted | Spark LR CW | 0.784225 → 0.2395 | 0.043081 → 0.2734 | 0.081675 → 0.2553 | — → 0.1900 | Higher precision and F1; substantially lower recall. |
| [Bhuiyan et al. (2026)](https://www.mdpi.com/2674-1032/5/3/77) — RF | Python RF baseline | 0.000907 → 0.2829 | 0.400000 → 0.2551 | 0.001809 → 0.2683 | — → 0.1951 | Higher recall and F1; lower precision. |
| [Alhashmi et al. (2023)](https://doi.org/10.48084/etasr.6401) — LR | Spark LR baseline | 0.70 → 0.2934 | 0.65 → 0.2412 | 0.68 → 0.2648 | — → 0.1923 | Lower reported precision, recall and F1. |
| [Alhashmi et al. (2023)](https://doi.org/10.48084/etasr.6401) — RF | Python RF baseline | 0.80 → 0.2829 | 0.75 → 0.2551 | 0.77 → 0.2683 | — → 0.1951 | Lower reported precision, recall and F1. |
| [Martins et al. (2024 preprint)](https://arxiv.org/abs/2408.12989) — CART @ 1% FPR | Python DT baseline (FPR 1.76%) | 0.160 → 0.2745 | — → 0.1892 | — → 0.2240 | — → 0.1301 | Higher observed recall, but at higher FPR; no equal-FPR superiority claim. |
| [Martins et al. (2024 preprint)](https://arxiv.org/abs/2408.12989) — CART + RIFF @ 1% FPR | Python DT baseline (FPR 1.76%) | 0.184 → 0.2745 | — → 0.1892 | — → 0.2240 | — → 0.1301 | Higher observed recall, but at higher FPR; no equal-FPR superiority claim. |

**Comparison conditions:** These are published point estimates (or means) against this project's recorded test metrics, not new replications. They are descriptive cross-study comparisons; datasets, splits, seeds, preprocessing, training objectives and threshold selection may differ. A dash indicates a metric not established on a comparable basis for that row. No unreported precision or F1 values are inferred from rounded metrics. CW = class weighting. Every “ours” row refers to one specific model and strategy; the metrics are not mixed across winners.

- Sun et al., Table 3 reports fraud-class scores. Their stratified split, development set and optimization differ; their RF used class weights. The GRU is a different architecture, not a direct controlled LR/RF comparison. Our RF achieved higher F1 even though GRU recall was much higher.
- Qiu & Yang, Tables 4–5, use five seeds and validation thresholds selected for maximum recall under a 5% validation FPR limit. Our thresholds maximize fraud F1. Their baseline test FPRs are 3.6% (LR) and 6.1% (RF); ours are 1.38% and 1.24% respectively. Their definition of PR-AUC is AP; therefore the AP comparisons use our **AP**, not trapezoidal PR-AUC. Their boosted-tree models are not evaluated here.
- Bhuiyan et al., Table 3, reports weighted LR with high recall but low precision, and an RF with very low recall. Their LR threshold and evaluation protocol differ; AP equivalence to their PR-AUC was not confirmed. The matched Python RF additionally achieves recall 0.3340, precision 0.2271 and F1 0.2704; that is a separate benchmark.
- Alhashmi et al., Table I, reports much higher LR/RF precision, recall and F1. Their 70/30 split and five-fold evaluation differ; class averaging and exact protocol alignment are not established, so we do not claim these values are directly equivalent or infer leakage.
- Martins et al., Table 2, evaluates recall at **1% FPR** with a different temporal division and five seeds. Our DT recall 0.2745 is measured at 1.76% FPR (Python) and 2.10% (Spark). Python DT Hybrid reaches 0.2899 at 2.46% FPR. We cannot claim higher recall at 1% FPR without evaluating our scores at exactly that operating point. No cross-study training-time or statistical superiority claim is justified.


## 4. ROC and precision–recall curves

### How to read the actual curves

- Top row: validation. Bottom row: held-out test. Left: ROC. Right: precision–recall (PR).
- Solid lines = Python; dashed = Spark. Blue = Baseline, green = Class Weighting, orange = SMOTE-NC, red = Hybrid.
- **ROC:** the x-axis is the false positive rate (FPR), the y-axis is the true positive rate (recall). A curve nearer the top-left is better; the gray diagonal represents random ranking. ROC-AUC evaluates ranking over all thresholds, not the fraction of fraud detected at the deployed threshold.
- **PR:** the x-axis is recall and the y-axis is precision. Higher curves are desirable because they sustain precision while detecting more fraud. The gray horizontal line is the positive-class prevalence (1.34% on validation; 1.47% on test). It is a random-ranking reference, not a chosen classification threshold.
- Moving along a curve changes the score threshold. Lowering the threshold generally increases recall and false positives; precision may decrease, but is not necessarily monotonic. The chosen operational point comes from maximizing fraud-class F1 on validation, then applying that frozen threshold to the test set.
- The ROC legends report ROC-AUC; PR legends report **trapezoidal PR-AUC**, not average precision (AP). Both quantify ranking; AP, used in configuration selection, uses recall increments weighted by precision. A higher area does not guarantee a better precision, recall or F1 at the selected threshold.

### What the observed curves show

- **LR:** the optimized Spark baseline has the highest LR test ROC-AUC (0.8895), PR-AUC (0.1920) and AP (0.1923); the optimized Python baseline is very close. The green CW curves remain competitive in ranking, but their selected test recalls are lower than their respective baselines. The blue baseline delivers the highest fraud F1 in each optimized LR engine.
- **DT:** the step-like structure is expected because a single tree gives records in the same leaf the same score. Python SMOTE-NC has slightly higher test ROC-AUC (0.8338) than Python baseline (0.8328), yet baseline wins on AP (0.1301) and F1 (0.2240). Python Hybrid detects more fraud (recall 0.2899) but incurs 2,345 false positives versus 1,680 for baseline.
- **RF:** optimized Python baseline leads on AP (0.1951) and trapezoidal PR-AUC (0.1947). Optimized Spark baseline leads on fraud F1 (0.2724), with 402 detected fraud cases and 1,122 false positives. The matched Python RF baseline achieves the highest recall (0.3340; 477 of 1,428), but at lower precision (0.2271) and higher FPR (1.70%) than its optimized counterpart.

**Interpretation:** The baseline strategies provide the strongest overall optimized AP/F1 trade-off. Resampling and class weights can change scores and the appropriate threshold; they do not automatically improve minority-class ranking or operating-point recall. Similar ROC curves may hide important differences in precision on a rare-fraud dataset.


### Logistic Regression (LR)

![Optimized LR ROC and PR curves](../figures/original/original_LR_ROC_PR.png)

![Matched LR ROC and PR curves](../figures/matched/matched_LR_ROC_PR.png)

### Decision Tree (DT)

![Optimized DT ROC and PR curves](../figures/original/original_DT_ROC_PR.png)

![Matched DT ROC and PR curves](../figures/matched/matched_DT_ROC_PR.png)

When Python takes the matched tree depth/leaf settings, baseline test AP falls from 0.1301 to 0.0687 and ROC-AUC from 0.8328 to 0.6722. The deeper tree with smaller leaf size is a plausible contributor to changed generalization, not proof of a single causal mechanism: split rules and score distributions also differ.

### Random Forest (RF)

![Optimized RF ROC and PR curves](../figures/original/original_RF_ROC_PR.png)

![Matched RF ROC and PR curves](../figures/matched/matched_RF_ROC_PR.png)

## 5. Operating-point metrics and confusion matrices

![Recall comparison](../figures/original/original_recall_comparison.png)

Recall = TP / (TP + FN): the fraction of real fraud found. In an imbalanced problem, high recall alone may produce too many false alerts.

![Precision comparison](../figures/original/original_precision_comparison.png)

Precision = TP / (TP + FP): among flagged applications, the fraction actually fraudulent.

![Fraud F1 comparison](../figures/original/original_F1_comparison.png)

F1 = 2 × Precision × Recall / (Precision + Recall). We optimize fraud-class F1 instead of precision alone because a model that flags only a few highly certain cases may have high precision while missing most fraud. Validation determines the threshold; the test scores are the final evaluation. F1 balances both but does not directly encode unequal review/fraud costs.

![Optimized Spark RF confusion matrices](../figures/original/original_confusion_spark_RF.png)

![Matched Python RF confusion matrices](../figures/matched/matched_confusion_python_RF.png)

Each matrix has true classes as rows and predictions as columns: top-left TN, top-right FP, bottom-left FN, bottom-right TP. The original plotted color intensity uses log(1 + count); use the displayed counts rather than color intensity to compare fraud detections. The top row of matrices is validation; bottom row is test. The four columns are Baseline, CW, SMOTE-NC and Hybrid.

| Test operating point | TP | FP | FN | TN | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Spark LR baseline (optimized) | 419 | 1318 | 1009 | 94097 | 0.2412 | 0.2934 | 0.2648 | 1.38% |
| Python RF baseline (optimized) | 404 | 1180 | 1024 | 94235 | 0.2551 | 0.2829 | 0.2683 | 1.24% |
| Spark RF baseline (optimized) | 402 | 1122 | 1026 | 94293 | 0.2638 | 0.2815 | 0.2724 | 1.18% |
| Python RF baseline (matched) | 477 | 1623 | 951 | 93792 | 0.2271 | 0.3340 | 0.2704 | 1.70% |

The test month contains only 1,428 fraud cases out of 96,843. Predicting every case as legitimate would achieve roughly 98.53% accuracy but zero fraud recall and F1. This is why accuracy is not the primary selection metric.

## 6. Computational and diagnostic plots

![Optimized training time](../figures/original/original_train_seconds.png)

![Optimized test prediction time](../figures/original/original_test_prediction_seconds.png)

Lower training and prediction times are desirable when model quality is adequate. These local two-thread runs show that Spark is faster in aggregate optimized DT fitting, while Python is faster in aggregate LR and RF fitting and in all 12 optimized prediction comparisons. This does not establish performance on a multi-node Spark cluster. The detailed [cost table](../results/drive_report/original_computational_results.csv) separates measured stages.

The [hyperparameter explanation](HYPERPARAMETERS.md) explains original grid curves, overfitting, solver convergence, regularization, SMOTE-NC configuration and threshold choice. The full [figure directory](../figures) includes AP, PR-AUC, ROC-AUC, recall, precision, F1, specificity, FPR, FNR, memory, throughput and diagnostic plots.

## 7. Conclusion

The study's main contribution is a controlled Python/Spark comparison across three models, four imbalance strategies and an additional matched-parameter experiment using shared preprocessing and a chronological holdout. Baseline training worked best for optimized AP and F1 in this particular experiment. The results identify useful precision/recall trade-offs; they do not establish universal superiority of a method or engine. 
