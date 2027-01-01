# Bank Account Fraud Detection (BAF)

| Role | Name |
|---|---|
| **Author, researcher and developer** | **Ahmad Natsheh** |
| **Academic supervisor** | Dr. Emma Qumsiyeh |

## Review index

| Topic | Where to review |
|---|---|
| **Dataset, research design and experimental setup** | [Dataset and experimental design](#dataset-and-experimental-design) |
| **Data preparation and leakage prevention** | [Preprocessing guide — actual operations, section names and audit results](docs/PREPROCESSING.md) |
| **Hyperparameters and why the values were chosen** | [LR, DT, RF, SMOTE-NC, class weights and threshold selection](docs/HYPERPARAMETERS.md) |
| **Direct source-code locations (LR, DT, RF)** | [Code reference — original snippets and notebook section/cell/line numbers](docs/CODE_REFERENCE.md) |
| **Final results and winning models** | [Key test findings](#key-test-findings) · [Detailed optimized and matched results](docs/RESULTS_AND_LITERATURE.md) |
| **Comparison with published research** | [Published study comparison](docs/RESULTS_AND_LITERATURE.md#3-comparison-against-prior-research) |
| **ROC, precision–recall and F1 curves** | [How to read the actual curves](docs/RESULTS_AND_LITERATURE.md#how-to-read-the-actual-curves) |
| **Confusion matrices and fraud detection trade-offs** | [Operating-point metrics and confusion matrices](docs/RESULTS_AND_LITERATURE.md#5-operating-point-metrics-and-confusion-matrices) |
| **Python vs Spark speed and memory** | [Computational performance](#computational-performance) |
| **Code and original recorded results** | [Colab notebook](BAF_Final_Integrated_LR_DT_RF.ipynb) · [Recorded results](results/) · [Saved curves and figures](figures/) |

**Affiliation:** Faculty of Engineering and Information Technology, Palestine Ahliya University, Bethlehem, Palestine.

This independent research project investigates whether combining **SMOTE-NC** and **class weighting** improves the detection of rare fraudulent bank-account applications. It compares classical ML models in **Python (scikit-learn)** and **Apache Spark (PySpark)** on the same chronologically partitioned BAF Base dataset.

> The project was developed by Ahmad Natsheh under academic supervision. ChatGPT was used for AI-assisted development (Vibe Coding), including coding assistance, debugging and documentation. ChatGPT is not an author or co-author of this research, nor is it an academic supervisor.

## Dataset and experimental design

- Source: [Bank Account Fraud Dataset (Kaggle)](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022), [original BAF project and datasheet](https://github.com/feedzai/bank-account-fraud).
- 1,000,000 synthetic bank-account opening records; 11,029 fraud cases (1.1029%). The study concerns account-opening fraud, not payment transaction fraud.
- Three models: Logistic Regression (LR), Decision Tree (DT), Random Forest (RF).
- Four strategies: **Baseline**, **Class Weighting (CW)**, **SMOTE-NC**, **Hybrid** (SMOTE-NC + CW).
- Two implementations: scikit-learn and Spark ML. Both use two CPU threads; Spark runs in local mode, not a distributed cluster.

| Split | Months | Records | Fraud |
|---|---|---:|---:|
| Training | 0–5 | 794,989 | 8,151 |
| Validation | 6 | 108,168 | 1,450 |
| Test | 7 | 96,843 | 1,428 |

### Processing and leakage prevention

**For detailed review:** [Data preparation, imbalance treatment and leakage checks](docs/PREPROCESSING.md), with actual notebook section names, all implemented preprocessing steps, missing-value and outlier audits, synthetic-sample repairs, class weighting, exact overlap results and LR linearity diagnostics.

1. Verify the dataset schema, label distribution, months and SHA-256; use the Base variant only.
2. Split by time before fitting preprocessing. Exclude the target and conservatively excluded fields; remove constant predictors using training only.
3. Replace documented missing-value sentinels, use training medians for numerical imputation, handle missing categorical values, and retain five missing-value indicators.
4. Audit outliers using 1.5×IQR fences without removing or clipping valid extreme observations. Fit RobustScaler on training only.
5. Generate synthetic minority cases using **SMOTE-NC before one-hot encoding** because the variables mix numerical and categorical data. Test 10% and 100% minority/majority ratios, each with 5 and 10 neighbors. Select the shared configuration on validation AP: ratio 0.10, K=5, with 70,532 generated records.
6. Repair inconsistent missing-value indicators in synthetic records and verify their numerical/categorical quality. Apply shared one-hot encoding and use identical processed datasets for both engines; the notebook reports 83 encoded features from 28 predictors.
7. For LR only, use additional StandardScaler(with_mean=False) on numerical columns, learned solely on original training data. Both engines receive the same LR inputs.
8. Compute class weights from original training prevalence and reuse these for the Hybrid strategy, including synthetic cases. This explicitly tests the combined effect, not rebalanced weights after resampling.
9. Run exact feature-hash overlap audits across train/validation/test and against synthetic records. The recorded checks found no exact cross-split overlaps; this does not establish the absence of every possible near-duplicate or form of leakage.
10. Select hyperparameters on validation AP (with convergence requirements for LR); choose decision thresholds by validation fraud-class F1. Freeze decisions before final test evaluation.

The optimized experiment used 88 planned configurations, 92 recorded fits and 24 final model/engine/strategy evaluations. The separate matched-parameter benchmark adds 11 Python fits and reuses one verified fit; it does not retrain Spark. Matching comparable settings does not make different solver/splitter implementations mathematically identical.

### Hyperparameters

- LR: L2 regularization, 8 pre-specified values per engine; tolerance 1e-4, maximum 1,000 iterations. Python C and Spark regParam have different conventions.
- DT: Gini, depth {5, 10, 15, 20}, minimum leaf size {5, 20, 50}; Spark maxBins=32.
- RF: supplementary validation search over 25, 50 and 100 trees; depth and leaf size inherited from the chosen DT in each engine. Both use Gini, bootstrap and square-root feature subsampling concepts.
- Choices reflect a finite experimental budget, not proof of a global optimum.

**Selected optimized parameters:** Python LR C=0.01; Spark LR regParam=0.00001 (pure L2 in both); Python DT/RF depth 10 and minimum leaf 50; Spark DT/RF depth 15 and minimum leaf 5; RF 100 trees in both.

For a complete explanation of L2, C, regParam, solver settings, DT/RF growth limits, SMOTE-NC K and ratio, class weighting, decision thresholds, the actual search results and the reasons behind each selected value, see **[Hyperparameter selection and interpretation](docs/HYPERPARAMETERS.md)**.

![Actual Python hyperparameter search curves](figures/diagnostics/overfitting_python.png)

![Actual Spark hyperparameter search curves](figures/diagnostics/overfitting_spark.png)

## Key test findings

The following are **actual recorded notebook results** (rounded to four decimal places), not estimates or new training.

| Comparison | Metric winner | Engine/model/strategy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---|---:|---:|---:|---:|---:|
| Optimized | Recall / ROC-AUC | Spark LR baseline | 0.2412 | 0.2934 | 0.2648 | 0.8895 | 0.1923 |
| Optimized | F1 | Spark RF baseline | 0.2638 | 0.2815 | 0.2724 | 0.8797 | 0.1934 |
| Optimized | AP | Python RF baseline | 0.2551 | 0.2829 | 0.2683 | 0.8827 | 0.1951 |
| Optimized | Precision | Python LR CW | 0.2814 | 0.2367 | 0.2571 | 0.8894 | 0.1900 |
| Matched | Recall | Python RF baseline | 0.2271 | 0.3340 | 0.2704 | 0.8756 | 0.1922 |

The unmodified baseline achieved the highest AP and fraud F1 within all six model/engine groups in the **optimized** experiment. The matched experiment is reported separately. Class weighting and SMOTE-NC did not consistently improve generalization. Higher recall can increase the false-positive burden. AP (average precision) and trapezoidal PR-AUC are not interchangeable.

## Comparison with published BAF research

The comparisons below show published results against a specified **actual model and configuration** from this project. The figures do not imply an identical experimental protocol.

| Prior study/model | Ours (optimized unless stated) | Recall: prior → ours | Precision: prior → ours | F1: prior → ours | AP: prior → ours | Observed comparison |
|---|---|---:|---:|---:|---:|---|
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — LR | Spark LR baseline | 0.01 → 0.2934 | 0.46 → 0.2412 | 0.01 → 0.2648 | — → 0.1923 | Higher recall and F1; lower precision. |
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — RF (weighted) | Python RF baseline | 0.06 → 0.2829 | 0.24 → 0.2551 | 0.10 → 0.2683 | — → 0.1951 | Higher recall, F1 and precision; different training strategy. |
| [Sun et al. (2025)](https://www.mdpi.com/2079-3197/13/12/290) — GRU | Spark RF baseline | 0.78 → 0.2815 | 0.05 → 0.2638 | 0.09 → 0.2724 | — → 0.1934 | Higher precision and F1; GRU detects more fraud; different architecture. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — LR original | Spark LR baseline | 0.459 → 0.2934 | 0.160 → 0.2412 | 0.237 → 0.2648 | 0.187 → 0.1923 | Higher AP, precision and F1; lower recall. |
|  [Qiu & Yang (2026 online; 2027 issue)](https://www.mdpi.com/2227-7390/15/1/37) — RF original | Python RF baseline | 0.541 → 0.2829 | 0.117 → 0.2551 | 0.192 → 0.2683 | 0.180 → 0.1951 | Higher AP, precision and F1; lower recall. |
| [Bhuiyan et al. (2026)](https://www.mdpi.com/2674-1032/5/3/77) — LR weighted | Spark LR CW | 0.784225 → 0.2395 | 0.043081 → 0.2734 | 0.081675 → 0.2553 | — → 0.1900 | Higher precision and F1; substantially lower recall. |
| [Bhuiyan et al. (2026)](https://www.mdpi.com/2674-1032/5/3/77) — RF | Python RF baseline | 0.000907 → 0.2829 | 0.400000 → 0.2551 | 0.001809 → 0.2683 | — → 0.1951 | Higher recall and F1; lower precision. |
| [Alhashmi et al. (2023)](https://doi.org/10.48084/etasr.6401) — LR | Spark LR baseline | 0.70 → 0.2934 | 0.65 → 0.2412 | 0.68 → 0.2648 | — → 0.1923 | Lower reported precision, recall and F1. |
| [Alhashmi et al. (2023)](https://doi.org/10.48084/etasr.6401) — RF | Python RF baseline | 0.80 → 0.2829 | 0.75 → 0.2551 | 0.77 → 0.2683 | — → 0.1951 | Lower reported precision, recall and F1. |
| [Martins et al. (2024 preprint)](https://arxiv.org/abs/2408.12989) — CART @ 1% FPR | Python DT baseline (FPR 1.76%) | 0.160 → 0.2745 | — → 0.1892 | — → 0.2240 | — → 0.1301 | Higher observed recall, but at higher FPR; no equal-FPR superiority claim. |
| [Martins et al. (2024 preprint)](https://arxiv.org/abs/2408.12989) — CART + RIFF @ 1% FPR | Python DT baseline (FPR 1.76%) | 0.184 → 0.2745 | — → 0.1892 | — → 0.2240 | — → 0.1301 | Higher observed recall, but at higher FPR; no equal-FPR superiority claim. |

For the complete comparison (including CW and SMOTE-NC), source table numbers, threshold differences, full metrics and the interpretation of the original curves, see **[Results, literature comparison and curve interpretation](docs/RESULTS_AND_LITERATURE.md)**.

A higher recall at a different FPR or threshold is not a controlled win. Qiu & Yang optimized recall under a validation FPR constraint, while this project optimized validation fraud F1. Their LR and RF baseline recall is higher; our selected baseline F1 and AP are higher. Alhashmi et al. reported higher precision, recall and F1. Martins et al. used 1% FPR; our DT was not evaluated at that exact FPR. No external comparison establishes statistical superiority, and the matched RF results are reported separately.

### Computational performance

Recorded aggregate fit seconds across the four optimized final strategies:

| Model | Python | Spark |
|---|---:|---:|
| LR | 17.89 | 32.43 |
| DT | 102.70 | 48.11 |
| RF | 372.16 | 4,685.46 |

Python also predicted faster in all 12 optimized comparisons. These are local, same-experiment observations, not a claim about distributed Spark performance. The complete cost accounting includes all fit attempts and separates data loading, scoring, JVM overhead and other stages from model fit time.

### supplementary diagnostics

The notebook investigates nonlinear LR structure (83 to 123 features using splines) and the influence of original versus balanced class-weight mass. The spline diagnostic increased validation AP from 0.1619 to 0.1733 and improved validation log loss; a 300-repeat bootstrap assessed the log-loss difference on validation. The original final models and held-out test benchmark were not replaced by this diagnostic.

## ROC and precision–recall curves

The plots below are extracted from the saved executed notebook. They compare validation and test curves for both engines and the four strategies.

| Optimized benchmark | Matched benchmark |
|---|---|
| ![LR ROC/PR](figures/original/original_LR_ROC_PR.png) | ![LR ROC/PR](figures/matched/matched_LR_ROC_PR.png) |
| ![DT ROC/PR](figures/original/original_DT_ROC_PR.png) | ![DT ROC/PR](figures/matched/matched_DT_ROC_PR.png) |
| ![RF ROC/PR](figures/original/original_RF_ROC_PR.png) | ![RF ROC/PR](figures/matched/matched_RF_ROC_PR.png) |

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

![Fraud-class F1 comparison](figures/original/original_F1_comparison.png)

The F1 plot shows the validation-selected threshold results on each split, not the maximum F1 selected from the test scores. See the **[full curve guide and study comparison](docs/RESULTS_AND_LITERATURE.md)** for the recall and precision plots, confusion matrices and computational interpretation. The `figures/` directory retains all saved plots.

## Repository contents and reproduction

- `BAF_Final_Integrated_LR_DT_RF.ipynb`: original integrated Colab research code, with execution outputs removed for public distribution.
- `BAF_Controlled_Benchmark_Cell.py`: supplementary common-parameter benchmark.
- `BAF_Final_Test_Cell.py`: final evaluation of optimized and matched models.
- `results/`: aggregate recorded metrics, configuration comparisons, preprocessing audits and diagnostics. The complete-result CSVs come directly from the saved Drive report; extra tables extracted from displayed outputs are labeled separately.
- `figures/`: original executed-notebook images, not recreated curves.
- `requirements.txt`: package requirements.

To reproduce: open the notebook in Google Colab with a CPU/high-RAM runtime, install the pinned dependencies, mount Google Drive, and run in order. Obtain Base.csv through KaggleHub or place the dataset in the configured project folder. At the two upload prompts in the notebook, choose the corresponding Python scripts from this repository (controlled benchmark first, final test second). Training, intermediate data and model checkpoints are saved locally to Drive by the original protocol. The released repository contains **no dataset, fitted model weights, checkpoints or presentation files**. The notebook may reuse compatible preparation stages and historical diagnostics if available, but historical model results are not the final experiment.

## Limitations

The BAF Base dataset is synthetic, the study uses a single seed/chronological split, validation is reused for configuration and threshold selection, and exact-hash checks cannot rule out all leakage or near-duplicate patterns. Performance and timing depend on threshold, prevalence, implementation and hardware. No claim of statistical superiority over external studies or production readiness is made.

## References

- [Bank Account Fraud Dataset Suite and original research](https://github.com/feedzai/bank-account-fraud)
- [SMOTE: Synthetic Minority Over-sampling Technique](https://doi.org/10.1613/jair.953)
- [SMOTE-NC documentation](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
- [Precision–Recall versus ROC for imbalanced data](https://doi.org/10.1371/journal.pone.0118432)
- [scikit-learn](https://scikit-learn.org/stable/) and [Spark MLlib](https://spark.apache.org/docs/latest/ml-guide.html)

For academic use, cite the researcher and project repository. No original data or trained-model parameters are distributed here.

