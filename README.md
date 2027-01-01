# Bank Account Fraud Detection (BAF)

| Role | Name |
|---|---|
| **Author, researcher and developer** | **Ahmad Natsheh** |
| **Academic supervisor** | Dr. Emma Qumsiyeh |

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
| Optimized | Recall / ROC-AUC | Spark LR baseline | 0.2412 | 0.2934 | 0.2648 | 0.8895 | 0.1924 |
| Optimized | F1 | Spark RF baseline | 0.2638 | 0.2815 | 0.2724 | 0.8797 | 0.1934 |
| Optimized | AP | Python RF baseline | 0.2551 | 0.2829 | 0.2683 | 0.8827 | 0.1951 |
| Optimized | Precision | Python LR CW | 0.2814 | 0.2367 | 0.2571 | 0.8894 | 0.1900 |
| Matched | Recall | Python RF baseline | 0.2271 | 0.3340 | 0.2704 | 0.8756 | 0.1922 |

The unmodified baseline achieved the highest AP and fraud F1 within all six model/engine groups in the **optimized** experiment. The matched experiment is reported separately. Class weighting and SMOTE-NC did not consistently improve generalization. Higher recall can increase the false-positive burden. AP (average precision) and trapezoidal PR-AUC are not interchangeable.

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

See the `figures/` directory for all saved plots, including confusion matrices, validation/test comparisons and timing.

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

