# Data preparation, imbalance treatment and leakage checks

This review guide documents what was actually implemented in Ahmad Natsheh's [BAF research notebook](../BAF_Final_Integrated_LR_DT_RF.ipynb). The section numbers below are the notebook's headings, not arbitrary cell numbers. Figures and recorded statistics come from the executed notebook and saved Drive reports.

[Back to project index](../README.md)

## 1. Processing at a glance

| Notebook section | Processing step | Purpose |
|---|---|---|
| 3–4 — Base.csv / Checkpoints | Dataset verification and compatible checkpoint checks | Prevent mixing datasets or experiment outputs. |
| 5 — Temporal split and duplicate check | Chronological partition, feature exclusions and complete feature-pattern hashes | Simulate future applications and detect exact cross-split overlap. |
| 6 — Learn preprocessing from Training only | Missing-value imputation, feature typing, RobustScaler, IQR audit and fitting the encoder | Learn all transformation rules from training data; retain valuable extremes. |
| 7 — Process all splits and shared weights | Apply the frozen transformations, encode categories and compute class weights | Produce comparable data for Python and Spark. |
| 8 — Generate four SMOTE-NC configurations | Interpolate numerical minority features and select valid categorical levels | Examine partial and full rebalancing without interpolating one-hot indicators. |
| 9 — Repair missing indicators and verify synthetic samples | Correct inconsistent imputed values, inspect numerical/category validity, check overlaps | Prevent impossible feature combinations and check exact duplicate patterns. |
| 10 — Additional numerical scaling for LR | StandardScaler(with_mean=False), fitted to original train only | Improve optimization and numerical conditioning for Logistic Regression. |
| 11 — Experiment plan and shared files | Verify shared Parquet files by SHA-256 | Both engines use the same prepared data for a fair comparison. |
| 19–21A — Selection, Hybrid and RF | Validation AP for hyperparameters; validation F1 for decision threshold | Freeze model settings before assessing the final test month. |
| 22–24 — Final test and reporting | Held-out testing and reporting | Assess generalization without tuning on test labels. |

## 2. Dataset verification and chronological division (Sections 3–5)

The original BAF Base dataset contains 1,000,000 synthetic account applications, including 11,029 fraudulent records (1.1029%). The code checks the file identity, schema, row count, binary label, all eight months, and absence of missing labels or months. A unique `row_id` is introduced for tracking, never for prediction. Compatible checkpoints are reused only after verification; historical experiment results are not used for current selection.

| Split | Months | Records | Fraud | Legitimate | Fraud rate |
|---|---|---:|---:|---:|---:|
| Training | 0–5 | 794,989 | 8,151 | 786,838 | 1.0253% |
| Validation | 6 | 108,168 | 1,450 | 106,718 | 1.3405% |
| Test | 7 | 96,843 | 1,428 | 95,415 | 1.4746% |

**Why time-based splitting?** It maintains the past-to-future direction of a fraud detection system and preserves naturally different fraud prevalences. Random splitting can make temporal generalization appear easier than it is. Training alone learns transformations and model parameters; validation selects settings and thresholds; the test month assesses frozen decisions.

### Feature exclusions

- `fraud_bool` is the target and `row_id` is the tracking identifier; neither is a predictor.
- `month` is used to partition data and then excluded from the predictor matrix.
- `device_fraud_count` was constant in training and conservatively excluded. A constant feature cannot distinguish classes.
- `source` was excluded by the existing protocol. The code does not establish that it is itself a proven leakage feature.
- The resulting model input includes **28 original predictors: 15 numerical and 13 categorical**.

The actual data preparation code uses the training set when identifying constant columns. See the [data split report](../results/drive_report/split_distribution.csv).

## 3. Missing values and feature typing (Sections 5–7)

The notebook replaces the documented `-1` sentinels in address-month, bank-month, session-length and device-distinct-email fields (when present). Negative `intended_balcon_amount` values are also treated as missing. It does not indiscriminately convert negative risk scores or velocities to missing values.

- **Numerical imputation:** `SimpleImputer(strategy='median')`, fitted only on the original training set. The training median is less sensitive to extreme values than the mean and is reused in validation, test and resampled inputs.
- **Categorical imputation:** convert categorical values to strings and represent missing values as `__MISSING__`. This preserves missingness as a distinct category instead of inventing a common category.
- **Missing indicators:** the five numerical columns with missing entries receive an additional binary flag so that the model can distinguish observed values from imputed values. The categorical device-email count uses the missing-category representation.

Actual missing-value counts after sentinel handling:

| Field | Training | Validation | Test |
|---|---:|---:|---:|
| prev_address_months_count | 568,423 | 81,293 | 63,204 |
| current_address_months_count | 3,027 | 392 | 835 |
| intended_balcon_amount | 585,908 | 77,648 | 78,967 |
| bank_months_count | 199,549 | 26,451 | 27,635 |
| session_length_in_minutes | 1,513 | 303 | 199 |
| device_distinct_emails_8w (categorical) | 309 | 36 | 14 |

Why not simply delete incomplete rows? Missingness is common and may itself be informative. Deletion could remove substantial amounts of data, including rare fraud. The protocol keeps valid rows, performs imputation, and preserves missingness information.

[Actual missing-value counts](../results/drive_report/missing_counts.csv) · [Training imputation and scaling parameters](../results/drive_report/robust_scaling_parameters.csv)

### Numerical versus categorical fields

The notebook classifies `income` and `customer_age` as categorical because they are discrete/binned in BAF; binary flags and discrete device-email counts are also handled as categorical. Examples of numerical features include `name_email_similarity`, `credit_risk_score`, `velocity_6h`, `proposed_credit_limit` and `session_length_in_minutes`. The implemented lists are printed in Section 6.

## 4. Outlier audit and RobustScaler (Section 6)

The training-only IQR audit measures:

- IQR = Q3 − Q1.
- Lower fence = Q1 − 1.5 × IQR; upper fence = Q3 + 1.5 × IQR.
- Counts and proportions outside the fences are computed separately for legitimate and fraudulent rows, using non-missing training observations.
- If IQR is zero, the audit marks that feature non-assessable instead of interpreting the rule blindly.

The audit is descriptive: **no outliers are removed or clipped**. For example, for observed `prev_address_months_count`, 9.97% of legitimate records and 18.93% of fraud records were flagged. Such extremes are not automatically errors. Removing them could discard useful fraud signals.

The numerical preprocessor applies the median and interquartile-range transformation using `RobustScaler(quantile_range=(25,75), unit_variance=False)` after median imputation. Unlike mean/standard-deviation scaling alone, median/IQR-based scaling is more resistant to extreme values. A scaler scale of 1 can occur when the effective IQR is zero. It does not remove outliers; it changes the scale.

[Actual IQR audit by feature and class](../results/drive_report/outlier_audit_train.csv)

## 5. One-hot encoding and the 28 → 83 feature expansion (Sections 6–9)

The categorical encoder is fitted on original training data only:
```python
OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32)
```

This prevents an arbitrary numerical ordering of categories. Unseen held-out categories produce an all-zero block for that feature rather than causing a new encoder fit. For mixed-type SMOTE-NC, the numerical data are already imputed and robust-scaled but categories, including missing indicators, remain categorical during generation. The frozen one-hot transformation is applied to the resulting data afterwards.

The original 15 numerical variables plus the categorical and missing-indicator one-hot columns produce **83 final features**. The ordering is shared across both engines. IDs, labels and sample weights are stored separately from predictor columns. This is why 28 original predictors do not imply 28 encoded input columns.

## 6. Imbalance treatments and SMOTE-NC (Sections 7–9)

| Strategy | Training data | Training loss weights |
|---|---|---|
| Baseline | Original 794,989 records | Uniform |
| CW (Class Weighting) | Original 794,989 records | Original class weights |
| SMOTE-NC | Original plus selected synthetic fraud | Uniform |
| Hybrid | Same augmented data as SMOTE-NC | Original class weights applied to all rows, including synthetic fraud |

**Why SMOTE-NC rather than ordinary SMOTE?** The data have both numeric and categorical columns. Ordinary numerical interpolation of one-hot category indicators could create fractional or contradictory categories. SMOTE-NC interpolates numerical features and selects categorical levels from the neighborhood; generation occurs only on the original training partition, not in validation or test. Numerical scaling prior to generation helps avoid allowing variables with large raw units to dominate distance calculations.

Two ratios (0.10 and 1.00, minority/majority) and two neighborhood sizes (5 and 10) were tested. The selected ratio 0.10 and K=5 had the highest mean validation AP (0.105514) across the four primary LR/DT engine-model combinations. The selected dataset contains:

- 786,838 original legitimate records.
- 8,151 original fraud records plus **70,532 generated fraud** records.
- 78,683 fraud records and 865,521 total records after resampling (about 9.09% fraud, corresponding to approximately 10% minority/majority ratio).
- Recorded SMOTE-NC generation time: **75.70 seconds** for the selected configuration.

The 100% minority/majority candidate would add 778,687 synthetic cases; it was actually evaluated, not assumed. The partial ratio won on validation AP and imposed less synthetic-data expansion. It is not proof that no other ratio or K could do better.

![Actual SMOTE-NC candidate validation results](../figures/diagnostics/smote_selection.png)

[SMOTE-NC selection table](../results/drive_report/smote_selection.csv) · [Detailed hyperparameter rationale](HYPERPARAMETERS.md#5-smote-nc-and-class-weights)

### Class weights and why Hybrid differs

For the original training data, `w_c = N/(2*N_c)` gives 0.5051795922 for legitimate cases and 48.7663476874 for fraud. The original class weights equalize total class weight before resampling. CW uses those weights on the original training set. Hybrid **retains** them on the augmented dataset; they are not recomputed from the augmented class counts. This was the actual implemented hypothesis.

The result is approximately 90.61% of aggregate weight assigned to fraud for the selected Hybrid data, which can favor fraud heavily. A supplementary LR validation experiment tested alternative total weight allocations (balanced mass 50% and uniform row weighting about 9.09%); these were diagnostics, not replacements for the final models.

[Weight mass comparison](../results/drive_report/weight_mass_comparison.csv)

## 7. Synthetic-sample repair and quality verification (Section 9)

SMOTE-NC may generate a missingness flag of True and simultaneously interpolate a numerical value inconsistent with the original missing-value median. The code uses the fitted encoder's exact feature-to-column mapping, identifies each missing indicator, and restores the scaled training median for affected synthetic numerical fields. It does not change original records.

| Numerical feature | Inconsistent synthetic numerical values corrected (selected ratio 0.10, K=5) |
|---|---:|
| prev_address_months_count | 1,455 |
| current_address_months_count | 0 |
| intended_balcon_amount | 2,532 |
| bank_months_count | 6,230 |
| session_length_in_minutes | 0 |
| **Total** | **10,217** |

The number is **corrected numerical cells**, not necessarily 10,217 distinct rows. The code then checks that synthetic values are finite, fall within observed minority numeric ranges, use valid one-hot categories, and retain all original rows unchanged. It measures real versus synthetic numerical mean, standard deviation, min/max and categorical total-variation distances. These tests establish consistency with the implemented checks, not clinical or financial realism or perfect distribution equality.

[Actual repair counts](../results/drive_report/s10_k5_missing_indicator_repairs.csv) · [Numeric quality audit](../results/drive_report/s10_k5_numeric_quality_final.csv) · [Categorical quality audit](../results/drive_report/s10_k5_categorical_quality_final.csv)

## 8. Leakage and duplicate-pattern audit (Sections 5 and 9)

Both before and after encoding, the code hashes every row's complete predictor pattern and checks the intersections between splits. The hashed inputs exclude the target and row ID. It also checks unique original row IDs and disjoint split IDs; synthetic rows receive negative IDs.

| Check | Recorded exact matches |
|---|---:|
| Training vs validation, before encoding | 0 |
| Training vs test, before encoding | 0 |
| Validation vs test, before encoding | 0 |
| Training vs validation, after encoding | 0 |
| Training vs test, after encoding | 0 |
| Validation vs test, after encoding | 0 |
| Selected synthetic duplicate patterns (after repair) | 0 |
| Selected synthetic matches with original training patterns | 0 |
| Selected synthetic matches with held-out patterns | 0 |

The four tested synthetic configurations also recorded zero synthetic overlaps with held-out data and zero within-synthetic duplicate patterns after repair. The preprocessing statistics, category encoder, class weights and LR scales are fit on original training data only; SMOTE-NC never generates validation/test data. Held-out features are read for overlap checks only, not to compute preprocessing statistics or select models. Validation AP and validation F1 drive selection; the final test is evaluated only after freezing decisions.

**Important:** This is evidence of no detected exact cross-split feature-pattern overlap under the audit. It does not prove the absence of every kind of leakage, entity-level similarity or near-duplicates. Exact hash checks differ from distance-based near-duplicate checks.

[Published preprocessing and leakage audit](../results/preprocessing_and_leakage_audit.json)

## 9. Additional LR scaling and shared inputs (Sections 10–11)

The notebook applies `StandardScaler(with_mean=False)` exclusively to the 15 already robust-scaled numerical columns used by Logistic Regression. It fits the scale only on original training data, before resampling, and divides the numerical features by the learned scales. One-hot columns remain unchanged. Row IDs, labels, weights and feature order are verified unchanged.

**Why a second scaling step?** Robust scaling protects the first transformation against extremes, but residual feature-scale differences can make LR optimization and L2 regularization poorly conditioned. The additional variance-based scale was used in the successful LR convergence diagnostic and is applied identically in Python and Spark. It does not guarantee equal distribution shapes or remove extremes; it improves numerical conditioning. DT and RF use the shared main preparation without this LR-specific second step.

Both engines read identical checked Parquet files from a shared local cache, verified by SHA-256. This reduces data-loading differences and prevents the two implementations from receiving different random synthetic datasets. Seed 42 and a two-thread local CPU setup are recorded.

[Actual additional LR scales](../results/drive_report/lr_additional_scaling.csv)

## 10. Linearity and feature-importance diagnostics (after Section 21A)

Logistic Regression assumes that the transformed predictors combine linearly in the log-odds, not that each raw predictor has a linear relationship with the binary label. The notebook compares the original 83-feature LR with an expanded 123-feature model using piecewise-linear hinge/spline basis features learned from training. It separately groups encoded features back to their original variables and inspects coefficient-derived contributions and validation permutation diagnostics.

| Validation metric | Original LR | LR with nonlinear splines |
|---|---:|---:|
| AP | 0.1619 | 0.1733 |
| ROC-AUC | 0.8822 | 0.8881 |
| F1 | 0.2358 | 0.2500 |
| Log loss (lower is better) | 0.05467 | 0.05334 |

A 300-repeat paired bootstrap of the validation per-record log-loss difference found an improvement of 0.001334, with a 95% percentile interval of approximately [0.000993, 0.001691]. This supports an improvement for the tested nonlinear specification on validation, not proof of causal relationships, generalization to the test month, or a statistically superior final model across studies.

![Actual linear versus nonlinear LR validation diagnostic](../figures/diagnostics/linear_vs_nonlinear.png)

[Validation comparison](../results/drive_report/linearity_linear_vs_nonlinear.csv) · [Bootstrap results](../results/drive_report/linearity_bootstrap_results.csv)

## 11. Review questions — short answers

- **Why not remove outliers?** They may contain legitimate fraud signals, and IQR is a descriptive audit, not a data-error detector.
- **Why fit preprocessing only on training?** To prevent validation or test observations influencing the learned transformation.
- **Why SMOTE-NC before one-hot encoding?** It can handle mixed feature types without interpolating arbitrary fractional categorical indicators.
- **Why five missing indicators and six affected columns?** Five missing numerical fields have explicit binary indicators; the missing categorical field is represented by its own missing category.
- **How did we check leakage?** Temporal split, excluded identifiers, training-only learned transformations, no held-out resampling, all-row cross-split feature hashes, exact synthetic-overlap checks and frozen validation-only model selection.
- **Why class weights and SMOTE-NC together?** Hybrid tests the combined effect of altered class representation and cost-sensitive fitting; original weights remain fixed. The optimized results do not show a consistent improvement from that combination.
- **Why AP for selection and F1 for thresholds?** AP compares ranking across thresholds on validation; F1 balances recall and precision at a single operating point. The test set reports performance at the frozen point.

[Hyperparameter review](HYPERPARAMETERS.md) · [Final results, literature comparison and curve interpretation](RESULTS_AND_LITERATURE.md)
