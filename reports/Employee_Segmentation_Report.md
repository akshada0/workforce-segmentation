---
title: "Employee Workforce Segmentation Report"
subtitle: "K-Means, Hierarchical Clustering and PCA on 1,500 employees"
---

# 1. Executive summary

This project segments **1,500 employees** into **4 workforce groups** using 12 behavioural, performance and
compensation features. K-Means and Ward hierarchical clustering were run independently and agree almost perfectly
(Adjusted Rand Index = 0.99), which indicates a stable structure. Principal Component Analysis (PCA) was used to reduce
dimensions and visualise the groups.

Key findings:

- Overall attrition is **17.0%**, but it is highly concentrated. **2 segments** are high-risk
  (452 employees, 30.1% of the workforce) with attrition of
  42.7% to 51.1%.
- The riskiest segment is **S3: High overtime / Poor work-life balance**: 51.1% attrition (3.0x the company average).
- 157 employees rated 4.0 or above sit in a high-risk segment: a costly flight risk because they are the people the company can least afford to lose.
- **Sales** has the largest share of staff in high-risk segments (48.0%).
- Low-risk segments (S0, S2) have attrition of only 1.9% to 5.4%.

# 2. Data and preparation

The dataset (`data/employee_data.csv`) contains one row per employee: age, tenure, monthly salary, performance rating (1-5),
satisfaction, engagement and work-life balance (1-5), training hours, monthly overtime, absenteeism days, promotions in 5 years, years since
last promotion, department, and an attrition flag.

> **Note on data:** no dataset was supplied with the assignment, so a synthetic dataset was generated with `src/generate_data.py`
> (seeded, reproducible). The pipeline runs unchanged on a real HR export with the same columns.

Clustering used the 12 numeric features, standardised (z-score). **Department and attrition were excluded from
clustering** so they could be used to *profile* the segments afterwards without circularity.

# 3. Methodology

1. **Standardisation** with `StandardScaler` so that salary (large units) does not dominate.
2. **Choosing k** with the elbow method, silhouette score and Davies-Bouldin index for k = 2..8 (k restricted to 3-6 for interpretability).
3. **K-Means** (k-means++, 50 initialisations, `random_state=42`).
4. **Hierarchical clustering** with Ward linkage and a dendrogram; the tree is cut at the same k.
5. **Comparison** with Adjusted Rand Index and a contingency table.
6. **PCA** to measure variance structure, interpret loadings and plot clusters in 2-D.
7. **Profiling** by risk, department, performance group and retention tier.

# 4. Choosing the number of clusters

| k | Inertia | K-Means silhouette | Davies-Bouldin | Ward silhouette |
|---|---|---|---|---|
| 2 | 13929 | 0.26 | 1.66 | 0.26 |
| 3 | 9967 | 0.33 | 1.28 | 0.33 |
| 4 | 7780 | 0.38 | 1.04 | 0.38 |
| 5 | 6774 | 0.32 | 1.17 | 0.32 |
| 6 | 5864 | 0.34 | 1.11 | 0.34 |
| 7 | 5595 | 0.30 | 1.42 | 0.29 |
| 8 | 5398 | 0.28 | 1.57 | 0.25 |

Silhouette peaks at **k = 4** (0.375), and Davies-Bouldin is lowest there (1.04), so k = 4 was selected.

![Figure 1: Elbow and silhouette analysis](../outputs/figures/01_choose_k.png)

*Figure 1: Elbow and silhouette analysis*


# 5. K-Means segments

Segments: **S3** (High overtime / Poor work-life balance), **S1** (High absence / Low performance), **S0** (Younger / Short tenure), **S2** (Long tenure / Older).

| Segment | N | Share | Attrition | Perf. | Satisf. | OT hrs | Tenure | Risk |
|---|---|---|---|---|---|---|---|---|
| S3: High overtime / Poor work-life balance | 225 | 15.0% | 51.1% | 4.17 | 2.37 | 45.52 | 5.92 | High |
| S1: High absence / Low performance | 227 | 15.1% | 42.7% | 2.30 | 2.28 | 12.31 | 4.09 | High |
| S0: Younger / Short tenure | 672 | 44.8% | 5.4% | 3.74 | 3.74 | 13.03 | 1.80 | Low |
| S2: Long tenure / Older | 376 | 25.1% | 1.9% | 3.43 | 3.79 | 8.07 | 13.48 | Low |

Names are generated automatically from the two features where each segment deviates most from the company average.

![Figure 2: Standardised segment profiles (red = above average, blue = below)](../outputs/figures/06_segment_heatmap.png)

*Figure 2: Standardised segment profiles (red = above average, blue = below)*


# 6. Hierarchical clustering and comparison

![Figure 3: Ward dendrogram (truncated)](../outputs/figures/02_dendrogram.png)

*Figure 3: Ward dendrogram (truncated)*


Cutting the dendrogram at k = 4 gives a silhouette of 0.375 versus 0.375 for K-Means. The Adjusted Rand Index
between the two solutions is **0.990** and 99.7% of employees land in matching groups, so both methods find
essentially the same structure. Hierarchical clustering adds a view of how groups merge (useful if the company wants coarser or finer tiers); K-Means is
faster and easier to apply to new employees.

# 7. PCA: dimensionality reduction and visualisation

The first two principal components explain **52.8%** of variance and 8 components are needed for 90%.
See the separate *PCA Summary* for loadings and interpretation.

![Figure 4: Employee segments projected onto PC1 and PC2](../outputs/figures/04_pca_clusters.png)

*Figure 4: Employee segments projected onto PC1 and PC2*


# 8. Analysis

## 8.1 High-risk employee clusters

| Segment | N | Attrition | Risk ratio |
|---|---|---|---|
| S3: High overtime / Poor work-life balance | 225 | 51.1% | 3.0x |
| S1: High absence / Low performance | 227 | 42.7% | 2.5x |

A segment is **High** risk if its attrition is at least 1.3x the company average, **Low** if at most 0.8x, otherwise Medium.

![Figure 5: Attrition by segment](../outputs/figures/07_attrition_by_segment.png)

*Figure 5: Attrition by segment*


## 8.2 Department-level workforce segments

| Department | N | Attrition | Perf. | Satisf. | % in high-risk segments | Dominant segment |
|---|---|---|---|---|---|---|
| Sales | 298 | 24.5% | 3.42 | 3.06 | 48.0% | S0: Younger / Short tenure |
| Customer Support | 295 | 19.7% | 3.23 | 3.21 | 38.6% | S0: Younger / Short tenure |
| Operations | 310 | 14.2% | 3.50 | 3.39 | 24.8% | S0: Younger / Short tenure |
| HR | 82 | 15.9% | 3.48 | 3.36 | 24.4% | S0: Younger / Short tenure |
| Engineering | 324 | 13.3% | 3.83 | 3.50 | 20.7% | S0: Younger / Short tenure |
| Finance | 191 | 12.6% | 3.56 | 3.49 | 16.2% | S2: Long tenure / Older |

![Figure 6: Segment composition of each department](../outputs/figures/08_department_mix.png)

*Figure 6: Segment composition of each department*


## 8.3 Performance groups

| Performance group | N | Attrition | Avg satisfaction |
|---|---|---|---|
| Low (<3) | 351 | 27.4% | 2.81 |
| Core (3-3.9) | 678 | 10.9% | 3.52 |
| High (4+) | 471 | 18.0% | 3.42 |

Attrition is not simply a "low performer" problem. Both the lowest- and highest-rated groups leave more than the core group,
but for different reasons: low performers show disengagement and absence, while high performers in high-risk segments are driven by overload.

![Figure 7: Performance mix inside each segment](../outputs/figures/09_performance_by_segment.png)

*Figure 7: Performance mix inside each segment*


## 8.4 Retention-risk groups

| Risk tier | N | Attrition | Avg satisfaction | Avg overtime hrs |
|---|---|---|---|---|
| High | 452 | 46.9% | 2.32 | 28.8 |
| Low | 1048 | 4.1% | 3.75 | 11.3 |

157 employees rated 4.0 or above sit in a high-risk segment: a costly flight risk because they are the people the company can least afford to lose.

# 9. Recommendations

- **S3: High overtime / Poor work-life balance** (High risk, 51.1% attrition): Review workload and overtime; add capacity or redistribute work; run stay interviews and engagement pulse surveys; coach managers; protect and recognise top performers; clarify career path.
- **S1: High absence / Low performance** (High risk, 42.7% attrition): Run stay interviews and engagement pulse surveys; coach managers; benchmark pay against market; invest in training and development plans; investigate causes of absence (wellbeing, conflict, role fit); set structured performance-improvement plans with support.
- **S0: Younger / Short tenure** (Low risk, 5.4% attrition): Benchmark pay against market.
- **S2: Long tenure / Older** (Low risk, 1.9% attrition): Invest in training and development plans; use as mentors / knowledge holders; maintain recognition.

# 10. Limitations

- The data is synthetic; real-world segment structure will be noisier and conclusions must be re-validated on real data.
- Attrition is used descriptively (association, not causation); a predictive model would need a held-out validation set.
- K-Means assumes roughly spherical clusters on standardised features; results depend on feature choice and scaling.
- Segment names are auto-generated summaries, not official labels.

# 11. Reproducibility

```
pip install -r requirements.txt
python run_all.py
```
All randomness uses `random_state=42`. Outputs are written to `outputs/`, `reports/` and `dashboard/`.
