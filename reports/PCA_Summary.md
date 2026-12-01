---
title: "PCA Summary"
subtitle: "Dimensionality reduction of the employee feature space"
---

# Purpose
Reduce 12 standardised features to a small number of components so employee groups can be visualised and interpreted.

# Variance explained
| Component | Explained variance | Cumulative |
|---|---|---|
| PC1 | 27.8% | 27.8% |
| PC2 | 25.0% | 52.8% |
| PC3 | 17.0% | 69.8% |
| PC4 | 8.2% | 78.0% |
| PC5 | 3.9% | 81.9% |
| PC6 | 3.6% | 85.4% |

- The first two components capture **52.8%** of variance (enough for a faithful 2-D map); three capture 69.8%.
- 8 components are needed to retain 90%, so the data has a moderately high intrinsic dimension: the segments are
  separated by several independent factors, not one.

![Scree plot](../outputs/figures/03_pca_scree.png)

*Scree plot*


# What the components mean (largest loadings)
- **PC1** (27.8%): satisfaction_score (+0.43), engagement_score (+0.40), absenteeism_days (-0.38), work_life_balance (+0.35)
- **PC2** (25.0%): age (+0.50), tenure_years (+0.48), training_hours (-0.38), monthly_salary_k (+0.36)
- **PC3** (17.0%): overtime_hours_month (+0.57), performance_rating (+0.52), work_life_balance (-0.37), monthly_salary_k (+0.33)

| Feature | PC1 | PC2 | PC3 |
|---|---|---|---|
| age | 0.17 | 0.50 | -0.00 |
| tenure_years | 0.20 | 0.48 | 0.01 |
| monthly_salary_k | 0.26 | 0.36 | 0.33 |
| performance_rating | 0.24 | -0.11 | 0.52 |
| satisfaction_score | 0.43 | -0.12 | -0.10 |
| engagement_score | 0.40 | -0.21 | 0.05 |
| training_hours | 0.16 | -0.38 | 0.31 |
| overtime_hours_month | -0.20 | 0.03 | 0.57 |
| absenteeism_days | -0.38 | 0.21 | -0.08 |
| promotions_last_5y | 0.33 | 0.24 | 0.00 |
| work_life_balance | 0.35 | -0.01 | -0.37 |
| years_since_promotion | -0.14 | 0.26 | 0.19 |

![Loadings heatmap](../outputs/figures/05_pca_loadings.png)

*Loadings heatmap*


# Cluster separation in PCA space
![K-Means and hierarchical clusters on PC1/PC2](../outputs/figures/04_pca_clusters.png)

*K-Means and hierarchical clusters on PC1/PC2*


Both clustering methods give visually near-identical partitions (ARI = 0.99). Clusters were fitted on all standardised features;
PCA is used here only for **visualisation and interpretation**, which avoids losing information by clustering on a truncated space.

# Takeaways
- **PC1 is an engagement / well-being axis** (satisfaction, engagement, work-life balance up; absenteeism down), **PC2 is a career-stage axis**
  (age, tenure, pay) and **PC3 is a workload-and-performance axis** (overtime, performance rating). Segments differ along these three independent factors.
- 2-D projection is a good summary but hides about 47.2% of variance; use the full-feature profiles for decisions.
