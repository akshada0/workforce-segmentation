# Employee Workforce Segmentation

Segmenting 1,500 employees with **K-Means**, **Hierarchical (Ward) Clustering** and **PCA**, then analysing
high-risk clusters, department-level segments, performance groups and retention-risk groups.

## Deliverables
| Deliverable | File |
|---|---|
| Employee Segmentation Report | `reports/Employee_Segmentation_Report.docx` (and `.md`) |
| PCA Summary | `reports/PCA_Summary.docx` (and `.md`) |
| Workforce Analytics Dashboard | `dashboard/index.html` (open in any browser) |

## Key results
- 4 segments chosen by silhouette (0.375) and Davies-Bouldin; K-Means and Ward agree (ARI = 0.99).
- 2 high-risk segments hold 30% of staff with 43-51% attrition vs 17% overall.
- PC1+PC2 explain 52.8% of variance; 8 components reach 90%.

## Structure
```
data/employee_data.csv        input data (synthetic, see note)
src/generate_data.py          builds the dataset
src/analysis.py               K-Means, hierarchical, PCA, segment analysis, figures
src/build_deliverables.py     report, PCA summary, dashboard
outputs/                      CSV tables + figures
run_all.py                    runs everything
```

## Run
```
pip install -r requirements.txt
python run_all.py          # needs pandoc for the .docx files
```
To use real data, replace `data/employee_data.csv` (same columns) and run `python src/analysis.py && python src/build_deliverables.py`.

> **Data note:** no dataset came with the assignment, so a seeded synthetic HR dataset is used. Findings describe that data.
