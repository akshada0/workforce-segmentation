"""Build the three deliverables from outputs/: report, PCA summary, dashboard."""
import base64, json, subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG, REP = ROOT / "outputs", ROOT / "outputs" / "figures", ROOT / "reports"
REP.mkdir(exist_ok=True); (ROOT / "dashboard").mkdir(exist_ok=True)
R = json.load(open(OUT / "results.json"))
prof, dept = pd.read_csv(OUT / "segment_profiles.csv"), pd.read_csv(OUT / "department_summary.csv")
perf, ret = pd.read_csv(OUT / "performance_groups.csv"), pd.read_csv(OUT / "retention_risk_groups.csv")
load, var = pd.read_csv(OUT / "pca_loadings.csv", index_col=0), pd.read_csv(OUT / "pca_variance.csv")
ksel = pd.read_csv(OUT / "k_selection.csv")
pct = lambda x: f"{x:.1%}"


def md_table(d, fmt=None):
    fmt = fmt or {}
    d = d.copy()
    for c in d.columns:
        if c in fmt: d[c] = d[c].map(fmt[c])
        elif d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: f"{v:.2f}")
    h = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.values) + "\n"


def advice(seg):
    z, out = R["zprof"][seg], []
    if z["overtime_hours_month"] > .5: out.append("review workload and overtime; add capacity or redistribute work")
    if z["satisfaction_score"] < -.5 or z["engagement_score"] < -.5: out.append("run stay interviews and engagement pulse surveys; coach managers")
    if z["monthly_salary_k"] < -.5: out.append("benchmark pay against market")
    if z["training_hours"] < -.5: out.append("invest in training and development plans")
    if z["absenteeism_days"] > .5: out.append("investigate causes of absence (wellbeing, conflict, role fit)")
    if z["performance_rating"] < -.5: out.append("set structured performance-improvement plans with support")
    if z["performance_rating"] > .5: out.append("protect and recognise top performers; clarify career path")
    if z["tenure_years"] > .5: out.append("use as mentors / knowledge holders; maintain recognition")
    return "; ".join(out).capitalize() + "." if out else "Monitor with regular check-ins."


hi = prof[prof.risk_tier == "High"]
lo = prof[prof.risk_tier == "Low"]
fm = {"share": pct, "attrition_rate": pct, "employees": int}
ptab = prof[["segment", "employees", "share", "attrition_rate", "avg_performance", "avg_satisfaction", "avg_overtime", "avg_tenure", "risk_tier"]]
ptab.columns = ["Segment", "N", "Share", "Attrition", "Perf.", "Satisf.", "OT hrs", "Tenure", "Risk"]
ptab = ptab.assign(N=ptab.N.astype(int), Share=prof.share.map(pct), Attrition=prof.attrition_rate.map(pct))
dtab = dept[["department", "employees", "attrition_rate", "avg_performance", "avg_satisfaction", "share_in_high_risk", "dominant_segment"]]
dtab.columns = ["Department", "N", "Attrition", "Perf.", "Satisf.", "% in high-risk segments", "Dominant segment"]
dtab = dtab.assign(Attrition=dept.attrition_rate.map(pct), **{"% in high-risk segments": dept.share_in_high_risk.map(pct)})
pftab = perf.assign(attrition_rate=perf.attrition_rate.map(pct)); pftab.columns = ["Performance group", "N", "Attrition", "Avg satisfaction"]
rtab = ret.assign(employees=ret.employees.astype(int), attrition_rate=ret.attrition_rate.map(pct))
rtab.columns = ["Risk tier", "N", "Attrition", "Avg satisfaction", "Avg overtime hrs"]
ktab = ksel.assign(inertia=ksel.inertia.round(0).astype(int)).round(3)
ktab.columns = ["k", "Inertia", "K-Means silhouette", "Davies-Bouldin", "Ward silhouette"]
img = lambda f, cap: f"![{cap}](../outputs/figures/{f})\n\n*{cap}*\n"

segnames = ", ".join(f"**{s.split(':')[0]}** ({s.split(': ', 1)[1]})" for s in prof.segment)
worst = hi.iloc[0]
hp_txt = (f"{R['hp_in_high_risk']} employees rated 4.0 or above sit in a high-risk segment: "
          "a costly flight risk because they are the people the company can least afford to lose.")
top_dept = dept.iloc[0]

report = f"""---
title: "Employee Workforce Segmentation Report"
subtitle: "K-Means, Hierarchical Clustering and PCA on {R['n']:,} employees"
---

# 1. Executive summary

This project segments **{R['n']:,} employees** into **{R['k']} workforce groups** using {len(R['features'])} behavioural, performance and
compensation features. K-Means and Ward hierarchical clustering were run independently and agree almost perfectly
(Adjusted Rand Index = {R['ari']:.2f}), which indicates a stable structure. Principal Component Analysis (PCA) was used to reduce
dimensions and visualise the groups.

Key findings:

- Overall attrition is **{pct(R['overall_attrition'])}**, but it is highly concentrated. **{len(hi)} segments** are high-risk
  ({int(hi.employees.sum()):,} employees, {pct(hi.employees.sum() / R['n'])} of the workforce) with attrition of
  {pct(hi.attrition_rate.min())} to {pct(hi.attrition_rate.max())}.
- The riskiest segment is **{worst.segment}**: {pct(worst.attrition_rate)} attrition ({worst.risk_ratio:.1f}x the company average).
- {hp_txt}
- **{top_dept.department}** has the largest share of staff in high-risk segments ({pct(top_dept.share_in_high_risk)}).
- Low-risk segments ({', '.join(s.split(':')[0] for s in lo.segment)}) have attrition of only {pct(lo.attrition_rate.min())} to {pct(lo.attrition_rate.max())}.

# 2. Data and preparation

The dataset (`data/employee_data.csv`) contains one row per employee: age, tenure, monthly salary, performance rating (1-5),
satisfaction, engagement and work-life balance (1-5), training hours, monthly overtime, absenteeism days, promotions in 5 years, years since
last promotion, department, and an attrition flag.

> **Note on data:** no dataset was supplied with the assignment, so a synthetic dataset was generated with `src/generate_data.py`
> (seeded, reproducible). The pipeline runs unchanged on a real HR export with the same columns.

Clustering used the {len(R['features'])} numeric features, standardised (z-score). **Department and attrition were excluded from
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

{md_table(ktab)}
Silhouette peaks at **k = {R['k']}** ({R['km_sil']:.3f}), and Davies-Bouldin is lowest there ({R['km_db']:.2f}), so k = {R['k']} was selected.

{img('01_choose_k.png', 'Figure 1: Elbow and silhouette analysis')}

# 5. K-Means segments

Segments: {segnames}.

{md_table(ptab)}
Names are generated automatically from the two features where each segment deviates most from the company average.

{img('06_segment_heatmap.png', 'Figure 2: Standardised segment profiles (red = above average, blue = below)')}

# 6. Hierarchical clustering and comparison

{img('02_dendrogram.png', 'Figure 3: Ward dendrogram (truncated)')}

Cutting the dendrogram at k = {R['k']} gives a silhouette of {R['hc_sil']:.3f} versus {R['km_sil']:.3f} for K-Means. The Adjusted Rand Index
between the two solutions is **{R['ari']:.3f}** and {pct(R['agreement'])} of employees land in matching groups, so both methods find
essentially the same structure. Hierarchical clustering adds a view of how groups merge (useful if the company wants coarser or finer tiers); K-Means is
faster and easier to apply to new employees.

# 7. PCA: dimensionality reduction and visualisation

The first two principal components explain **{pct(R['cum'][1])}** of variance and {R['n90']} components are needed for 90%.
See the separate *PCA Summary* for loadings and interpretation.

{img('04_pca_clusters.png', 'Figure 4: Employee segments projected onto PC1 and PC2')}

# 8. Analysis

## 8.1 High-risk employee clusters

{md_table(prof[prof.risk_tier == 'High'][['segment', 'employees', 'attrition_rate', 'risk_ratio']].rename(columns={'segment': 'Segment', 'employees': 'N', 'attrition_rate': 'Attrition', 'risk_ratio': 'Risk ratio'}), {'N': int, 'Attrition': pct, 'Risk ratio': lambda v: f'{v:.1f}x'})}
A segment is **High** risk if its attrition is at least 1.3x the company average, **Low** if at most 0.8x, otherwise Medium.

{img('07_attrition_by_segment.png', 'Figure 5: Attrition by segment')}

## 8.2 Department-level workforce segments

{md_table(dtab)}
{img('08_department_mix.png', 'Figure 6: Segment composition of each department')}

## 8.3 Performance groups

{md_table(pftab, {'N': int, 'Avg satisfaction': lambda v: f'{v:.2f}'})}
Attrition is not simply a "low performer" problem. Both the lowest- and highest-rated groups leave more than the core group,
but for different reasons: low performers show disengagement and absence, while high performers in high-risk segments are driven by overload.

{img('09_performance_by_segment.png', 'Figure 7: Performance mix inside each segment')}

## 8.4 Retention-risk groups

{md_table(rtab, {'N': int, 'Avg satisfaction': lambda v: f'{v:.2f}', 'Avg overtime hrs': lambda v: f'{v:.1f}'})}
{hp_txt}

# 9. Recommendations

{chr(10).join(f"- **{r.segment}** ({r.risk_tier} risk, {pct(r.attrition_rate)} attrition): {advice(r.segment)}" for r in prof.itertuples())}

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
"""
(REP / "Employee_Segmentation_Report.md").write_text(report)

# --------------------------------------------------------------- PCA summary
ltab = load.round(2).reset_index().rename(columns={"index": "Feature"})
tops = []
for pc in ["PC1", "PC2", "PC3"]:
    s = load[pc].sort_values(key=abs, ascending=False).head(4)
    tops.append(f"- **{pc}** ({pct(var.explained_variance_ratio[int(pc[2]) - 1])}): " +
                ", ".join(f"{i} ({v:+.2f})" for i, v in s.items()))
vtab = var.head(6).assign(explained_variance_ratio=var.explained_variance_ratio.head(6).map(pct), cumulative=var.cumulative.head(6).map(pct))
vtab.columns = ["Component", "Explained variance", "Cumulative"]
pca_md = f"""---
title: "PCA Summary"
subtitle: "Dimensionality reduction of the employee feature space"
---

# Purpose
Reduce {len(R['features'])} standardised features to a small number of components so employee groups can be visualised and interpreted.

# Variance explained
{md_table(vtab)}
- The first two components capture **{pct(R['cum'][1])}** of variance (enough for a faithful 2-D map); three capture {pct(R['cum'][2])}.
- {R['n90']} components are needed to retain 90%, so the data has a moderately high intrinsic dimension: the segments are
  separated by several independent factors, not one.

{img('03_pca_scree.png', 'Scree plot')}

# What the components mean (largest loadings)
{chr(10).join(tops)}

{md_table(ltab)}
{img('05_pca_loadings.png', 'Loadings heatmap')}

# Cluster separation in PCA space
{img('04_pca_clusters.png', 'K-Means and hierarchical clusters on PC1/PC2')}

Both clustering methods give visually near-identical partitions (ARI = {R['ari']:.2f}). Clusters were fitted on all standardised features;
PCA is used here only for **visualisation and interpretation**, which avoids losing information by clustering on a truncated space.

# Takeaways
- **PC1 is an engagement / well-being axis** (satisfaction, engagement, work-life balance up; absenteeism down), **PC2 is a career-stage axis**
  (age, tenure, pay) and **PC3 is a workload-and-performance axis** (overtime, performance rating). Segments differ along these three independent factors.
- 2-D projection is a good summary but hides about {pct(1 - R['cum'][1])} of variance; use the full-feature profiles for decisions.
"""
(REP / "PCA_Summary.md").write_text(pca_md)

for name in ["Employee_Segmentation_Report", "PCA_Summary"]:
    cmd = ["pandoc", f"{name}.md", "-o", f"{name}.docx"] + (["--toc", "--toc-depth=2"] if "Report" in name else [])
    subprocess.run(cmd, cwd=REP, check=True)

# --------------------------------------------------------------- dashboard
b64 = lambda f: base64.b64encode((FIG / f).read_bytes()).decode()
def html_table(d, risk_col=None):
    d = d.copy()
    head = "".join(f"<th>{c}</th>" for c in d.columns)
    body = ""
    for r in d.itertuples(index=False):
        body += "<tr>" + "".join(f"<td class='{str(v).lower()}'>{v}</td>" if risk_col and d.columns[i] == risk_col else f"<td>{v}</td>" for i, v in enumerate(r)) + "</tr>"
    return f"<div class='scroll'><table><tr>{head}</tr>{body}</table></div>"

cards = [("Employees", f"{R['n']:,}"), ("Attrition", pct(R['overall_attrition'])), ("Segments (k)", R['k']),
         ("Silhouette", f"{R['km_sil']:.2f}"), ("PC1+PC2 variance", pct(R['cum'][1])), ("High-risk staff", f"{int(hi.employees.sum()):,}")]
figs = [("07_attrition_by_segment.png", "Attrition by segment"), ("04_pca_clusters.png", "PCA employee map"),
        ("06_segment_heatmap.png", "Segment profiles"), ("08_department_mix.png", "Department mix"),
        ("09_performance_by_segment.png", "Performance groups"), ("02_dendrogram.png", "Hierarchical dendrogram"),
        ("01_choose_k.png", "Choosing k"), ("03_pca_scree.png", "PCA scree")]
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Workforce Analytics Dashboard</title><style>
:root{{--bg:#f6f7f9;--card:#fff;--tx:#1d2430;--mu:#667085;--bd:#e3e6ea;--hi:#fde2e1;--me:#fff1d6;--lo:#dcf3ee}}
@media(prefers-color-scheme:dark){{:root{{--bg:#12151a;--card:#1b2028;--tx:#e8eaee;--mu:#9aa3b2;--bd:#2c333d;--hi:#5a2422;--me:#5a4416;--lo:#17463f}}}}
body{{margin:0;font-family:system-ui,Arial,sans-serif;background:var(--bg);color:var(--tx)}}
header{{padding:20px 28px}}h1{{margin:0;font-size:22px}}p.s{{color:var(--mu);margin:4px 0 0}}
main{{padding:0 28px 28px;max-width:1300px;margin:auto}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}}
.card,.box{{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px}}
.card b{{display:block;font-size:24px}}.card span{{color:var(--mu);font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:14px;margin-bottom:18px}}
.box img{{max-width:100%}}h2{{font-size:15px;margin:0 0 8px}}.scroll{{overflow-x:auto}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:6px 8px;border-bottom:1px solid var(--bd);text-align:left;white-space:nowrap}}
td.high{{background:var(--hi)}}td.medium{{background:var(--me)}}td.low{{background:var(--lo)}}
</style></head><body><header><h1>Workforce Analytics Dashboard</h1><p class="s">Employee segmentation: K-Means, Hierarchical Clustering and PCA</p></header><main>
<div class="cards">{''.join(f"<div class='card'><b>{v}</b><span>{k}</span></div>" for k, v in cards)}</div>
<div class="box" style="margin-bottom:14px"><h2>Segment summary and retention risk</h2>{html_table(ptab, 'Risk')}</div>
<div class="grid">{''.join(f"<div class='box'><h2>{t}</h2><img alt='{t}' src='data:image/png;base64,{b64(f)}'></div>" for f, t in figs[:4])}</div>
<div class="grid"><div class="box"><h2>Department-level view</h2>{html_table(dtab)}</div>
<div class="box"><h2>Performance groups</h2>{html_table(pftab)}<h2 style="margin-top:14px">Retention-risk groups</h2>{html_table(rtab, 'Risk tier')}</div></div>
<div class="grid">{''.join(f"<div class='box'><h2>{t}</h2><img alt='{t}' src='data:image/png;base64,{b64(f)}'></div>" for f, t in figs[4:])}</div>
</main></body></html>"""
(ROOT / "dashboard" / "index.html").write_text(html)
print("Built report, PCA summary (md+docx) and dashboard.")
