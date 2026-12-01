"""Employee Workforce Segmentation: K-Means, Hierarchical Clustering, PCA and segment analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

FEATURES = ["age", "tenure_years", "monthly_salary_k", "performance_rating", "satisfaction_score",
            "engagement_score", "training_hours", "overtime_hours_month", "absenteeism_days",
            "promotions_last_5y", "work_life_balance", "years_since_promotion"]
NICE = {"age": ("Younger", "Older"), "tenure_years": ("Short tenure", "Long tenure"),
        "monthly_salary_k": ("Low pay", "High pay"), "performance_rating": ("Low performance", "High performance"),
        "satisfaction_score": ("Low satisfaction", "High satisfaction"),
        "engagement_score": ("Low engagement", "High engagement"),
        "training_hours": ("Little training", "Heavy training"),
        "overtime_hours_month": ("Low overtime", "High overtime"),
        "absenteeism_days": ("Low absence", "High absence"), "promotions_last_5y": ("Few promotions", "Many promotions"),
        "work_life_balance": ("Poor work-life balance", "Good work-life balance"),
        "years_since_promotion": ("Recently promoted", "Long since promotion")}

df = pd.read_csv(ROOT / "data" / "employee_data.csv")
X = StandardScaler().fit_transform(df[FEATURES])

# ---------------------------------------------------------------- choose k
ks = list(range(2, 9))
sel = []
for k in ks:
    km = KMeans(k, n_init=20, random_state=SEED).fit(X)
    hc = AgglomerativeClustering(k, linkage="ward").fit(X)
    sel.append({"k": k, "inertia": km.inertia_, "km_silhouette": silhouette_score(X, km.labels_),
                "km_davies_bouldin": davies_bouldin_score(X, km.labels_),
                "hc_silhouette": silhouette_score(X, hc.labels_)})
sel = pd.DataFrame(sel)
K = int(sel[sel.k.between(3, 6)].sort_values("km_silhouette", ascending=False).iloc[0]["k"])
sel.to_csv(OUT / "k_selection.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(sel.k, sel.inertia, "o-"); ax[0].axvline(K, ls="--", c="grey")
ax[0].set(title="Elbow method (K-Means inertia)", xlabel="k", ylabel="Inertia")
ax[1].plot(sel.k, sel.km_silhouette, "o-", label="K-Means"); ax[1].plot(sel.k, sel.hc_silhouette, "s-", label="Ward")
ax[1].axvline(K, ls="--", c="grey"); ax[1].legend()
ax[1].set(title="Silhouette score", xlabel="k", ylabel="Silhouette")
plt.tight_layout(); plt.savefig(FIG / "01_choose_k.png"); plt.close()

# ---------------------------------------------------------------- clustering
km = KMeans(K, n_init=50, random_state=SEED).fit(X)
Z = linkage(X, method="ward")
hc = AgglomerativeClustering(K, linkage="ward").fit(X)
df["kmeans_cluster"], df["hier_cluster"] = km.labels_, hc.labels_
ari = adjusted_rand_score(km.labels_, hc.labels_)
cm = pd.crosstab(df.kmeans_cluster, df.hier_cluster)
agreement = cm.max(axis=1).sum() / len(df)  # share of K-Means members in their best-matching HC cluster

fig, ax = plt.subplots(figsize=(10, 4))
dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-(K - 1), 2], no_labels=True)
ax.axhline(Z[-(K - 1), 2] * 0.999, ls="--", c="grey")
ax.set(title=f"Ward dendrogram (truncated; cut gives k={K})", ylabel="Distance")
plt.tight_layout(); plt.savefig(FIG / "02_dendrogram.png"); plt.close()

# ---------------------------------------------------------------- PCA
pca_full = PCA(random_state=SEED).fit(X)
evr, cum = pca_full.explained_variance_ratio_, np.cumsum(pca_full.explained_variance_ratio_)
n90 = int(np.argmax(cum >= 0.90) + 1)
pca = PCA(n_components=2, random_state=SEED); P = pca.fit_transform(X)
df["PC1"], df["PC2"] = P[:, 0], P[:, 1]
load = pd.DataFrame(pca_full.components_[:3].T, index=FEATURES, columns=["PC1", "PC2", "PC3"])
load.round(3).to_csv(OUT / "pca_loadings.csv")
pd.DataFrame({"component": [f"PC{i+1}" for i in range(len(evr))], "explained_variance_ratio": evr,
              "cumulative": cum}).to_csv(OUT / "pca_variance.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(range(1, len(evr) + 1), evr, alpha=.7, label="Individual"); ax.plot(range(1, len(evr) + 1), cum, "o-", c="C1", label="Cumulative")
ax.axhline(.9, ls=":", c="grey"); ax.legend(); ax.set(title="PCA scree plot", xlabel="Component", ylabel="Explained variance ratio")
plt.tight_layout(); plt.savefig(FIG / "03_pca_scree.png"); plt.close()

# ---------------------------------------------------------------- profiles & names
z = pd.DataFrame(X, columns=FEATURES); z["c"] = km.labels_
zprof = z.groupby("c")[FEATURES].mean()


def name_of(c):
    top = zprof.loc[c].abs().sort_values(ascending=False).index[:2]
    return " / ".join(NICE[f][int(zprof.loc[c, f] > 0)] for f in top)


names = {c: f"S{c}: {name_of(c)}" for c in range(K)}
df["segment"] = df.kmeans_cluster.map(names)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for a, col, title in zip(axs, ["kmeans_cluster", "hier_cluster"], ["K-Means", "Hierarchical (Ward)"]):
    for c in range(K):
        m = df[col] == c
        a.scatter(df.PC1[m], df.PC2[m], s=9, alpha=.6, label=(names[c] if col == "kmeans_cluster" else f"Cluster {c}"))
    a.set(title=f"{title} clusters in PCA space", xlabel=f"PC1 ({evr[0]:.1%})", ylabel=f"PC2 ({evr[1]:.1%})")
    a.legend(fontsize=6.5, markerscale=2)
plt.tight_layout(); plt.savefig(FIG / "04_pca_clusters.png"); plt.close()

fig, ax = plt.subplots(figsize=(6.5, 4.6))
im = ax.imshow(load.values, cmap="RdBu_r", vmin=-.6, vmax=.6, aspect="auto")
ax.set_xticks(range(3), load.columns); ax.set_yticks(range(len(FEATURES)), FEATURES)
for i in range(len(FEATURES)):
    for j in range(3):
        ax.text(j, i, f"{load.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im); ax.set_title("PCA loadings"); plt.tight_layout(); plt.savefig(FIG / "05_pca_loadings.png"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.6))
im = ax.imshow(zprof.values.T, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
ax.set_xticks(range(K), [f"S{c}" for c in range(K)]); ax.set_yticks(range(len(FEATURES)), FEATURES)
for i in range(len(FEATURES)):
    for j in range(K):
        ax.text(j, i, f"{zprof.values[j, i]:.1f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, label="z-score"); ax.set_title("Segment profiles (standardised means)")
plt.tight_layout(); plt.savefig(FIG / "06_segment_heatmap.png"); plt.close()

# ---------------------------------------------------------------- segment analysis
overall_attr = df.attrition.mean()
prof = df.groupby("segment").agg(employees=("employee_id", "count"), attrition_rate=("attrition", "mean"),
                                 avg_performance=("performance_rating", "mean"), avg_satisfaction=("satisfaction_score", "mean"),
                                 avg_overtime=("overtime_hours_month", "mean"), avg_tenure=("tenure_years", "mean"),
                                 avg_salary_k=("monthly_salary_k", "mean"), avg_absence=("absenteeism_days", "mean")).reset_index()
prof["share"] = prof.employees / len(df)
prof["risk_ratio"] = prof.attrition_rate / overall_attr
prof["risk_tier"] = np.where(prof.risk_ratio >= 1.3, "High", np.where(prof.risk_ratio <= 0.8, "Low", "Medium"))
prof = prof.sort_values("attrition_rate", ascending=False).reset_index(drop=True)
prof.round(3).to_csv(OUT / "segment_profiles.csv", index=False)
tier = dict(zip(prof.segment, prof.risk_tier))
df["risk_tier"] = df.segment.map(tier)

dept_mix = pd.crosstab(df.department, df.segment, normalize="index")
dept = df.groupby("department").agg(employees=("employee_id", "count"), attrition_rate=("attrition", "mean"),
                                    avg_performance=("performance_rating", "mean"), avg_satisfaction=("satisfaction_score", "mean")).reset_index()
dept["dominant_segment"] = dept.department.map(dept_mix.idxmax(axis=1))
dept["share_in_high_risk"] = dept.department.map(df.assign(h=df.risk_tier.eq("High")).groupby("department").h.mean())
dept = dept.sort_values("share_in_high_risk", ascending=False).round(3)
dept.to_csv(OUT / "department_summary.csv", index=False); dept_mix.round(3).to_csv(OUT / "department_segment_mix.csv")

df["performance_group"] = pd.cut(df.performance_rating, [0, 2.99, 3.99, 5.1], labels=["Low (<3)", "Core (3-3.9)", "High (4+)"])
perf = df.groupby("performance_group", observed=True).agg(employees=("employee_id", "count"), attrition_rate=("attrition", "mean"),
                                                         avg_satisfaction=("satisfaction_score", "mean")).reset_index().round(3)
perf_mix = pd.crosstab(df.segment, df.performance_group, normalize="index").round(3)
perf.to_csv(OUT / "performance_groups.csv", index=False); perf_mix.to_csv(OUT / "performance_by_segment.csv")
hp_risk = int(((df.performance_rating >= 4) & (df.risk_tier == "High")).sum())

ret = df.groupby("risk_tier").agg(employees=("employee_id", "count"), attrition_rate=("attrition", "mean"),
                                  avg_satisfaction=("satisfaction_score", "mean"), avg_overtime=("overtime_hours_month", "mean")).reindex(["High", "Medium", "Low"]).dropna().reset_index().round(3)
ret.to_csv(OUT / "retention_risk_groups.csv", index=False)

# figures: risk, department, performance
col = {"High": "#d62728", "Medium": "#ff9f1c", "Low": "#2a9d8f"}
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.barh([p[:42] for p in prof.segment][::-1], prof.attrition_rate[::-1] * 100, color=[col[t] for t in prof.risk_tier[::-1]])
ax.axvline(overall_attr * 100, ls="--", c="k"); ax.set(title="Attrition rate by segment (dashed = company average)", xlabel="% left")
plt.tight_layout(); plt.savefig(FIG / "07_attrition_by_segment.png"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.2)); bottom = np.zeros(len(dept_mix))
for s in sorted(dept_mix.columns):
    ax.bar(dept_mix.index, dept_mix[s] * 100, bottom=bottom, label=s[:36]); bottom += dept_mix[s].values * 100
ax.legend(fontsize=6, bbox_to_anchor=(1, 1)); ax.set(title="Segment mix by department", ylabel="% of department")
plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(FIG / "08_department_mix.png"); plt.close()

fig, ax = plt.subplots(figsize=(9, 4)); perf_mix.plot(kind="bar", stacked=True, ax=ax, colormap="viridis")
ax.set_xticklabels([s[:30] for s in perf_mix.index], rotation=25, ha="right"); ax.set(title="Performance groups within each segment", xlabel="", ylabel="Share")
ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "09_performance_by_segment.png"); plt.close()

# ---------------------------------------------------------------- save
df.drop(columns=["PC1", "PC2"]).assign(PC1=df.PC1.round(3), PC2=df.PC2.round(3)).to_csv(OUT / "employees_segmented.csv", index=False)
res = {"n": len(df), "k": K, "overall_attrition": overall_attr, "features": FEATURES, "names": names,
       "km_sil": float(silhouette_score(X, km.labels_)), "km_db": float(davies_bouldin_score(X, km.labels_)),
       "hc_sil": float(silhouette_score(X, hc.labels_)), "ari": float(ari), "agreement": float(agreement),
       "evr": evr.tolist(), "cum": cum.tolist(), "n90": n90, "hp_in_high_risk": hp_risk,
       "zprof": zprof.round(2).rename(index=names).to_dict("index")}
json.dump(res, open(OUT / "results.json", "w"), indent=2)
print(f"k={K}; KM silhouette={res['km_sil']:.3f}; HC silhouette={res['hc_sil']:.3f}; ARI={ari:.3f}; PCs for 90%={n90}")
print(prof[["segment", "employees", "attrition_rate", "avg_performance", "risk_tier"]].to_string())
