# ================================================================
# McDonald's Segmentation – Step 5: Extracting Segments (Python)
# Equivalent to R code using flexclust / flexmix
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.utils import resample
import statsmodels.api as sm

# ------------------------------------------------
# Step 0: Load the prepared McDonald's dataset
# ------------------------------------------------
mcdonalds = pd.read_csv("mcdonalds.csv")
MD_x = (mcdonalds.iloc[:, 0:11] == "Yes").astype(int)

print("Data shape:", MD_x.shape)
print("Preview:\n", MD_x.head(), "\n")

# ================================================================
# PART 1 — STANDARD K-MEANS (2 to 8 clusters)
# ================================================================
inertia_values = []
k_values = range(2, 9)

for k in k_values:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=1234)
    kmeans.fit(MD_x)
    inertia_values.append(kmeans.inertia_)

# Scree Plot (Sum of within-cluster distances)
plt.figure(figsize=(6, 4))
plt.plot(k_values, inertia_values, marker='o')
plt.xlabel("Number of clusters")
plt.ylabel("Within-cluster sum of squares")
plt.title("Scree Plot – K-Means Clustering")
plt.grid(True)
plt.tight_layout()
plt.show()

# ================================================================
# PART 2 — BOOTSTRAP GLOBAL STABILITY (Adjusted Rand Index)
# ================================================================
def bootstrap_stability(data, k, nboot=100):
    """Returns list of ARI values across bootstrap resamples."""
    ari_scores = []
    ref_model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(data)
    ref_labels = ref_model.labels_

    for i in range(nboot):
        sample = resample(data, replace=True, random_state=i)
        km = KMeans(n_clusters=k, n_init=10, random_state=i).fit(sample)
        # match on overlapping samples
        overlap_idx = sample.index.intersection(data.index)
        if len(overlap_idx) > 0:
            ari = adjusted_rand_score(ref_labels[overlap_idx], km.labels_[:len(overlap_idx)])
            ari_scores.append(ari)
    return ari_scores


stability_results = {k: bootstrap_stability(MD_x, k, nboot=50) for k in k_values}

# Boxplot of stability
plt.figure(figsize=(7, 5))
sns.boxplot(data=pd.DataFrame(stability_results))
plt.xlabel("Number of clusters (segments)")
plt.ylabel("Adjusted Rand Index (stability)")
plt.title("Global Stability Across Bootstrap Samples")
plt.tight_layout()
plt.show()

# ================================================================
# PART 3 — CHOOSE OPTIMAL CLUSTER NUMBER (4)
# ================================================================
k_opt = 4
km_final = KMeans(n_clusters=k_opt, n_init=10, random_state=1234).fit(MD_x)
mcdonalds["Segment_KMeans"] = km_final.labels_

# Plot segment means (Histogram-like)
plt.figure(figsize=(10, 5))
sns.heatmap(MD_x.groupby(mcdonalds["Segment_KMeans"]).mean(), cmap="coolwarm", annot=True)
plt.title("Average Attribute Ratings per Segment (K-Means, k=4)")
plt.tight_layout()
plt.show()

# ================================================================
# PART 4 — FINITE MIXTURE OF BINARY DISTRIBUTIONS
# (Gaussian Mixture approximation)
# ================================================================
gm_results = []
for k in k_values:
    gm = GaussianMixture(n_components=k, n_init=10, random_state=1234)
    gm.fit(MD_x)
    gm_results.append({
        "k": k,
        "logLik": gm.score(MD_x) * len(MD_x),
        "AIC": gm.aic(MD_x),
        "BIC": gm.bic(MD_x)
    })

info_df = pd.DataFrame(gm_results)
print("\nInformation Criteria for Mixture Models:\n", info_df)

plt.figure(figsize=(7, 5))
plt.plot(info_df["k"], info_df["AIC"], label="AIC")
plt.plot(info_df["k"], info_df["BIC"], label="BIC")
plt.xlabel("Number of components")
plt.ylabel("Information Criterion Value")
plt.title("Mixture Model Selection (AIC / BIC)")
plt.legend()
plt.tight_layout()
plt.show()

# Choose 4-component mixture model
gm4 = GaussianMixture(n_components=4, n_init=10, random_state=1234)
gm4.fit(MD_x)
mcdonalds["Segment_Mixture"] = gm4.predict(MD_x)

ct = pd.crosstab(
    mcdonalds["Segment_KMeans"],
    mcdonalds["Segment_Mixture"],
    rownames=["KMeans"], colnames=["Mixture"]
)
print("\nCross-tabulation of K-Means vs Mixture Segments:\n", ct, "\n")

# ================================================================
# PART 5 — MIXTURE OF REGRESSIONS (2 components)
# ================================================================
# Convert LIKE to numeric scale
like_map = {
    "I hate it!": -5, "-4": -4, "-3": -3, "-2": -2, "-1": -1,
    "0": 0, "+1": 1, "+2": 2, "+3": 3, "+4": 4, "I love it!": 5
}
mcdonalds["Like.n"] = mcdonalds["Like"].map(like_map)

# Regression formula equivalent
X = sm.add_constant(MD_x)
y = mcdonalds["Like.n"]

# Gaussian mixture regression (fit 2 segments)
gm_reg = GaussianMixture(n_components=2, n_init=10, random_state=1234)
gm_reg.fit(np.column_stack((y, X)))
segments = gm_reg.predict(np.column_stack((y, X)))

mcdonalds["Segment_RegMix"] = segments

# Fit OLS models per mixture component
models = {}
for s in sorted(mcdonalds["Segment_RegMix"].unique()):
    subset = mcdonalds[mcdonalds["Segment_RegMix"] == s]
    mod = sm.OLS(subset["Like.n"], sm.add_constant(subset.iloc[:, 0:11])).fit()
    models[s] = mod
    print(f"\n===== Regression for Segment {s+1} =====")
    print(mod.summary())

# Visualize coefficients
coef_df = pd.concat(
    [pd.DataFrame({
        "Variable": mod.params.index[1:],
        "Estimate": mod.params.values[1:],
        "Segment": f"Segment {s+1}"
    }) for s, mod in models.items()]
)

plt.figure(figsize=(9, 5))
sns.barplot(data=coef_df, x="Variable", y="Estimate", hue="Segment")
plt.xticks(rotation=45, ha='right')
plt.axhline(0, color='black', linewidth=1)
plt.title("Regression Coefficients by Segment (Mixture of Regressions)")
plt.tight_layout()
plt.show()
