# ============================================================
# McDonald's Segmentation – Step 6: Profiling Segments
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from sklearn.preprocessing import StandardScaler
import joblib

# ------------------------------------------------------------
# Step 0 – Load previous segmentation results (Step 5 output)
# ------------------------------------------------------------
# Re-run or load the same data from previous steps
mcdonalds = pd.read_csv("mcdonalds.csv")
MD_x = (mcdonalds.iloc[:, 0:11] == "Yes").astype(int)

# If you already created KMeans clusters before, you can re-load them
# Or recompute here to ensure reproducibility
from sklearn.cluster import KMeans
k_opt = 4
km_final = KMeans(n_clusters=k_opt, n_init=10, random_state=1234).fit(MD_x)
mcdonalds["Segment_KMeans"] = km_final.labels_

# ------------------------------------------------------------
# Step 1 – Hierarchical clustering of variables (attributes)
# ------------------------------------------------------------
# Compute distance matrix between variables (transposed)
from scipy.spatial.distance import pdist, squareform

dist_matrix = pdist(MD_x.T, metric='euclidean')
linkage_matrix = linkage(dist_matrix, method='ward')

# Determine variable order for plotting
order = leaves_list(linkage_matrix)
ordered_vars = MD_x.columns[order]

# Optional: plot dendrogram (for understanding variable similarity)
plt.figure(figsize=(6, 3))
dendrogram(linkage_matrix, labels=MD_x.columns, leaf_rotation=90)
plt.title("Hierarchical Clustering of Attributes")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Step 2 – Segment profile plot
# ------------------------------------------------------------
segment_profiles = MD_x.groupby(mcdonalds["Segment_KMeans"]).mean()
segment_profiles = segment_profiles[ordered_vars]  # reorder columns

# Plot segment profile (heatmap form)
plt.figure(figsize=(9, 6))
sns.heatmap(segment_profiles.T, cmap="coolwarm", annot=True, cbar_kws={'label': 'Mean (0–1)'})
plt.title("Segment Profile Plot – McDonald's Attributes (k=4)")
plt.xlabel("Cluster (Segment)")
plt.ylabel("Attribute (ordered by similarity)")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# Step 3 – Segment separation plot using PCA projection
# ------------------------------------------------------------
pca = PCA(n_components=2)
scores = pca.fit_transform(MD_x)

plt.figure(figsize=(7, 6))
sns.scatterplot(
    x=scores[:, 0],
    y=scores[:, 1],
    hue=mcdonalds["Segment_KMeans"].astype(str),
    palette="tab10",
    alpha=0.7
)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Segment Separation Plot (K-Means in PCA space)")

# Draw attribute loadings (arrows)
loadings = pca.components_.T
for i, var in enumerate(MD_x.columns):
    plt.arrow(0, 0, loadings[i, 0]*3, loadings[i, 1]*3, color='red', alpha=0.5, head_width=0.05)
    plt.text(loadings[i, 0]*3.2, loadings[i, 1]*3.2, var, color='black', ha='center', va='center', fontsize=8)

plt.grid(True)
plt.tight_layout()
plt.show()
