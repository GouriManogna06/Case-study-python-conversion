# ================================================
# McDonald's Segmentation Analysis (Python version)
# ================================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

# =====================
# Step 1. Load the data
# =====================
# Make sure mcdonalds.csv is in the same folder
mcdonalds = pd.read_csv("mcdonalds.csv")

# Display first few rows
print("First few rows of the dataset:\n", mcdonalds.head(), "\n")

# ================================
# Step 2. Prepare the binary matrix
# ================================
# Select the first 11 columns (segmentation variables)
MD_x = mcdonalds.iloc[:, 0:11]

# Convert "Yes"/"No" to binary (1/0)
MD_x = (MD_x == "Yes").astype(int)

# Show the average (mean) for each attribute
mean_values = MD_x.mean().round(2)
print("Average perception values:\n", mean_values, "\n")

# ============================
# Step 3. Principal Components
# ============================
# We’ll use unstandardized data (binary, 0/1)
pca = PCA()
MD_pca = pca.fit(MD_x)

# Show explained variance
explained_var = np.round(pca.explained_variance_ratio_, 4)
cum_var = np.cumsum(explained_var)
pca_summary = pd.DataFrame({
    'PC': [f"PC{i+1}" for i in range(len(explained_var))],
    'Std Dev': np.round(pca.singular_values_ / np.sqrt(MD_x.shape[0] - 1), 4),
    'Prop Var': explained_var,
    'Cum Var': cum_var
})
print("PCA Summary:\n", pca_summary, "\n")

# ===============================
# Step 4. Print PCA loadings table
# ===============================
loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f"PC{i+1}" for i in range(len(explained_var))],
    index=MD_x.columns
)
print("PCA Loadings (rotation matrix):\n", loadings.round(3), "\n")

# ============================
# Step 5. Plot perceptual map
# ============================
# Project data into the first two PCs
scores = pca.transform(MD_x)

plt.figure(figsize=(8, 7))
plt.scatter(scores[:, 0], scores[:, 1], color='grey', alpha=0.5)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Perceptual Map of McDonald's Attributes (PCA)")

# Add arrows (loadings) for variables
for i, var in enumerate(MD_x.columns):
    plt.arrow(0, 0,
              loadings.iloc[i, 0] * 3,  # scale arrows for visibility
              loadings.iloc[i, 1] * 3,
              color='r', alpha=0.6, head_width=0.05)
    plt.text(loadings.iloc[i, 0] * 3.2,
             loadings.iloc[i, 1] * 3.2,
             var, color='black', ha='center', va='center')

plt.grid(True)
plt.tight_layout()
plt.show()
