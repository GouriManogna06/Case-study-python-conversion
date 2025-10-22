# ===============================================================
# McDonald's Segmentation – Step 7: Describing Segments
# ===============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.mosaicplot import mosaic
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------
# Step 0 – Load Data and Segment Assignments
# ---------------------------------------------------------------
# Load McDonald's data and segment memberships
mcdonalds = pd.read_csv("mcdonalds.csv")
MD_x = (mcdonalds.iloc[:, 0:11] == "Yes").astype(int)

# Recreate KMeans segments (4 clusters)
from sklearn.cluster import KMeans
k_opt = 4
km_final = KMeans(n_clusters=k_opt, n_init=10, random_state=1234).fit(MD_x)
mcdonalds["Segment"] = km_final.labels_ + 1  # make 1-based like R

print("Segment distribution:\n", mcdonalds["Segment"].value_counts(), "\n")

# ---------------------------------------------------------------
# Step 1 – Mosaic Plot: Segment vs Like (Love/Hate)
# ---------------------------------------------------------------
# Ensure "Like" variable exists and is categorical
if "Like" in mcdonalds.columns:
    crosstab_like = pd.crosstab(mcdonalds["Segment"], mcdonalds["Like"])
    plt.figure(figsize=(8, 6))
    mosaic(crosstab_like.stack(), title='', labelizer=lambda k: '')
    plt.xlabel("Segment number")
    plt.ylabel("Love / Hate McDonald's")
    plt.title("Mosaic Plot – Segment vs Like")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ 'Like' column not found in dataset!")

# ---------------------------------------------------------------
# Step 2 – Mosaic Plot: Segment vs Gender
# ---------------------------------------------------------------
if "Gender" in mcdonalds.columns:
    crosstab_gender = pd.crosstab(mcdonalds["Segment"], mcdonalds["Gender"])
    plt.figure(figsize=(8, 6))
    mosaic(crosstab_gender.stack(), title='', labelizer=lambda k: '')
    plt.xlabel("Segment number")
    plt.ylabel("Gender")
    plt.title("Mosaic Plot – Segment vs Gender")
    plt.tight_layout()
    plt.show()
else:
    print("⚠️ 'Gender' column not found in dataset!")

# ---------------------------------------------------------------
# Step 3 – Conditional Inference Tree (ctree equivalent)
# ---------------------------------------------------------------
# Convert LIKE to numeric scale (if not done already)
like_map = {
    "I hate it!": -5, "-4": -4, "-3": -3, "-2": -2, "-1": -1,
    "0": 0, "+1": 1, "+2": 2, "+3": 3, "+4": 4, "I love it!": 5
}
if "Like" in mcdonalds.columns:
    mcdonalds["Like.n"] = mcdonalds["Like"].map(like_map)

# Prepare data for tree model
features = ["Like.n", "Age", "VisitFrequency", "Gender"]
existing_features = [f for f in features if f in mcdonalds.columns]

# Encode categorical features numerically
le_dict = {}
for col in existing_features:
    if mcdonalds[col].dtype == 'object':
        le = LabelEncoder()
        mcdonalds[col] = le.fit_transform(mcdonalds[col].astype(str))
        le_dict[col] = le

# Target: membership in Segment 3 (as boolean like R’s factor(k4==3))
y = (mcdonalds["Segment"] == 3).astype(int)
X = mcdonalds[existing_features]

# Fit decision tree classifier (ctree equivalent)
tree = DecisionTreeClassifier(max_depth=4, random_state=1234)
tree.fit(X, y)

# Visualize the tree
plt.figure(figsize=(12, 7))
plot_tree(
    tree,
    feature_names=existing_features,
    class_names=["Not Segment 3", "Segment 3"],
    filled=True,
    rounded=True
)
plt.title("Conditional Inference Tree (Segment 3 Membership)")
plt.tight_layout()
plt.show()

# Display simple textual interpretation
importances = pd.Series(tree.feature_importances_, index=existing_features)
print("\nFeature importances for predicting Segment 3 membership:\n")
print(importances.sort_values(ascending=False).round(3))
