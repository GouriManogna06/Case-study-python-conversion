# ==========================================================
# McDonald's Segmentation – Step 8: Selecting Target Segments
# ==========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# ----------------------------------------------------------
# Step 0 — Load dataset and assign 4-segment KMeans solution
# ----------------------------------------------------------
mcdonalds = pd.read_csv("mcdonalds.csv")

# Convert the first 11 Yes/No attributes into binary (0/1)
MD_x = (mcdonalds.iloc[:, 0:11] == "Yes").astype(int)

# Recreate or reuse 4-segment solution
k_opt = 4
km_final = KMeans(n_clusters=k_opt, n_init=10, random_state=1234).fit(MD_x)
mcdonalds["Segment"] = km_final.labels_ + 1  # make 1-based (1,2,3,4 like R)

# ----------------------------------------------------------
# Step 1 — Prepare numeric descriptor variables
# ----------------------------------------------------------
# Convert VisitFrequency to numeric (assigning order manually if categorical)
if mcdonalds["VisitFrequency"].dtype == "object":
    visit_map = {
        "Once a week or more": 5,
        "2–3 times a month": 4,
        "Once a month": 3,
        "Every 2–3 months": 2,
        "Less often": 1
    }
    mcdonalds["VisitFreqNum"] = mcdonalds["VisitFrequency"].map(visit_map)
else:
    mcdonalds["VisitFreqNum"] = mcdonalds["VisitFrequency"]

# Convert Like to numeric scale if not already done
like_map = {
    "I hate it!": -5, "-4": -4, "-3": -3, "-2": -2, "-1": -1,
    "0": 0, "+1": 1, "+2": 2, "+3": 3, "+4": 4, "I love it!": 5
}
if "Like.n" not in mcdonalds.columns:
    if "Like" in mcdonalds.columns:
        mcdonalds["Like.n"] = mcdonalds["Like"].map(like_map)
    else:
        raise ValueError("Column 'Like' or 'Like.n' missing from dataset.")

# Convert Gender to numeric (1=Female, 0=Male)
mcdonalds["FemaleNum"] = (mcdonalds["Gender"].astype(str).str.lower() == "female").astype(int)

# ----------------------------------------------------------
# Step 2 — Compute mean descriptor values per segment
# ----------------------------------------------------------
visit_means = mcdonalds.groupby("Segment")["VisitFreqNum"].mean()
like_means = mcdonalds.groupby("Segment")["Like.n"].mean()
female_means = mcdonalds.groupby("Segment")["FemaleNum"].mean()

summary_df = pd.DataFrame({
    "Segment": visit_means.index,
    "VisitMean": visit_means.values,
    "LikeMean": like_means.values,
    "FemalePct": female_means.values
})

print("Segment summary statistics:\n")
print(summary_df.round(3))
print()

# ----------------------------------------------------------
# Step 3 — Create Segment Evaluation (Bubble) Plot
# ----------------------------------------------------------
plt.figure(figsize=(8, 6))
plt.scatter(
    summary_df["VisitMean"],
    summary_df["LikeMean"],
    s=1000 * summary_df["FemalePct"],  # bubble size scaled by female %
    alpha=0.5,
    color="skyblue",
    edgecolor="black"
)
for i, row in summary_df.iterrows():
    plt.text(row["VisitMean"], row["LikeMean"], str(int(row["Segment"])),
             fontsize=12, ha="center", va="center")

plt.xlim(2, 4.5)
plt.ylim(-3, 3)
plt.xlabel("Average Visit Frequency")
plt.ylabel("Average Liking of McDonald's (Like.n)")
plt.title("Segment Evaluation Plot – McDonald's Market Segments")
plt.grid(True)
plt.tight_layout()
plt.show()

print("✅ Segment evaluation plot generated successfully.")
