# WHOLESALE CUSTOMERS CLUSTERING

# Core libraries
import pandas as pd
import numpy as np

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing & ML
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load Dataset
df = pd.read_csv("Wholesale_customers_data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# 2. Standardize the Data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)
scaled_df = pd.DataFrame(scaled_data, columns=df.columns)

# 3. Elbow Method to find k
wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(scaled_df)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters (k)")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# 4. Silhouette Score Analysis
for k in range(2, 6):
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(scaled_df)
    score = silhouette_score(scaled_df, labels)
    print(f"k = {k}, Silhouette Score = {score:.3f}")

# 5. Apply Final KMeans Model
kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled_df)

print("\nClustered Data Sample:")
print(df.head())

# 6. PCA for Visualization
pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_df)

df['PCA1'] = pca_data[:, 0]
df['PCA2'] = pca_data[:, 1]

# 7. PCA Scatter Plot
plt.figure()
sns.scatterplot(
    x='PCA1',
    y='PCA2',
    hue='Cluster',
    palette='Set1',
    data=df
)
plt.title("Customer Segments (PCA Visualization)")
plt.show()

# 8. Cluster Summary
cluster_summary = df.groupby('Cluster').mean()
print("\nCluster Summary (Mean Values):")
print(cluster_summary)
