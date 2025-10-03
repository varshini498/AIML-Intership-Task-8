import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
import os 
warnings.filterwarnings('ignore')

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Output graphs will be saved in the '{OUTPUT_DIR}' folder.")
print("-" * 40)

try:
    df = pd.read_csv('Mall_Customers.csv')
except FileNotFoundError:
    print("Error: 'Mall_Customers.csv' not found. Please ensure the file is in the same directory.")
    exit()


print("--- Initial Data Snapshot ---")
print(df.head())
print(df.info())
print("\n")

df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Data preparation and scaling complete.")


wcss = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_) 

plt.figure(figsize=(10, 5))
plt.plot(k_range, wcss, marker='o', linestyle='--')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.grid(True)
plt.xticks(k_range)

plt.savefig(os.path.join(OUTPUT_DIR, 'elbow_method.png'))
plt.close() 

optimal_k = 5
print(f"\nOptimal K determined by the Elbow Method (visually) is chosen as: {optimal_k}")
kmeans = KMeans(n_clusters=optimal_k, init='k-means++', max_iter=300, n_init=10, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)

df['Cluster'] = cluster_labels
X_df = pd.DataFrame(X_scaled, columns=X.columns)
X_df['Cluster'] = cluster_labels

print(f"K-Means clustering with K={optimal_k} complete. Cluster labels assigned.")
score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Score for K={optimal_k}: {score:.4f}")
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)
pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
pca_df['Cluster'] = cluster_labels

plt.figure(figsize=(12, 8))
scatter = plt.scatter(
    pca_df['PC1'],
    pca_df['PC2'],
    c=pca_df['Cluster'],
    cmap='viridis',
    s=60,
    alpha=0.8,
    edgecolors='w'
)
centroids_pca = pca.transform(kmeans.cluster_centers_)
plt.scatter(
    centroids_pca[:, 0],
    centroids_pca[:, 1],
    marker='X',
    s=200,
    c='red',
    label='Centroids'
)

plt.title(f'Customer Clusters (K={optimal_k}) - PCA Reduced Data')
plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.legend(*scatter.legend_elements(), title="Clusters")
plt.legend(loc='upper right')
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, 'pca_clusters.png'))
plt.close()

print("\n--- Summary of Cluster Sizes ---")
print(df['Cluster'].value_counts().sort_index())

print(f"\n--- Visualization complete. Graphs saved to the '{OUTPUT_DIR}' folder. ---")