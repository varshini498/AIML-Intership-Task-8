## K-Means Clustering: Mall Customer Segmentation :
This project implements K-Means Clustering for unsupervised learning using the Mall Customer Segmentation Dataset. The goal is to identify distinct groups of customers based on their purchasing behavior (Age, Annual Income, and Spending Score) to enable targeted marketing strategies.

## Project Objectives:
Unsupervised Clustering: Apply the K-Means algorithm to segment the customers.

Optimal K Determination: Use the Elbow Method to systematically find the most appropriate number of clusters (K).

Cluster Evaluation: Calculate the Silhouette Score to measure the quality and density of the resulting clusters.

Visualization: Use Principal Component Analysis (PCA) to reduce the 3D data to 2D for visualization, clearly plotting the identified clusters and their centroids.

Output Organization: Automatically save all generated plots to a dedicated outputs/ directory.

## Key Output and Learnings:
The script performs clustering on the scaled features: Age, Annual Income (k$), and Spending Score (1-100).

Elbow Method: By minimizing the Within-Cluster Sum of Squares (WCSS), we can heuristically determine the balance between cluster cohesion and model complexity.

Dimensionality Reduction: PCA is a crucial technique for visualizing high-dimensional clustering results, allowing the 5 distinct customer groups (in 3D feature space) to be clearly plotted on a 2D plane.

Segmentation Insight: The resulting clusters typically represent groups like "High Income, High Spend" (Target Customers) or "Low Income, Low Spend" (Careful Customers).