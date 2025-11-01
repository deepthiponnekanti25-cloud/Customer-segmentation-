# Customer Segmentation using K-Means

import pandas as pd     
import matplotlib.pyplot as plt #for charts
from sklearn.cluster import KMeans #for clusering or finding groups
from sklearn.preprocessing import StandardScaler #scalimg

# Step 1: Load dataset
data = pd.read_csv("mallcustomersdata.txt",sep=r"\s+",engine="python")
data.to_csv("mcd.csv",index=False)
  
# Step 2: Select features (we’ll use Income & Spending Score first)
X = data[['Annual_Income(k$)', 'Spending_Score(1-100)']]

# Step 3: Scale data (optional but improves performance)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Use the Elbow Method to find optimal number of clusters
inertia = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)#model created blank k means model must finds k groups
    kmeans.fit(X_scaled)#total distance of points to their cluster centers is computed
    inertia.append(kmeans.inertia_)#wcss
print(inertia)
# Plot Elbow Curve
plt.figure(figsize=(8,5))
plt.plot(range(1, 11), inertia, 'bo-')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.show()
plt.close()

# Step 5: Train final model with optimal clusters (e.g., k=5)
kmeans = KMeans(n_clusters=5, random_state=42)
data['Cluster'] = kmeans.fit_predict(X_scaled)
print(data["Cluster"])  

# Step 6: Visualize clusters
plt.figure(figsize=(8,6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=data['Cluster'], cmap='rainbow')
plt.title('Customer Segmentation (K-Means Clustering)')
plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.show()

# Step 7: Save the model
import joblib
import os
os.environ["LOKY_MAX_CPU_COUNT"]="4"
print("starting model")

try:
    joblib.dump(kmeans, 'customer_segmentation_model.pkl')
    print("Model saved")
    joblib.dump(scaler, 'scaler.pkl')
    print("scaller file saved")
    print(" Model saved successfully!")
except Exception as e:
    print("error while saving")    


 