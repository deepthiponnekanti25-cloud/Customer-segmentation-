import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# --- Title ---
st.title("Customer Segmentation App")
st.write("Predict customer groups using K-Means Clustering.")

# --- Load model ---
model = joblib.load("customer_segmentation_model.pkl")
scaler = joblib.load("scaler.pkl")

# --- Sidebar Input ---
st.sidebar.header("Enter Customer Details:")
income = st.sidebar.number_input("Annual Income (k$)", min_value=10, max_value=150, value=60)
spending = st.sidebar.number_input("Spending Score (1–100)", min_value=1, max_value=100, value=50)

# --- Predict Segment ---
if st.sidebar.button("Predict Segment"):
    new_data = pd.DataFrame([[income, spending]], columns=['Annual_Income(k$)', 'Spending_Score(1-100)'])
    scaled = scaler.transform(new_data)
    cluster = model.predict(scaled) 
    print(cluster)
    st.success(f" Predicted Customer Segment: Cluster **{cluster[0]}**")

# --- Optional Visualization ---
st.subheader("Cluster Visualization")
st.write("This shows how customers are grouped based on income and spending score.")

# Create dummy grid for visualization
import numpy as np
x = np.linspace(-2.5, 2.5, 100)
#print(x)
y = np.linspace(-2.5, 2.5, 100)
#print("values")
#print(y)
xx, yy = np.meshgrid(x, y)
grid = np.c_[xx.ravel(), yy.ravel()]
#print(xx)
#print("values")
#print(yy)
#print(grid)
#print("values")

Z = model.predict(grid).reshape(xx.shape)
#print(Z)

plt.figure(figsize=(7,5))
plt.contourf(xx, yy, Z, cmap='rainbow', alpha=0.3)
centers=model.cluster_centers_#arrau
plt.scatter(centers[:,0],centers[:,1],c="black",s=200,marker="X",label="centroids")
try:
    scaled_point=scaler.transform(new_data)
    print(scaled_point)
    cluster=model.predict(scaled_point)[0]
    print(cluster)
    plt.scatter(scaled_point[0][0],scaled_point[0][1],c="white",edgecolors="black",s=100,marker="o",label="new customer")
except:
    pass
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("Customer Segmentation Zones")
plt.legend()
st.pyplot(plt)


#opional view he acual ceners clusers
#ceners=scaler.inverse_transform(model.cluser_ceners_)
#ceners_df=pd.daaframe(ceners,columns=[["annual income(k$)",spending score(1-100)]])
#print(ceners_df)