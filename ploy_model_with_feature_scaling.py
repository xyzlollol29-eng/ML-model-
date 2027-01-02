import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression

df = pd.read_csv("manufacturing.csv")
features = ["Temperature x Pressure", "Material Fusion Metric"]
x = df[features]
y = df["Quality Rating"]
print(df.head(30))

##############################################################
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

poly = PolynomialFeatures(degree=2)
x_poly = poly.fit_transform(x_scaled)

model = LinearRegression()
model.fit(x_poly, y)

##############################################################
# 1. make a grid covering both features
f1 = np.linspace(x[features[0]].min(), x[features[0]].max(), 50)
f2 = np.linspace(x[features[1]].min(), x[features[1]].max(), 50)
F1, F2 = np.meshgrid(f1, f2)

# 2. predict on every grid point (same steps as training)
grid = pd.DataFrame({features[0]: F1.ravel(), features[1]: F2.ravel()})
grid_poly = poly.transform(scaler.transform(grid))
Z = model.predict(grid_poly).reshape(F1.shape)

# 3. plot the data points and the fitted surface
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(projection="3d")
ax.scatter(x[features[0]], x[features[1]], y, color="blue", s=5, label="data")
ax.plot_surface(F1, F2, Z, color="red", alpha=0.4)

ax.set_xlabel(features[0])
ax.set_ylabel(features[1])
ax.set_zlabel("Quality Rating")
ax.legend()
plt.show()
