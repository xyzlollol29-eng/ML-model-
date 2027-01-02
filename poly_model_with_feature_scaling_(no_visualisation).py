from sklearn.preprocessing import PolynomialFeatures , StandardScaler
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import pandas as pd

df=pd.read_csv("manufacturing.csv")
x=df[["Temperature x Pressure","Material Fusion Metric"]]
y=df["Quality Rating"]
plt.scatter(x, y, color="blue", label="data")
df.head(30)
##############################################################
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
##############################################################
model=LinearRegression()
poly=PolynomialFeatures(degree=2)
x_poly=poly.fit_transform(x_scaled)
model.fit(x_poly,y)
