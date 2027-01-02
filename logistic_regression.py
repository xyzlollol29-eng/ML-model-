import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
df=pd.read_csv("heart_failure_clinical_records_dataset.csv")
x=df[["age","creatinine_phosphokinase",]]
y=df["DEATH_EVENT"]
df.head(40)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
scalar= StandardScaler()
x_scaled=scalar.fit_transform(x_train)
model= LogisticRegression()
model.fit(x_scaled,y_train)
print(model.predict(scalar.transform(x_test)))
