import pandas as pd
from sklearn.tree import DecisionTreeClassifier
import pickle

data = pd.read_csv("dataset.csv")

X = data[["Hours"]]
y = data["Pass"]

model = DecisionTreeClassifier()

model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model Trained Successfully")