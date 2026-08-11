import pickle
import pandas as pd

model = pickle.load(open("model.pkl", "rb"))

hours = float(input("Enter Study Hours: "))

data = pd.DataFrame([[hours]], columns=["Hours"])

prediction = model.predict(data)

if prediction[0] == 1:
    print("PASS")
else:
    print("FAIL")