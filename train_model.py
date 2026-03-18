import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Example training data
data = {
    "slant":[5,10,20,30,40],
    "spacing":[25,30,50,60,70],
    "height":[35,40,55,65,75],
    "label":["good","good","average","poor","poor"]
}

df = pd.DataFrame(data)

X = df[["slant","spacing","height"]]
y = df["label"]

model = RandomForestClassifier()
model.fit(X,y)

joblib.dump(model,"handwriting_model.pkl")

print("Model trained")