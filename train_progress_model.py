import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

data = {
    "practice_sessions":[1,5,10,15,20],
    "score":[50,60,70,78,85]
}

df = pd.DataFrame(data)

X = df[["practice_sessions"]]
y = df["score"]

model = LinearRegression()
model.fit(X,y)

joblib.dump(model,"progress_model.pkl")