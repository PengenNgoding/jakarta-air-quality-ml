from __future__ import annotations
import argparse, joblib, os
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from data import load_dummy

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["rf","ann","dt"], default="rf")
    args = p.parse_args()

    X,y = load_dummy()
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=0.2, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    if args.model == "rf":
        model = RandomForestRegressor(n_estimators=100, random_state=0)
    elif args.model == "ann":
        model = MLPRegressor(hidden_layer_sizes=(64,32), random_state=0, max_iter=500)
    else:
        model = DecisionTreeRegressor(random_state=0)

    model.fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)

    mae = mean_absolute_error(yte, pred)
    rmse = mean_squared_error(yte, pred, squared=False)
    r2 = r2_score(yte, pred)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/model.pkl")
    joblib.dump(scaler, "artifacts/scaler.pkl")

    print({"MAE": mae, "RMSE": rmse, "R2": r2})

if __name__ == "__main__":
    main()
