import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

FEATURES = ["cycle", "ambient_temperature", "Capacity", "soh", "soh_avg", "Re", "Rct"]
REQUIRED = ["type", "ambient_temperature", "battery_id", "test_id", "Capacity", "Re", "Rct"]


def prepare(raw):
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(missing)}")

    df = raw.sort_values(["battery_id", "test_id"]).reset_index(drop=True)
    for col in ["Capacity", "Re", "Rct", "ambient_temperature"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[["Re", "Rct"]] = df[["Re", "Rct"]].where(df["type"] == 0)
    df[["Re", "Rct"]] = df.groupby("battery_id")[["Re", "Rct"]].ffill()

    data = df[(df["type"] == -1) & (df["Capacity"] > 0.1)].copy()
    if data.empty:
        raise ValueError("No discharge rows (type = -1) with Capacity > 0.1 found.")
    data["cycle"] = data.groupby("battery_id").cumcount() + 1

    initial = data.groupby("battery_id")["Capacity"].transform(
        lambda s: s.expanding().median().iloc[min(4, len(s) - 1)])
    
    data["soh"] = data["Capacity"] / initial
    data["soh_avg"] = data.groupby("battery_id")["soh"].transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    
    return data[data["cycle"] >= 5].copy()


def add_rul(data, eol):
    data = data.copy()
    eol_cycle = data[data['soh_avg'] < eol].groupby("battery_id")["cycle"].min()
    data["eol_cycle"] = data["battery_id"].map(eol_cycle)
    data["RUL"] = data["eol_cycle"] - data["cycle"]
    return data


def _candidates():
    return {
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 100]}),
        "SVR": (SVR(), {"model__C": [10, 100, 1000], "model__epsilon": [0.1, 1, 5]}),
        "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=42),
                          {"model__min_samples_leaf": [1, 3, 10], "model__max_features": [0.5, 1.0]}),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=42),
                              {"model__n_estimators": [100, 300], "model__learning_rate": [0.03, 0.1],
                               "model__max_depth": [2, 3]}),
        "XGBoost": (xgb.XGBRegressor(subsample=0.8, random_state=42),
                    {"model__n_estimators": [300, 1000], "model__learning_rate": [0.01, 0.05],
                     "model__max_depth": [2, 3]}),
    }


def train(data):
    labelled = data[data["RUL"] >= 0]
    n = labelled["battery_id"].nunique()
    if n < 3:
        raise ValueError(f"Only {n} batteries reach this end-of-life limit; at least 3 are needed. "
                         "Raise the end-of-life threshold.")

    X, y, groups = labelled[FEATURES], labelled["RUL"], labelled["battery_id"]
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(X, y, groups))
    cv = GroupKFold(n_splits=min(5, groups.iloc[train].nunique()))

    candidates = _candidates()
    rows, fitted = [], {}
    for name, (model, grid) in {
        "Dummy": (DummyRegressor(strategy="median"), {}), 
        **candidates
    }.items():
        
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                         ("scale", StandardScaler()), 
                         ("model", model)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error")
        search.fit(X.iloc[train], y.iloc[train], groups=groups.iloc[train])
        i = search.best_index_
        rows.append({"model": name,
                     "CV_MAE": -search.cv_results_["mean_test_score"][i],
                     "std_error": search.cv_results_["std_test_score"][i] / np.sqrt(cv.get_n_splits())
                     })
        fitted[name] = search.best_estimator_

    results = pd.DataFrame(rows).set_index("model")
    real = results.drop("Dummy")
    lowest = real["CV_MAE"].idxmin()
    limit = real.loc[lowest, "CV_MAE"] + real.loc[lowest, "std_error"]
    name = next(k for k in candidates if real.loc[k, "CV_MAE"] <= limit)
    model = fitted[name]

    pred = np.clip(model.predict(X.iloc[test]), 0, None)
    imp = permutation_importance(model, X.iloc[test], y.iloc[test], scoring="neg_mean_absolute_error",
                                 n_repeats=10, random_state=42)
    return {
        "model": model,
        "name": name,
        "results": results,
        "mae": mean_absolute_error(y.iloc[test], pred),
        "rmse": float(np.sqrt(mean_squared_error(y.iloc[test], pred))),
        "r2": r2_score(y.iloc[test], pred),
        "test": labelled.iloc[test][["battery_id", "cycle", "RUL"]].assign(predicted=pred),
        "train_ids": sorted(groups.iloc[train].unique()),
        "test_ids": sorted(groups.iloc[test].unique()),
        "importance": pd.Series(imp.importances_mean, index=FEATURES).sort_values(),
        "ranges": X.iloc[train].agg(["min", "max"]),
    }


def predict(model, rows):
    return np.clip(model.predict(rows[FEATURES]), 0, None)