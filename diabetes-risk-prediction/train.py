"""Train the final diabetes-risk model and save it to model.bin.

Hyperparameters below are the best ones found in notebook.ipynb.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

DATA = Path(__file__).parent / "data" / "diabetes.csv"
MODEL_FILE = Path(__file__).parent / "model.bin"
TARGET = "Diabetes_binary"
SEED = 42

# --- best params from notebook.ipynb (update after tuning) ---
XGB_PARAMS = {
    "eta": 0.05,
    "max_depth": 4,
    "min_child_weight": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "nthread": -1,
    "seed": SEED,
}
NUM_BOOST_ROUND = 403


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    return df.drop_duplicates().reset_index(drop=True)


def best_threshold(y_true, y_prob) -> float:
    thresholds = np.arange(0.05, 0.95, 0.01)
    scores = [f1_score(y_true, y_prob >= t) for t in thresholds]
    return round(float(thresholds[int(np.argmax(scores))]), 2)


def fit(df_train: pd.DataFrame):
    y = df_train[TARGET].values
    dicts = df_train.drop(columns=[TARGET]).to_dict(orient="records")
    dv = DictVectorizer(sparse=False)
    X = dv.fit_transform(dicts)
    dtrain = xgb.DMatrix(X, label=y, feature_names=list(dv.get_feature_names_out()))
    model = xgb.train(XGB_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUND)
    return dv, model


def predict_proba(dv, model, df: pd.DataFrame) -> np.ndarray:
    X = dv.transform(df.drop(columns=[TARGET], errors="ignore").to_dict(orient="records"))
    return model.predict(xgb.DMatrix(X, feature_names=list(dv.get_feature_names_out())))


def main() -> None:
    df = load_data()
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    df_train, df_val = train_test_split(
        df_full_train, test_size=0.25, random_state=SEED, stratify=df_full_train[TARGET]
    )

    # pick decision threshold on validation
    dv, model = fit(df_train)
    threshold = best_threshold(df_val[TARGET].values, predict_proba(dv, model, df_val))

    # retrain on train+val, evaluate on held-out test
    dv, model = fit(df_full_train)
    y_test = df_test[TARGET].values
    p_test = predict_proba(dv, model, df_test)
    print(f"test ROC-AUC = {roc_auc_score(y_test, p_test):.4f}")
    print(f"test F1 @ {threshold:.2f} = {f1_score(y_test, p_test >= threshold):.4f}")

    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"dv": dv, "model": model, "threshold": threshold}, f)
    print(f"model saved -> {MODEL_FILE}")


if __name__ == "__main__":
    main()
