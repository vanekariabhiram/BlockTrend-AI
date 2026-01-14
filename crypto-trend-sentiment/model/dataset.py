
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle, os
from config import settings

def windowize(df: pd.DataFrame, features, target, window: int):
    X, y = [], []
    vals = df[features].values
    tvals = df[target].values
    for i in range(len(df) - window):
        X.append(vals[i:i+window])
        y.append(tvals[i+window])
    return np.array(X), np.array(y)

def scale_features(train_df: pd.DataFrame, test_df: pd.DataFrame, features):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[features].values)
    test_scaled = scaler.transform(test_df[features].values)
    os.makedirs(settings.ARTIFACT_DIR, exist_ok=True)
    with open(settings.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    train_df_s = train_df.copy(); test_df_s = test_df.copy()
    train_df_s[features] = train_scaled
    test_df_s[features] = test_scaled
    return train_df_s, test_df_s
