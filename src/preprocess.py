import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

def preprocess(df: pd.DataFrame):
    """Preprocess dataset: encode categoricals, drop id, scale features"""
    df = df.dropna().copy()

    # check if label exists
    label_col = None
    for col in df.columns:
        if col.lower() in ["label", "class", "target", "outcome"]:
            label_col = col
            break

    y = df[label_col] if label_col else None
    X = df.drop(columns=['id', label_col] if label_col else ['id'], errors='ignore')

    # Encode categorical
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Encode y if it exists
    if y is not None and y.dtype == 'object':
        le_y = LabelEncoder()
        y = le_y.fit_transform(y.astype(str))

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, df
