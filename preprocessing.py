"""
preprocessing.py
Loads and preprocesses the Hepatitis C Prediction dataset.
Dataset: https://archive.ics.uci.edu/ml/datasets/HCV+data
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')


def load_and_preprocess(filepath: str, random_state: int = 42):
    """
    Loads the Hepatitis C dataset, preprocesses it, and returns
    train/val/test splits along with class weights.

    The dataset has the following target categories:
        0=Blood Donor (healthy/majority)
        1=Hepatitis (minority)
        2=Fibrosis  (minority)
        3=Cirrhosis (minority)
    
    We binarize: 0 → 0 (healthy), rest → 1 (diseased)
    giving roughly a 10:1 imbalance.

    Returns:
        X_train, X_val, X_test : np.ndarray  (scaled)
        y_train, y_val, y_test : np.ndarray  (binary labels)
        class_weights           : dict        {0: w0, 1: w1}
        input_dim               : int
    """

    df = pd.read_csv(filepath)

    # ── 1. Drop ID column if present ──────────────────────────────────────
    if df.columns[0].lower() in ['unnamed: 0', 'id']:
        df = df.iloc[:, 1:]

    # ── 2. Rename target column (varies by download source) ───────────────
    target_col = None
    for candidate in ['Category', 'category', 'Target', 'target']:
        if candidate in df.columns:
            target_col = candidate
            break
    if target_col is None:
        raise ValueError("Cannot find target column. Expected 'Category'.")

    # ── 3. Binarize target ────────────────────────────────────────────────
    # Some versions encode as strings like "0=Blood Donor", "1=Hepatitis" etc.
    raw = df[target_col].astype(str)
    df['label'] = raw.apply(lambda x: 0 if '0' in x.split('=')[0].strip() else 1)
    df.drop(columns=[target_col], inplace=True)

    # ── 4. Encode Sex column ──────────────────────────────────────────────
    if 'Sex' in df.columns:
        df['Sex'] = LabelEncoder().fit_transform(df['Sex'].astype(str))

    # ── 5. Drop rows with too many NaNs, impute the rest with median ──────
    df.dropna(thresh=int(0.6 * df.shape[1]), inplace=True)
    df.fillna(df.median(numeric_only=True), inplace=True)

    # ── 6. Split features / labels ────────────────────────────────────────
    y = df['label'].values.astype(np.int64)
    X = df.drop(columns=['label']).values.astype(np.float32)

    # ── 7. Stratified train / val / test split  (60 / 20 / 20) ───────────
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=random_state
    )  # 0.25 × 0.80 = 0.20 of total

    # ── 8. Scale features (fit only on train) ─────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── 9. Compute class weights ──────────────────────────────────────────
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes.tolist(), weights.tolist()))

    input_dim = X_train.shape[1]

    print(f"[Preprocessing] Dataset shape      : {df.shape}")
    print(f"[Preprocessing] Class distribution : {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"[Preprocessing] Train / Val / Test : {len(y_train)} / {len(y_val)} / {len(y_test)}")
    print(f"[Preprocessing] Class weights      : {class_weights}")
    print(f"[Preprocessing] Input features     : {input_dim}")

    return X_train, X_val, X_test, y_train, y_val, y_test, class_weights, input_dim
