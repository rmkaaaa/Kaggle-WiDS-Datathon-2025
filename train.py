import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

DATA = Path("data")
SEED = 42




def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")


KEY = "participant_id"
LABELS = ["ADHD_Outcome", "Sex_F"]


def excel(path):
    df = pd.read_excel(path)
    unique(df[KEY])
    return df.set_index(KEY)


def align(df, ids):
    if set(df.index) != set(ids):
        raise ValueError("Different participant sets")
    return df.loc[ids]


def outcomes():
    y = excel(DATA / "TRAIN_NEW/TRAINING_SOLUTIONS.xlsx")
    old = excel(DATA / "TRAIN_OLD/TRAINING_SOLUTIONS.xlsx")
    pd.testing.assert_frame_equal(y, align(old, y.index))
    return y[LABELS]


def dictionary():
    d = pd.read_excel(DATA / "Data Dictionary.xlsx")
    return set(d.Field.dropna())


def metadata(folder, ids):
    numeric = excel(next(folder.glob("*QUANTITATIVE*.xlsx")))
    cats = excel(next(folder.glob("*CATEGORICAL*.xlsx")))
    encoded = pd.get_dummies(cats.astype("string"), dummy_na=True, dtype=float)
    return pd.concat([align(numeric, ids), align(encoded, ids)], axis=1)
