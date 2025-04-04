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


def edges(folder, ids):
    path = next(folder.glob("*CONNECTOME*.csv"))
    chunks = []
    for block in pd.read_csv(path, index_col=0, chunksize=80):
        if block.shape[1] != 19900:
            raise ValueError("Unexpected edge count")
        x = block.to_numpy(dtype=float)
        chunks.append(pd.DataFrame(dict(mean=np.nanmean(x, axis=1),
                                        sd=np.nanstd(x, axis=1),
                                        positive=(x > 0).mean(axis=1)), index=block.index))
    return align(pd.concat(chunks), ids)


def inputs(folder, ids):
    meta = metadata(folder, ids)
    extra = edges(folder, ids)
    return {"metadata": meta, "combined": meta.join(extra)}


def split(y):
    return train_test_split(y.index, test_size=.2, random_state=SEED,
                            stratify=y.ADHD_Outcome * 2 + y.Sex_F)


def estimator(kind):
    classifier = (RidgeClassifier(alpha=20, class_weight="balanced") if kind == "ridge"
                  else LogisticRegression(C=.2, class_weight="balanced", max_iter=600))
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), classifier)


def predict(x, y, z, kind):
    z = z.reindex(columns=x.columns, fill_value=0)
    result = pd.DataFrame(index=z.index)
    for label in LABELS:
        if kind == "majority":
            result[label] = y[label].mode().iat[0]
        else:
            result[label] = estimator(kind).fit(x, y[label]).predict(z)
    return result


def score(y, pred):
    weights = 1 + y.eq(1).all(axis=1).astype(int)
    result = {c: f1_score(y[c], pred[c], sample_weight=weights, zero_division=0) for c in LABELS}
    result["mean"] = np.mean(list(result.values()))
    return result


def evaluate(y, sets):
    fit, valid = split(y)
    rows = {}
    for key, x in sets.items():
        for kind in ["majority", "ridge", "logistic"]:
            pred = predict(x.loc[fit], y.loc[fit], x.loc[valid], kind)
            rows[key + "/" + kind] = score(y.loc[valid], pred)
    return pd.DataFrame(rows).T


def submit(pred, sample):
    pred = align(pred, sample.index)
    if not pred.isin([0, 1]).all().all():
        raise ValueError("Nonbinary output")
    pred[LABELS].to_csv("submission.csv")


def main():
    y = outcomes()
    sample = excel(DATA / "SAMPLE_SUBMISSION.xlsx")
    assert dictionary() and set(y.index).isdisjoint(sample.index)
    sets = inputs(DATA / "TRAIN_NEW", y.index)
    sets["old"] = inputs(DATA / "TRAIN_OLD", y.index)["combined"]
    scores = evaluate(y, sets)
    scores.to_csv("scores.csv")
    print(scores)
    current = scores.loc[~scores.index.str.startswith("old/")]
    key, kind = current["mean"].idxmax().split("/")
    future = inputs(DATA / "TEST", sample.index)
    submit(predict(sets[key], y, future[key], kind), sample)


if __name__ == "__main__":
    main()
