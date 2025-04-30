# WiDS Datathon 2025 · Comparing two data releases

[Kaggle](https://www.kaggle.com/competitions/widsdatathon2025)

## Method

Both training releases contain the same 1,213 participant IDs and outcomes. A single 80/20 split stratifies on both labels. Compare majority, balanced ridge and logistic classifiers. Each target is fitted separately. Three summaries of 19,900 edges capture mean, standard deviation and positive fraction. Local F1 gives double weight to joint positives and averages the two targets.

## Results

Current metadata alone reached 0.6941 with ridge. Adding edge summaries yielded 0.6818. The old combined table scored 0.6986 and is retained for comparison only. The final model uses current inputs throughout. A single split cannot establish clinical validity. The 304 public test rows check format only. No individual records or predictions are published.

[Full comparison](scores.csv)

Версии сопоставлены по участникам. На новой версии три сводных признака связности не улучшили результат. Это учебный анализ данных соревнования.

## Reproduce

Place TRAIN_NEW/, TRAIN_OLD/, TEST/, Data Dictionary.xlsx and SAMPLE_SUBMISSION.xlsx under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
