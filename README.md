# WiDS Datathon 2025 · Comparing two data releases

[Kaggle](https://www.kaggle.com/competitions/widsdatathon2025)

## Method

Both training releases contain the same 1,213 participant IDs and outcomes. A single 80/20 split stratifies on both labels. Compare majority, balanced ridge and logistic classifiers. Each target is fitted separately. Three summaries of 19,900 edges capture mean, standard deviation and positive fraction. Local F1 gives double weight to joint positives and averages the two targets.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
