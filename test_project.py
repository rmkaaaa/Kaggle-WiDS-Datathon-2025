import unittest
import train as t
import numpy as np
import pandas as pd

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")
template = pd.read_excel(t.DATA / "SAMPLE_SUBMISSION.xlsx")


class Checks(unittest.TestCase):
    def test_scores(self):
        self.assertFalse(s.isna().any().any())

    def test_participant_count(self):
        self.assertTrue(len(out)==304)

    def test_binary_labels(self):
        self.assertTrue(out[t.LABELS].isin([0,1]).all().all())

    def test_release_alignment(self):
        self.assertTrue(len(t.outcomes())==1213)

    def test_model_count(self):
        self.assertTrue(len(s)==9)

    def test_f1_range(self):
        self.assertTrue(s["mean"].between(0,1).all())

    def test_target_averaging(self):
        self.assertTrue(np.allclose(s["mean"],s[t.LABELS].mean(axis=1)))

    def test_dictionary_fields(self):
        self.assertTrue(t.dictionary() != set())

    def test_participant_separation(self):
        self.assertTrue(set(out.participant_id).isdisjoint(t.outcomes().index))

    def test_template_schema(self):
        self.assertTrue(list(out)==list(template))

    def test_row_order(self):
        self.assertTrue(out.iloc[:,0].equals(template.iloc[:,0]))

    def test_finite_predictions(self):
        self.assertTrue(np.isfinite(out.iloc[:,1:]).all().all())
