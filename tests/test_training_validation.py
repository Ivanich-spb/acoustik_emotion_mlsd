"""Проверки заполнения пропусков на обучающей части."""

import unittest

import numpy as np
import pandas as pd

from scripts.train_emotion_models import impute_fold


class FoldImputationTest(unittest.TestCase):
    def test_validation_does_not_change_train_median(self):
        train = pd.DataFrame({"pitch": [1.0, np.nan, 3.0]})
        validation = pd.DataFrame({"pitch": [np.nan, 1000.0]})

        train_ready, validation_ready = impute_fold(train, validation)

        self.assertEqual(train_ready.pitch.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(validation_ready.pitch.tolist(), [2.0, 1000.0])
        self.assertTrue(np.isnan(train.pitch.iloc[1]))
        self.assertTrue(np.isnan(validation.pitch.iloc[0]))


if __name__ == "__main__":
    unittest.main()
