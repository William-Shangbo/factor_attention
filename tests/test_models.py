from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from data_preprocessor import QRTResidualTokenBuilder

from attention_version import ResidualAttentionTrainer
from attention_version.export import rotate
from benchmark import StiefelFactorModel, cosine
from benchmark.benchmark import ROOT, StiefelTrainer, cayley_retraction


class ScoreTests(unittest.TestCase):
    def test_cosine_averages_dates_with_equal_weight(self):
        prediction = np.array([[1.0, 0], [0, 100.0]])
        target = np.array([[2.0, 0], [0, -50.0]])
        scores = cosine(prediction, target)
        np.testing.assert_array_equal(scores, [1.0, -1.0])
        self.assertEqual(scores.mean(), 0.0)

    def test_invalid_cross_sections_fail(self):
        values = np.eye(2)
        for target in (np.zeros_like(values), values.ravel(), np.full_like(values, np.nan)):
            with self.assertRaises(ValueError):
                cosine(values, target)


class StiefelTests(unittest.TestCase):
    def setUp(self):
        self.model = StiefelFactorModel.load(ROOT / "reference" / "submission.csv")

    def test_cayley_equation_and_orthogonality(self):
        a = self.model.A
        grad = np.roll(a, 1, axis=0)
        skew = grad @ a.T - a @ grad.T
        updated = cayley_retraction(a, grad, 0.3)
        np.testing.assert_allclose(updated - a, -0.15 * skew @ (updated + a), atol=1e-12)
        np.testing.assert_allclose(updated.T @ updated, np.eye(10), atol=1e-12, rtol=0)

    def test_invalid_parameters_fail(self):
        a, b = self.model.A, self.model.beta
        for loadings, coefficients in ((2 * a, b), (a, b[:9]), (a, np.zeros(10))):
            with self.assertRaises(ValueError):
                StiefelFactorModel(loadings, coefficients)
        with self.assertRaises(ValueError):
            self.model.A[0, 0] = 1

    def test_csv_round_trip_and_row_order(self):
        Path(".checks").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=".checks") as folder:
            path = Path(folder) / "submission.csv"
            self.model.save(path)
            result = StiefelFactorModel.load(path)
            np.testing.assert_array_equal(result.direction, self.model.direction)
            pd.read_csv(path, index_col=0).iloc[::-1].to_csv(path)
            with self.assertRaises(ValueError):
                StiefelFactorModel.load(path)

    def test_antipodal_rotation_is_undefined(self):
        with self.assertRaises(ValueError):
            rotate((self.model.A, self.model.beta), -self.model.direction, None)

    def test_trainer_requires_complete_cross_sections(self):
        with self.assertRaises(ValueError):
            StiefelTrainer().fit(np.ones((11, 250)), np.ones(11), 10)


class AttentionTests(unittest.TestCase):
    def test_control_and_dynamic_weights(self):
        raw = np.random.default_rng(17).normal(size=(253, 8))
        tokens = QRTResidualTokenBuilder().transform(raw)
        equal = ResidualAttentionTrainer(weekly=0, monthly=0)
        for weights in equal.weights(tokens):
            np.testing.assert_allclose(weights, 1.0)
        weekly, monthly = ResidualAttentionTrainer().weights(tokens)
        for values, weights, sign in (
            (tokens.weekly_similarity, weekly, 1),
            (tokens.monthly_log_energy, monthly, -1),
        ):
            np.testing.assert_allclose(weights.mean(axis=-1), 1.0)
            distance = (values[..., 1:] - values[..., :1]) ** 2
            np.testing.assert_array_equal(weights.argmax(-1), (sign * distance).argmax(-1))


if __name__ == "__main__":
    unittest.main()
