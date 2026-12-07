import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.data import split_by_user
from src.evaluate import rmse
from src.experiments import run
from src.mf import MatrixFactorization


class RecommenderTests(unittest.TestCase):
    def test_split_is_disjoint_complete_and_user_stratified(self):
        users = np.repeat(np.arange(4), 20)
        tr, va, te = split_by_user(users, seed=42)
        self.assertEqual(len(np.unique(np.concatenate([tr, va, te]))), len(users))
        self.assertEqual(len(tr) + len(va) + len(te), len(users))
        self.assertEqual(set(users[tr]), set(users))
        self.assertEqual(set(users[va]), set(users))
        self.assertEqual(set(users[te]), set(users))
        self.assertTrue(np.array_equal(te, split_by_user(users, 42)[2]))

    def test_metric_clips_and_rejects_bad_shapes(self):
        self.assertEqual(rmse([1, 5], [-2, 9]), 0.0)
        self.assertAlmostEqual(rmse([1, 5], [2, 4]), 1.0)
        with self.assertRaises(ValueError):
            rmse([1], [1, 2])

    def test_metric_rejects_nonfinite_values_before_clipping(self):
        for actual, predicted in (([5], [np.inf]), ([3], [np.nan]), ([np.nan], [3])):
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    rmse(actual, predicted)

    def test_model_rejects_nonfinite_regularization_and_learning_rate(self):
        for reg, learning_rate in ((np.nan, .01), (np.inf, .01), (.1, np.nan), (.1, np.inf)):
            with self.subTest(reg=reg, learning_rate=learning_rate):
                with self.assertRaisesRegex(ValueError, 'finite'):
                    MatrixFactorization(1, 1, 1, reg, learning_rate=learning_rate)

    def test_training_keeps_unseen_item_zero_and_runs(self):
        users = np.array([0, 0, 0, 1, 1, 1]); items = np.array([0, 0, 1, 0, 0, 1])
        ratings = np.array([4., 5., 3., 4., 4., 2.])
        model = MatrixFactorization(2, 2, 3, .1, 7)
        result = model.fit(users, items, ratings, np.array([0, 1, 3, 4]), np.array([2, 5]), epochs=2)
        self.assertTrue(np.all(model.q[1] == 0))
        self.assertEqual(len(result['history']), 2)
        self.assertTrue(np.isfinite(result['validation_rmse']))

    def test_batch_accumulates_repeated_indices_from_frozen_parameters(self):
        users = np.array([0, 0, 0]); items = np.array([0, 0, 0])
        ratings = np.array([4., 2., 3.])
        model = MatrixFactorization(1, 1, 1, .1, 7, .01)
        model.p[:] = .5; model.q[:] = 1.
        model.fit(users, items, ratings, np.array([0, 1]), np.array([2]), epochs=1, batch_size=2)
        self.assertAlmostEqual(model.p[0, 0], .549)
        self.assertAlmostEqual(model.q[0, 0], 1.023)

    def test_small_study_writes_separate_validation_and_final_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root / 'u.data'; output = root / 'results'
            data.write_text(''.join(f'{u}\t{i}\t{1 + (u + i) % 5}\t0\n'
                                    for u in range(1, 5) for i in range(1, 21)), encoding='utf-8')
            summary = run(data, output, epochs=1, patience=1, batch_size=16)
            with (output / 'results.csv').open(newline='', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 12)
            self.assertIn('test_rmse', rows[0])
            self.assertTrue(np.isfinite(summary['selection']['test_rmse']))
            self.assertTrue((output / 'summary.json').is_file())
            for name in ('validation_grid.png', 'dimension_regularization.png', 'test_grid.png', 'training_curves.png'):
                self.assertTrue((output / name).is_file())

    def test_all_grid_models_fit_before_any_test_prediction(self):
        fitted, predictions = [], []

        class FakeModel:
            def __init__(self, nu, ni, dim, reg, seed, learning_rate):
                self.dim, self.reg = dim, reg

            def fit(self, users, items, ratings, train, validation, **kwargs):
                fitted.append((self.dim, self.reg))
                validation_rmse = float(self.dim + self.reg)
                return {'best_epoch': 1, 'train_rmse': 1.0, 'validation_rmse': validation_rmse,
                        'history': [{'epoch': 1, 'train_rmse': 1.0, 'validation_rmse': validation_rmse}]}

            def predict(self, users, items):
                predictions.append(len(fitted))
                return np.full(len(users), 3.0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root / 'u.data'
            data.write_text(''.join(f'{u}\t{i}\t{1 + (u + i) % 5}\t0\n'
                                    for u in range(1, 5) for i in range(1, 21)), encoding='utf-8')
            with patch('src.experiments.MatrixFactorization', FakeModel):
                summary = run(data, root / 'results', epochs=1)
        self.assertEqual(len(fitted), 12)
        self.assertEqual(predictions, [12] * 12)
        self.assertEqual((summary['selection']['dimension'], summary['selection']['regularization']), (5, .01))


if __name__ == '__main__':
    unittest.main()
