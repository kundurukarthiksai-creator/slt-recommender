import csv
import tempfile
import unittest
from pathlib import Path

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
            self.assertNotIn('test_rmse', rows[0])
            self.assertTrue(np.isfinite(summary['selection']['test_rmse']))
            self.assertTrue((output / 'summary.json').is_file())
            for name in ('validation_grid.png', 'dimension_regularization.png', 'training_curves.png'):
                self.assertTrue((output / name).is_file())


if __name__ == '__main__':
    unittest.main()
