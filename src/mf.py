"""Pure dot-product matrix factorization with mini-batch SGD."""
from __future__ import annotations

import numpy as np

from .evaluate import rmse


class MatrixFactorization:
    """Minimize squared error plus degree-weighted L2 over observed pairs.

    J = (1 / (2 |Omega|)) sum_(u,i in Omega) [
          (r_ui - p_u dot q_i)^2 + reg (||p_u||^2 + ||q_i||^2)]

    The penalty is applied per observed rating, so users/items with more
    observations appear more often in it. Mini-batch updates use gradients
    computed from the parameter values at the beginning of each batch.
    """

    def __init__(self, n_users, n_items, dimension, reg, seed=42, learning_rate=0.01):
        if (dimension < 1 or not np.isfinite(reg) or reg < 0
                or not np.isfinite(learning_rate) or learning_rate <= 0):
            raise ValueError("dimension must be positive, reg finite and nonnegative, and learning rate finite and positive.")
        self.n_users, self.n_items = int(n_users), int(n_items)
        self.dimension, self.reg, self.learning_rate = int(dimension), float(reg), float(learning_rate)
        self.rng = np.random.default_rng(seed)
        self.p = self.rng.normal(0, 0.1, (self.n_users, self.dimension))
        self.q = self.rng.normal(0, 0.1, (self.n_items, self.dimension))

    def predict(self, users, items):
        return np.sum(self.p[users] * self.q[items], axis=1)

    def fit(self, users, items, ratings, train_idx, valid_idx, *, epochs=60, patience=7, batch_size=256):
        if epochs < 1 or patience < 1 or batch_size < 1 or not len(train_idx) or not len(valid_idx):
            raise ValueError("Positive epochs, patience, batch_size, and nonempty splits required.")
        self.p[np.bincount(users[train_idx], minlength=self.n_users) == 0] = 0
        self.q[np.bincount(items[train_idx], minlength=self.n_items) == 0] = 0
        best = float('inf'); stale = 0; best_state = None; history = []
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(train_idx)
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                u, i = users[rows], items[rows]
                old_p, old_q = self.p[u].copy(), self.q[i].copy()
                error = ratings[rows] - np.sum(old_p * old_q, axis=1)
                np.add.at(self.p, u, self.learning_rate * (error[:, None] * old_q - self.reg * old_p))
                np.add.at(self.q, i, self.learning_rate * (error[:, None] * old_p - self.reg * old_q))
            train_score = rmse(ratings[train_idx], self.predict(users[train_idx], items[train_idx]))
            valid_score = rmse(ratings[valid_idx], self.predict(users[valid_idx], items[valid_idx]))
            history.append({'epoch': epoch, 'train_rmse': train_score, 'validation_rmse': valid_score})
            if valid_score < best - 1e-5:
                best = valid_score; stale = 0
                best_state = (self.p.copy(), self.q.copy(), epoch, train_score)
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is None:
            raise RuntimeError('Training produced no finite validation score.')
        self.p, self.q, best_epoch, best_train = best_state
        return {'best_epoch': best_epoch, 'train_rmse': best_train,
                'validation_rmse': best, 'history': history}
