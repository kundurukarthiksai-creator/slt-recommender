"""Run a validation-selected MovieLens matrix-factorization study.

Example: python -m src.experiments --data C:/path/ml-100k.zip
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .data import load_ratings, split_by_user
from .evaluate import rmse
from .mf import MatrixFactorization

DIMENSIONS = (5, 10, 20, 50)
REGULARIZATION = (0.01, 0.1, 1.0)


def make_figures(rows, winner, outdir):
    matrix = np.array([[next(r['validation_rmse'] for r in rows if r['dimension'] == dim and r['regularization'] == reg)
                        for reg in REGULARIZATION] for dim in DIMENSIONS])
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    image = ax.imshow(matrix, cmap='Blues_r', aspect='auto')
    ax.set_xticks(range(len(REGULARIZATION)), [str(x) for x in REGULARIZATION])
    ax.set_yticks(range(len(DIMENSIONS)), [str(x) for x in DIMENSIONS])
    ax.set(xlabel='Regularization coefficient', ylabel='Latent dimension', title='Best validation RMSE')
    for i in range(len(DIMENSIONS)):
        for j in range(len(REGULARIZATION)):
            ax.text(j, i, f'{matrix[i,j]:.4f}', ha='center', va='center',
                    color='white' if matrix[i,j] < (matrix.min()+matrix.max())/2 else 'black')
    fig.colorbar(image, ax=ax, label='RMSE (lower is better)')
    fig.savefig(outdir / 'validation_grid.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    for reg in REGULARIZATION:
        subset = [next(r for r in rows if r['dimension'] == dim and r['regularization'] == reg) for dim in DIMENSIONS]
        ax.plot(DIMENSIONS, [r['validation_rmse'] for r in subset], marker='o', label=f'λ = {reg}')
    ax.set(xlabel='Latent dimension', ylabel='Best validation RMSE', title='Model capacity and regularization')
    ax.set_xticks(DIMENSIONS); ax.legend(); ax.grid(alpha=.25)
    fig.savefig(outdir / 'dimension_regularization.png', dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    for reg in REGULARIZATION:
        subset = [next(r for r in rows if r['dimension'] == dim and r['regularization'] == reg) for dim in DIMENSIONS]
        ax.plot(DIMENSIONS, [r['test_rmse'] for r in subset], marker='o', label=f'λ = {reg}')
    ax.set(xlabel='Latent dimension', ylabel='Test RMSE',
           title='Exploratory test RMSE after validation selection')
    ax.set_xticks(DIMENSIONS); ax.legend(); ax.grid(alpha=.25)
    fig.savefig(outdir / 'test_grid.png', dpi=160); plt.close(fig)

    history = winner['history']
    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    ax.plot([h['epoch'] for h in history], [h['train_rmse'] for h in history], label='Training')
    ax.plot([h['epoch'] for h in history], [h['validation_rmse'] for h in history], label='Validation')
    ax.axvline(winner['best_epoch'], linestyle='--', color='grey', label='Selected epoch')
    ax.set(xlabel='Epoch', ylabel='RMSE', title='Training and validation for selected configuration')
    ax.legend(); ax.grid(alpha=.25)
    fig.savefig(outdir / 'training_curves.png', dpi=160); plt.close(fig)


def run(data_path, outdir, *, seed=42, epochs=60, patience=7, batch_size=256, learning_rate=.01):
    start = time.monotonic(); outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    users, items, ratings = load_ratings(data_path)
    train, valid, test = split_by_user(users, seed)
    nu, ni = int(users.max()) + 1, int(items.max()) + 1
    rows, models, winner, winner_model = [], [], None, None
    for dim in DIMENSIONS:
        for reg in REGULARIZATION:
            model = MatrixFactorization(nu, ni, dim, reg, seed, learning_rate)
            fit = model.fit(users, items, ratings, train, valid, epochs=epochs, patience=patience, batch_size=batch_size)
            row = {'dimension': dim, 'regularization': reg, 'best_epoch': fit['best_epoch'],
                   'train_rmse': fit['train_rmse'], 'validation_rmse': fit['validation_rmse'],
                   'validation_minus_train': fit['validation_rmse'] - fit['train_rmse']}
            rows.append(row)
            models.append(model)
            print(f"k={dim:2} reg={reg:<4} epoch={fit['best_epoch']:2} train={fit['train_rmse']:.6f} validation={fit['validation_rmse']:.6f}", flush=True)
            if winner is None or fit['validation_rmse'] < winner['validation_rmse']:
                winner = dict(row, history=fit['history']); winner_model = model

    # All configurations and the winning checkpoint are fixed using validation
    # before any test score is calculated. Post-selection grid scores are
    # descriptive only and cannot be used to reselect the winner.
    assert winner is not None and winner_model is not None
    for row, model in zip(rows, models):
        row['test_rmse'] = rmse(ratings[test], model.predict(users[test], items[test]))
    selected_test = next(row['test_rmse'] for row in rows
                         if row['dimension'] == winner['dimension']
                         and row['regularization'] == winner['regularization'])
    global_mean = float(np.mean(ratings[train]))
    baseline_test = rmse(ratings[test], np.full(len(test), global_mean))
    counts = np.bincount(items[train], minlength=ni)
    cold_test = int(np.sum(counts[items[test]] == 0))
    summary = {
        'dataset': {'rows': int(len(ratings)), 'users': nu, 'items': ni, 'rating_scale': [1, 5]},
        'split': {'seed': seed, 'strategy': 'per user: floor 20% test, then floor 1/8 of development validation',
                  'train': len(train), 'validation': len(valid), 'test': len(test),
                  'test_ratings_for_unseen_training_items': cold_test},
        'model': {'predictor': 'user and item latent-vector dot product; no biases',
                  'objective': 'mean over observed ratings of half squared error plus half reg times user and item squared norms',
                  'regularization_weighting': 'per-rating; users and items weighted by training observation count',
                  'initialization': 'independent normal mean 0 and standard deviation 0.1',
                  'seed': seed, 'learning_rate': learning_rate, 'batch_size': batch_size,
                  'maximum_epochs': epochs, 'early_stopping_patience': patience,
                  'early_stopping_minimum_improvement': 1e-5, 'evaluation_clipping': [1, 5],
                  'cold_items': 'zero latent factors; raw score zero, clipped to 1 for evaluation'},
        'selection': {'dimension': winner['dimension'], 'regularization': winner['regularization'],
                      'best_epoch': winner['best_epoch'], 'train_rmse': winner['train_rmse'],
                      'validation_rmse': winner['validation_rmse'], 'test_rmse': selected_test},
        'test_grid_note': ('All test-grid values were computed only after validation selected the winner; '
                           'they are exploratory descriptions, not a basis for re-selection.'),
        'baseline': {'name': 'global training rating mean', 'value': global_mean, 'test_rmse': baseline_test},
        'grid': rows,
        'duration_seconds': time.monotonic()-start,
    }
    with (outdir / 'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (outdir / 'best_curve.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch','train_rmse','validation_rmse']); writer.writeheader(); writer.writerows(winner['history'])
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    make_figures(rows, winner, outdir)
    print('Selected:', json.dumps(summary['selection']), flush=True)
    print('Baseline:', json.dumps(summary['baseline']), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='Path to ml-100k.zip or extracted u.data')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=7)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--learning-rate', type=float, default=.01)
    args = p.parse_args()
    run(args.data, args.output_dir, seed=args.seed, epochs=args.epochs, patience=args.patience,
        batch_size=args.batch_size, learning_rate=args.learning_rate)


if __name__ == '__main__':
    main()
