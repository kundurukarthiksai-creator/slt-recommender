# CSE 598 Statistical Learning Theory: MovieLens Recommender

**Course:** CSE 598: Topic: Statistical Learning Theory, Fall 2026

**Project team:** Karthik Venkata Sai Reddy Kunduru and Shiva Reddy Marri

This project studies how latent dimension and L2 regularization affect held-out rating prediction on MovieLens 100K. A dot-product matrix-factorization model is trained with mini-batch stochastic gradient descent (SGD); a global training-mean predictor is included as a baseline.

The final project report is available as a [PDF](report/Final_MovieLens_Project_Report.pdf) and an [editable Word document](report/Final_MovieLens_Project_Report.docx).

## Data

The dataset is **not included in this repository**. MovieLens 100K is available from [GroupLens](https://grouplens.org/datasets/movielens/100k/); read its accompanying license and usage conditions. The program accepts either the downloaded `ml-100k.zip` or the extracted `ml-100k/u.data` file. The dataset contains 100,000 observed ratings, 943 users, and 1,682 movies. Missing ratings are not treated as negative examples.

## Setup

Use system Python 3.12; an isolated environment is not required:

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Download the data with:

```powershell
python -m src.download_data
```

The downloader saves `data/ml-100k.zip`, verifies the HTTPS certificate and hostname using the `certifi` trust bundle, and checks the archive and rating-file SHA-256 hashes. It reuses an existing valid archive. If an existing file is invalid, it is preserved unless `--force` is supplied; a replacement is installed only after verification. It does not change the system's certificate settings.

## Run the study

From the repository root, after using the downloader:

```powershell
python -m src.experiments --data data/ml-100k.zip
```

Alternatively, replace the path below with an existing download:

```powershell
python -m src.experiments --data "C:\path\to\ml-100k\u.data"
```

Or pass the downloaded archive itself:

```powershell
python -m src.experiments --data "C:\path\to\ml-100k.zip"
```

The default run tests dimensions 5, 10, 20, and 50 and regularization values 0.01, 0.1, and 1.0. For reproducibility it uses seed 42, learning rate 0.01, batches of 256, at most 60 epochs, and validation patience 7. Use `python -m src.experiments --help` to inspect options.

## Experimental protocol

For each user, 20% of ratings, rounded down, are reserved for test. One eighth of the remaining development ratings are used for validation; the rest train the models. The grid and stopping epoch are selected by validation RMSE. Only after the winning configuration is fixed do we evaluate the global-mean baseline and the 12 fitted configurations on the held-out test set. The test-grid results and plot are descriptive, exploratory comparisons; they are not used to reselect the winner. Once these test scores have been inspected, that same test set should not be used to select further models.

The predictor is the user/item latent-vector dot product, without bias parameters. The training objective is the mean, over observed training pairs, of half the squared residual plus half the regularization coefficient times the squared user and item vector norms. Since the penalty is applied for every observed pair, it is weighted by user/item observation counts. Each mini-batch uses starting parameter values and accumulates gradients for repeated users and movies. The underlying optimization is nonconvex, and early stopping does not certify a global optimum.

Reported RMSE clips predictions to the dataset's 1–5 rating range; SGD uses raw predictions. A movie absent from training has a zero item vector, so its dot product is zero and its clipped prediction is 1. The summary records the number of test ratings affected by this fallback. These are not evaluations for completely new users or a time-ordered recommendation setting.

## Outputs

- `results/results.csv`: training and validation RMSE at each configuration's validation-selected epoch, their gap, and the corresponding post-selection exploratory test RMSE.
- `results/summary.json`: split counts, settings, selected configuration, selected test RMSE, and the baseline test RMSE.
- `results/best_curve.csv`: epoch-by-epoch training and validation RMSE for the selected configuration.
- `results/validation_grid.png`, `results/dimension_regularization.png`, `results/test_grid.png`, and `results/training_curves.png`: plots of the validation search, post-selection test comparison, and selected training history.

These results describe one random split and should not be interpreted as a generalization theorem. This is an experimental rating-prediction project; it does not evaluate ranked recommendation quality.

## Results from the included run

The 100,000 ratings were divided into 70,700 training, 9,667 validation, and 19,633 test observations. Validation selected **20 factors** and regularization **0.1**, at epoch 43. The selected model's RMSE was **0.7449** on training, **0.9203** on validation, and **0.9227** on the held-out test set. The global-mean baseline achieved **1.1368** test RMSE. These are measured results from this implementation and split, not numbers imported from a separate report.

The training and validation gap depends on the selected checkpoint and should not be treated as a formal risk bound. Forty-six held-out test ratings involve movies unseen in training and use the zero-vector fallback described above. The plots and full grid are in `results/`.
