# Testing Report: CSE 598 MovieLens Recommender

- **Date:** December 7, 2026
- **Project:** MovieLens matrix factorization using mini-batch SGD
- **Team:** Karthik Venkata Sai Reddy Kunduru and Shiva Reddy Marri

## Overall result

The checked project passed its local automated tests and the full MovieLens experiment reproduced the saved results. The numerical checks found one robustness issue with non-finite values; it was fixed and tested. The data split, model selection, plots, report values, and public repository were also checked.

## Environment and data

- System Python: 3.12.10; no virtual environment was used.
- NumPy 2.5.5; pandas 3.1.2; scikit-learn 1.9.1; Matplotlib 3.11.2; certifi 2026.10.23.
- Dataset: MovieLens 100K, 100,000 ratings, 943 users, and 1,682 movies.
- Verified `u.data` SHA-256: `06416e597f82b7342361e41163890c81036900f418ad91315590814211dca490`.
- Training / validation / test counts: 70,700 / 9,667 / 19,633; the sets are disjoint and cover all ratings.
- All 943 users occur in every split. Forty-six test ratings involve movies absent from training; their zero-vector predictions are clipped to 1.
- Loading the downloaded ZIP and the extracted `u.data` returned identical user IDs, item IDs, and ratings.
- The dataset is excluded from the repository. `python -m src.download_data` downloads it from [GroupLens](https://grouplens.org/datasets/movielens/100k/) with certificate, hostname, archive, and rating-file checksum verification.

## Experiment reproduction

The full experiment was rerun from the verified data using seed 42 and the project’s default settings. After excluding runtime, the newly generated `summary.json` matched the committed results exactly. `results.csv`, `best_curve.csv`, and all four generated plots were byte-identical in the tested environment.

Validation selected **20 factors**, **λ = 0.1**, at epoch **43**. Training RMSE was **0.744910**, validation RMSE was **0.920280**, and test RMSE was **0.922705**. The global training-mean baseline had test RMSE **1.136827**.

All models and checkpoints were fixed using validation data before the twelve descriptive test-grid scores were calculated. The test grid is exploratory and must not be used to reselect a model without a new holdout.

| Factors | Regularization | Best epoch | Train RMSE | Validation RMSE | Exploratory test RMSE |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.01 | 17 | 0.8402 | 0.9395 | 0.9425 |
| 5 | 0.1 | 37 | 0.8377 | 0.9266 | 0.9273 |
| 5 | 1 | 37 | 1.3546 | 1.3760 | 1.3624 |
| 10 | 0.01 | 14 | 0.8215 | 0.9419 | 0.9429 |
| 10 | 0.1 | 35 | 0.8147 | 0.9246 | 0.9256 |
| 10 | 1 | 25 | 1.3585 | 1.3798 | 1.3666 |
| 20 | 0.01 | 12 | 0.7932 | 0.9467 | 0.9468 |
| 20 | 0.1 | 43 | 0.7449 | 0.9203 | 0.9227 |
| 20 | 1 | 20 | 1.3591 | 1.3788 | 1.3670 |
| 50 | 0.01 | 11 | 0.7141 | 0.9556 | 0.9497 |
| 50 | 0.1 | 34 | 0.7204 | 0.9231 | 0.9215 |
| 50 | 1 | 23 | 1.3560 | 1.3776 | 1.3646 |

The 50-factor, λ = 0.1 model has an exploratory test RMSE of 0.9215, slightly below the validation-selected model’s 0.9227. The selected model was not changed; no claim of statistical significance is made for the difference.

## Automated and independent checks

The command `python -m unittest discover -s tests -v` passed **17 tests** on system Python. The suite covers:

- Reproducible, disjoint, complete per-user splits.
- RMSE clipping and shape validation.
- Rejection of non-finite ratings and predictions before clipping.
- Rejection of non-finite regularization values and learning rates.
- Training and zero-vector handling for movies absent from training.
- Correct accumulation of repeated user/item updates from frozen batch parameters.
- A generated-data end-to-end run that writes the grid, summaries, and four figures.
- A selection-order test verifying all 12 models are fitted before any test prediction.
- Verified TLS and hostname settings, refusal of HTTP downgrade redirects, archive and ratings checksums, and size limits.
- Reuse of a valid existing download and preservation of invalid or concurrently created files without explicit replacement.
- Cleanup after failed downloads and replacement only after the new archive passes verification.

An independent finite-difference check of the mini-batch gradient, including repeated user/item indices, agreed with the implementation to a maximum absolute error of approximately 1.24 × 10⁻¹¹. The MovieLens file contains no duplicate user–movie pairs. The validation-selected checkpoints and saved grid values were independently checked against the run.

A fresh anonymous clone of the previous public version passed all eight tests using system Python. The updated 17-test suite passed locally. The [GitHub Actions workflow](https://github.com/kundurukarthiksai-creator/slt-recommender/actions) runs the suite on Python 3.12 for pushes and pull requests.

## Report and repository checks

- The final project report is 12 pages and contains the seven requested elements: title/authors, introduction, problem, methodology, results, conclusions/future work, and references. It lists Shiva Reddy Marri and Karthik Venkata Sai Reddy Kunduru as authors.
- All 12 validation scores, 12 test scores, the selected-model metrics, and the baseline in the report match the saved experiment to displayed precision.
- The report’s four embedded experiment figures match the generated project figures.
- The public repository and its README and report links were reachable without signing in. The README identifies the course, the project, and both team members.
- The tracked repository excludes the raw MovieLens ratings and archives. A pattern-based scan found no credential-like strings in tracked text; this is not a guarantee against every possible secret.

## Limitations and remaining context

- The experiment uses one historical dataset, one split, one initialization seed, a limited parameter grid, and a simple global-mean baseline. These tests do not establish a formal generalization guarantee or performance on a different dataset.
- Test-grid results were exposed only after validation selection and are exploratory. A new holdout is needed for further test-driven model selection.
- Dependency requirements use version ranges; exact byte-for-byte reproduction on other machines or versions is not guaranteed.
- On the test computer, Python's default certificate store did not verify the GroupLens connection. The project downloader resolves this for its own HTTPS request using the `certifi` trust bundle while keeping certificate and hostname verification enabled. The system-wide certificate configuration was not changed.

## Key files

- [Project README](README.md)
- [Final project report (PDF)](report/Final_MovieLens_Project_Report.pdf)
- [Grid results](results/results.csv) and [full summary](results/summary.json)
- [Validation grid figure](results/validation_grid.png), [test grid figure](results/test_grid.png), and [training curves](results/training_curves.png)
- [Source code](src/) and [automated tests](tests/test_recommender.py)
