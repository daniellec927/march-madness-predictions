# March Madness Predictions

Machine-learning models that predict the outcomes of NCAA men's and women's
basketball tournament games for Kaggle's **March Machine Learning Mania 2026**
competition. The notebook builds a unified game dataset, engineers features from
regular-season and tournament history, trains several models, and generates a
bracket-ready `submission.csv`.

## Approach

- **Data** — merges Kaggle's Massey Ordinals, regular-season, and tournament
  results into a unified per-game dataset.
- **Feature engineering** — team strength, seeding, and historical performance features.
- **Models** — logistic regression and ridge baselines, plus neural networks
  (`MLPClassifier` / `MLPRegressor`) tuned with `GridSearchCV` and time-series-aware
  validation (`TimeSeriesSplit`).
- **Evaluation** — log loss, Brier score, ROC AUC, and accuracy.
- **Output** — Kaggle-format predictions (`Season_Team1_Team2`) written to `submission.csv`.

## Tech stack

Python · scikit-learn · pandas · NumPy · matplotlib · seaborn · graphviz

## Getting started

```bash
pip install -r requirements.txt
jupyter notebook march_madness_predictions.ipynb
```

The first cells download the competition data (a public Google Drive mirror of the
Kaggle dataset) into `data/` via `gdown`, so no manual dataset setup is required.
The data is also available directly from the
[Kaggle competition page](https://www.kaggle.com/competitions/march-machine-learning-mania-2026).

## Credits

The initial data-merge and EDA build on
[this public Kaggle notebook](https://www.kaggle.com/code/d1ffic00lt/full-data-merge-eda).
AI coding assistants were used to help write and debug parts (bracket generation and submission section) of the code (not the analysis).