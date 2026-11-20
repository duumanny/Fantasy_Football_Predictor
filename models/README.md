# Trained model artifacts

Run `python -m src.modeling` after preparing `data/processed/model_features_ppr.parquet`.
The trained estimator is written to `models/weekly_points_model_ppr.joblib`.

This folder is ignored by Git; retrain locally or share a trusted exported file
if needed. Never open a joblib artifact obtained from an untrusted source,
because deserialization can execute arbitrary code.

The model predicts fantasy points **conditional on appearing in the weekly
player stats**. It does not yet estimate injury availability, calibration,
trade-win probabilities, or multiweek intervals.
