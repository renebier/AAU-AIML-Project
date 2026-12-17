"""Feature encoding and scaling as sklearn transformers (fitted inside each CV fold).

TODO:
- one-hot: key, time_signature (mode is already binary)
- decade: numeric for tree models, one-hot for logistic regression / SVM
- log1p + standardise skewed features (duration_ms, speechiness,
  instrumentalness, liveness) for logistic regression / SVM
- raw features for tree models
"""
