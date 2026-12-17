"""Shared data loading and cleaning for all models.

TODO:
- load and merge data/dataset-of-{60,70,80,90,00,10}s.csv, add `decade` feature
- drop identifier columns from the features (keep `artist` for grouping only)
- de-duplicate the 546 repeated URIs: keep one copy; drop both if labels disagree
- flag implausible values (tempo == 0, time_signature == 0, extreme duration_ms)
"""
