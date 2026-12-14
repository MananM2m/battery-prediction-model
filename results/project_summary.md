# Project Summary

Synthetic dataset: 3,000 observations; 2,340 training, 660 holdout. Generator seed 123, split seed 42.

Models selected by training-only group cross-validation: Linear Regression for both targets.

- Power holdout RMSE: 0.02532 W; R²: 0.999878.
- Conditional runtime holdout RMSE: approximately zero minutes.

These results reflect synthetic equations, not validated physical battery performance. The physics baseline matches or outperforms the learned models. See metrics/metrics.csv.
