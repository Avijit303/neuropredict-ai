# Research Protocol

## Purpose

NeuroPredict AI provides a repeatable baseline workflow for tabular classification and regression. The included equipment-failure example is synthetic and exists to demonstrate the workflow, not to represent a validated industrial dataset.

## Experimental workflow

1. Inspect the dataset and select one target column.
2. Remove rows with missing target values.
3. Separate features and target.
4. Create a hold-out test partition using a fixed random seed.
5. Fit imputers, scalers, and categorical encoders inside scikit-learn pipelines.
6. Compare three baseline models using cross-validation on the training partition.
7. Fit each model on the complete training partition.
8. Evaluate once on the held-out test partition.
9. Calculate permutation importance on the held-out data.
10. Export the best fitted pipeline and experiment metadata.

## Leakage controls

- The hold-out test partition is not used during model selection or preprocessing fit.
- Preprocessing is embedded in each pipeline, so each cross-validation fold fits its own transformations.
- The random seed, test proportion, and requested fold count are recorded.
- Model selection is based on mean cross-validation weighted F1 for classification or mean cross-validation R² for regression, calculated only on the training partition.
- Hold-out test metrics are reported for final evaluation and are not used to select the best baseline.

## Metrics

### Classification

Accuracy, weighted precision, weighted recall, weighted F1, ROC-AUC for binary tasks, and a confusion matrix.

### Regression

Mean absolute error (MAE), root mean squared error (RMSE), and coefficient of determination (R²).

## Interpretation

Permutation importance estimates how much the selected model's score changes when a feature is shuffled. It measures model reliance under the evaluation data and does not establish causation.

## Limitations

- The included data are synthetic.
- The initial model set is a baseline, not an exhaustive benchmark.
- A single hold-out split can be sensitive to sampling.
- Hyperparameter tuning and external validation are not included in version 1.0.
- Real deployments require representative data, domain review, monitoring, and appropriate governance.
