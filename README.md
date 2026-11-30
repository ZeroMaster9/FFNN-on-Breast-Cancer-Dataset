# Feedforward Neural Network on the Breast Cancer Dataset

A feedforward neural network (FFNN) built with TensorFlow/Keras that predicts whether a tumor is malignant or benign from the Wisconsin Breast Cancer Diagnostic dataset. Made for an artificial neural networks college course.

## What the notebook does

1. Loads `breast_cancer_dataset.csv`, checks for null values and drops the `id` and `Unnamed: 32` columns.
2. Encodes the diagnosis column (M for malignant, B for benign).
3. Splits the data into 70% training and 30% test (stratified), then scales all 30 features with a scaler fitted on the training data only.
4. Builds, trains and evaluates the network, then compares it with a bigger variant on the same split.

## Result

Measured by running the notebook from top to bottom (Python 3.10, TensorFlow 2.21, scikit-learn 1.7, random seed 42): test accuracy **0.9532** on the 171 held-out rows, for both the first model and the bigger variant. Precision and recall are 0.97 and 0.95 for benign, 0.92 and 0.95 for malignant. The numbers move a little between runs and library versions. The notebook keeps its outputs, so you can see them without running it.

## What was fixed

The earlier version scored about 0.45 to 0.47, which is chance level. Causes found in the notebook:

- Predictions used a threshold of 0.0001 instead of 0.5, so almost every tumor was labelled malignant. (Reproduced: accuracy then equals the share of malignant cases in the test set, 0.339.)
- Only 5 of the 30 features were scaled, and the unscaled ones have very different ranges.
- The `diagnosis` label was left in the input features (data leak).
- The scaler was fitted on all rows before the split.
- The bigger variant ended in an `elu` output with binary cross-entropy instead of a sigmoid, used a different split from the first model, and the "conclusion" retrained the first model on that other split.
- 1000 and 999 epochs were far more than needed. Now 100.

## Dataset

[Breast Cancer Wisconsin (Diagnostic) Data Set on Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). A copy is in `FFNN_Ahmed_217380/breast_cancer_dataset.csv`.

## Requirements

Python 3.8 or later, Jupyter, and: `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`.

## Run it

1. Clone the repository.
2. Open `FFNN_Ahmed_217380/FFNN.ipynb` from inside that folder.
3. Run the cells in order.

## License

GPL-3.0. See `LICENSE`.
