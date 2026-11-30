# Feedforward Neural Network on the Breast Cancer Dataset

A feedforward neural network (FFNN) built with TensorFlow/Keras that predicts whether a tumor is malignant or benign from the Wisconsin Breast Cancer Diagnostic dataset. Made for an artificial neural networks college course.

## What the notebook does

1. Loads `breast_cancer_dataset.csv`, checks for null values and drops the `id` and `Unnamed: 32` columns.
2. Encodes the diagnosis column (M for malignant, B for benign).
3. Scales the features and splits train and test data.
4. Builds, trains and evaluates the network, then reports accuracy.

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
