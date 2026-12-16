
# Elastic Net Regression From Scratch

Implementation of Elastic Net Regression using Python and NumPy without Scikit-learn.

## Features
- L1 and L2 regularization
- Supports any number of input features
- Feature standardization
- Sequential weight updates
- Soft-thresholding
- Prediction on new data

## Requirements
- Python 3.x
- NumPy

## Installation

```bash
pip install numpy
```

## Usage

```python
model = Lasso(alpha=0.05, lr=0.01, epochs=10000)

X, y = model.preprocess('data.csv')
model.fit(X, y)
model.show()

X_new = np.loadtxt('new_data.csv', delimiter=',', skiprows=1)
print(model.predict(X_new))
```

## Dataset Format

- The last column of `data.csv` is the target.
- All preceding columns are input features.
- Supports any number of features.
- `new_data.csv` must contain the same features in the same order.

## Hyperparameters

| Parameter | Description |
|---|---|
| alpha | Regularization strength |
| lr | Learning rate |
| epochs | Training iterations |

## Technologies
- Python
- NumPy
