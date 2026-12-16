# Linear Regression from Scratch

Hand-coded Elastic Net (L1 + L2) with SGD, standardization,
and feature selection. No sklearn.

## Usage
```python
model = Lasso(alpha=0.05, lr=0.01, epochs=10000)
X, y = model.preprocess('data.csv')
model.fit(X, y)
model.show()   
