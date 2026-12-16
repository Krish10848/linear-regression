import numpy as np
class Lasso:
    def __init__(self,alpha=0.05,lr=0.01,epochs=10000):
        self.alpha = alpha
        self.lr = lr
        self.epochs = epochs
        self.x_mean = None
        self.x_std = None
        self.w = None
        self.c = 0
        self.cost = None
        self.n = 0

    def preprocess(self,filepath):
        data = np.loadtxt(filepath,delimiter=',',skiprows=1)
        Y = data[:,-1]
        X = data[:,:-1]
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0)
        X = (X-self.x_mean)/self.x_std
        self.n = X.shape[1]
        self.w = np.zeros(self.n)
        return X,Y

    def fit(self,X,y):
        for epoch in range(self.epochs):
            self.total_cost = 0
            for i in range(len(X)):
                y_new = X[i] @ self.w + self.c
                error = y[i] - y_new
                for j in range(self.n):
                    z = self.w[j] + self.lr*error*X[i,j] - self.lr*self.alpha*self.w[j]
                    t = self.lr * self.alpha
                    self.w[j] = max(z-t,0)-max(-z-t,0)
                self.c += self.lr*error
                self.total_cost += error**2
            self.cost = self.total_cost/len(X) + self.alpha*np.sum(abs(self.w)) + self.alpha*np.sum(self.w **2)

    def predict(self,X_new):
        X_new = (X_new - self.x_mean)/self.x_std
        return X_new@self.w + self.c

    def show(self):
        print(f"Weights: {self.w}")
        print(f"Intercept: {self.c:.4f}")
        line = "y = "
        for j in range(len(self.w)):
            line += f"{self.w[j]:.4f}*X{j+1} + "
        line += f"{self.c:.4f}"
        print(line)   


model = Lasso(alpha=0.05, lr=0.01, epochs=10000)
X, y = model.preprocess('data.csv')
model.fit(X, y)
model.show()

X_new = np.loadtxt('new_data.csv', delimiter=',', skiprows=1)
print(model.predict(X_new))   