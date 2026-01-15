import numpy as np

X = np.random.randn(20,2)

y = np.array([1.5,-2.0])

bias = 0.5

linear_com = X @ y + bias

prob = 1 / (1 + np.exp(-linear_com))

yl = (prob > 0.5).astype(int)

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z,-500,500)))

def log_reg(X,y,learn_rate=0.01,epochs=100):
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)
    
    bias = 0
    
    for _ in range(epochs):
        linear_out = X @ weights + bias
        preds = sigmoid(linear_out)
        
        dw = (1 / n_samples) * X.T @ (preds - y)
        db = (1 / n_samples) * np.sum(preds - y)
        
        weights -= learn_rate * dw
        bias -= learn_rate * db
        
    return weights,bias

weight, biasl = log_reg(X,yl)

print("True weight : ",y)
print("Learned weight : ",weight)
print("True bias : ",bias)
print("Learned bias : ",biasl)
