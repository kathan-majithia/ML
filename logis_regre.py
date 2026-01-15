import numpy as np
from sklearn import linear_model
import matplotlib.pyplot as plt

X = np.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92, 4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1,1)

y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

logr = linear_model.LogisticRegression()

logr.fit(X,y)

pred = logr.predict(np.array([5.46]).reshape(-1,1))

print(pred)

# Plot the logistic regression
x_line = np.arange(X.min() - 1, X.max() + 1, 0.01).reshape(-1, 1)
y_line = logr.predict_proba(x_line)[:, 1]

plt.figure(figsize=(10, 6))
plt.scatter(X[y == 0], y[y == 0], color='red', label='Class 0', s=100)
plt.scatter(X[y == 1], y[y == 1], color='blue', label='Class 1', s=100)
plt.plot(x_line, y_line, color='green', linewidth=2, label='Logistic Curve')
plt.xlabel('X')
plt.ylabel('Probability')
plt.title('Logistic Regression')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()