from sklearn import linear_model
import matplotlib.pyplot as plt
import numpy as np

X = np.array([[0], [1], [0]])
y = np.array([0, 1, 1])

reg = linear_model.LassoLars(alpha=0.1)

reg.fit(X, y)

print(reg.predict([[1]]))

plt.scatter(X[:, 0], y, color='red')
plt.plot(X[:, 0], reg.predict(X), color='black', linewidth=3)
plt.xlabel('Feature 0')
plt.ylabel('Target')
plt.show()