from sklearn import linear_model
import matplotlib.pyplot as plt
import numpy as np

X = np.array([0.00, 0.53, 1.05, 1.58, 2.11, 2.63, 3.16, 3.68, 4.21, 4.74, 5.26, 5.79, 6.32, 6.84, 7.37, 7.89, 8.42, 8.95, 9.47, 10.00]).reshape(-1, 1)

y = np.array([1.2, 2.1, 2.9, 4.0, 4.6, 5.5, 6.3, 7.1, 8.0, 8.9, 9.5, 10.4, 11.3, 12.0, 13.0, 13.9, 14.6, 15.5, 16.2, 17.1])

reg = linear_model.LinearRegression().fit(X, y)

print("R² score:", reg.score(X, y))
print("Coef :", reg.coef_)
print("Intercept :", reg.intercept_)

# Predict values for X
y_pred = reg.predict(X)

# Plot
plt.scatter(X, y, color='red')
plt.plot(X, y_pred, color='black', linewidth=3)
plt.xlabel('Feature')
plt.ylabel('Target')
plt.show()