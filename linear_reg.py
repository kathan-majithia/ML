from sklearn import linear_model
import matplotlib.pyplot as plt
import numpy as np

X = np.array([[1,1],[1,2],[2,2],[2,3]])

y = np.dot(X, np.array([1,2])) + 3

reg = linear_model.LinearRegression().fit(X,y)

print(reg.score(X,y))
print("Coef :",reg.coef_)

y_pred = reg.predict(X)

# print("Predict : ",reg.predict(np.array([3,6]).reshape(1,-1)))

# print(len(X),len(y))

plt.scatter(X[:, 0], y, color='red')
plt.plot(np.sort(X[:,0]),reg.predict(X[np.argsort(X[:,0])]),color='black',linewidth=3)
plt.xlabel('Feature')
plt.ylabel('Target')
plt.show()