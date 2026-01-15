import numpy as np
from sklearn.kernel_ridge import KernelRidge
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

x_train = np.array([[0,0],[1,1],[1,2],[2,3]])
y_train = np.array([1,1,2,2])
x_test = np.array([[2,2]])

clf = KernelRidge()
clf.fit(x_train,y_train)
print("Predict : ",clf.predict(x_test))

# Plot the kernel ridge regression
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot training data
ax.scatter(x_train[:, 0], x_train[:, 1], y_train, color='blue', s=100, label='Training Data')

# Create mesh for prediction surface
x_min, x_max = x_train[:, 0].min() - 0.5, x_train[:, 0].max() + 0.5
y_min, y_max = x_train[:, 1].min() - 0.5, x_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 20), np.linspace(y_min, y_max, 20))
zz = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

# Plot the surface
ax.plot_surface(xx, yy, zz, alpha=0.5, color='cyan', label='Kernel Ridge Surface')

# Plot test prediction
ax.scatter(x_test[:, 0], x_test[:, 1], clf.predict(x_test), color='red', s=100, marker='^', label='Test Prediction')

ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_zlabel('Output')
ax.set_title('Kernel Ridge Regression')
ax.legend()
plt.show()