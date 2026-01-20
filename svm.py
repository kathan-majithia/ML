import pandas as pd
import numpy as np
from sklearn import svm,datasets
import matplotlib.pyplot as plt

iris = datasets.load_iris()

# X,y = datasets.make_blobs(n_samples=100, centers=2, random_state=42,cluster_std=0.5)
X,y = iris.data[:,:2],iris.target

x_min,x_max = X[:,0].min() - 1,X[:,0].max() + 1
y_min,y_max = X[:,1].min() - 1,X[:,1].max() + 1

h = (x_max / x_min) / 100

xx,yy = np.meshgrid(np.arange(x_min,x_max,h),np.arange(y_min,y_max,h))

X_plot = np.c_[xx.ravel(), yy.ravel()]

svc = svm.SVC(kernel='poly',C=1).fit(X,y)

Z = svc.predict(X_plot)

Z = Z.reshape(xx.shape)

plt.figure(figsize=(15,5))
plt.subplot(121)
plt.contour(xx,yy,Z,cmap=plt.cm.tab10,alpha=0.3)
plt.scatter(X[:,0],X[:,1],c=y,cmap=plt.cm.Set1)
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.xlim(xx.min(),xx.max())
plt.title("SVC with linear Kernel")
plt.show()

# plt.scatter(X[:,0],y[:,1],c=y,s=50,cmap='summer')

# xfit = np.linspace(-1,3.5)

# plt.plot([0.6],[2.1],'x',color='black',markeredgewidth=4,markersize=12)

# for m,b in [(1,0.65),(0.5,1.6),(-0.2,2.9)]:
#     plt.plot(xfit, m * xfit + b,'-k')
    
# plt.xlim(-1,3.5)
# plt.show()