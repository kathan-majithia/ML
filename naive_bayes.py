import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_blobs

X,y = make_blobs(300,2,centers=2,random_state=42,cluster_std=1.5)
plt.scatter(X[:,0],X[:,1],c=y,s=50,cmap='summer')
plt.show()