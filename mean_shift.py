import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,_ = make_blobs(n_samples=300,centers=4,cluster_std=1.2,random_state=42)

class MeanShift:
    def __init__(self,bandwidth=2.0,max_iters=100):
        self.bandwidth = bandwidth
        self.max_iters = max_iters
        
    def fit(self,X):
        points = X.copy()
        
        for _ in range(self.max_iters):
            new_points = []
            
            for p in points:
                distances = np.linalg.norm(X - p,axis=1)
                neighbors = X[distances < self.bandwidth]
                
                new_p = neighbors.mean(axis=0)
                new_points.append(new_p)
                
            new_points = np.array(new_points)
            
            if np.linalg.norm(points - new_points) < 1e-3:
                break
            
            points = new_points
            
        centers = []
        for p in points:
            if not any(np.linalg.norm(p - c) < self.bandwidth / 2 for c in centers):
                centers.append(p)
                
        self.centers = np.array(centers)
        
        labels = []
        for x in X:
            d = np.linalg.norm(self.centers - x,axis=1)
            labels.append(np.argmin(d))
            
        self.labels_ = np.array(labels)
        
    def predict(self,X):
        labels = []
        for x in X:
            d = np.linalg.norm(self.centers - x,axis=1)
            labels.append(np.argmin(d))
            
        return np.array(labels)
    
ms = MeanShift(bandwidth=2.0)
ms.fit(X)

plt.scatter(X[:,0],X[:,1],c=ms.labels_)
plt.scatter(ms.centers[:,0],ms.centers[:,1],s=200,marker='X')
plt.title("Mean Shift")
plt.show()