import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,y_true = make_blobs(n_samples=300,centers=4,cluster_std=1.2,random_state=42)

class KMeans:
    def __init__(self,k=3,max_iters=100,tol=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        
    def init_centroids(self,X):
        idx = np.random.choice(len(X), self.k,replace=False)
        return X[idx]
    
    def assign_clusters(self,X,centroids):
        distances = np.linalg.norm(X[:,None] - centroids,axis=2)
        return np.argmin(distances,axis=1)
        
    def update_centroids(self,X,labels):
        new_cen = []
        for i in range(self.k):
            points = X[labels == i]
            if len(points) == 0:
                new_cen.append(X[np.random.randint(0,len(X))])
            else:
                new_cen.append(points.mean(axis=0))
        return np.array(new_cen)
    
    def fit(self,X):
        self.centroids = self.init_centroids(X)
        
        for _ in range(self.max_iters):
            labels = self.assign_clusters(X,self.centroids)
            new_cen = self.update_centroids(X,labels)
            
            if np.linalg.norm(self.centroids - new_cen) < self.tol:
                break
            
            self.centroids = new_cen
            
        self.labels_ = labels
        
    def predict(self,X):
        return self.assign_clusters(X,self.centroids)
    
kmeans = KMeans(k=4)
kmeans.fit(X)
labels = kmeans.labels_

plt.scatter(X[:,0],X[:,1],c=labels)
plt.scatter(kmeans.centroids[:,0],kmeans.centroids[:,1],s=200,marker='X')
plt.title("K-Means")
plt.show()