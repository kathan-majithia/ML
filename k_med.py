import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,_ = make_blobs(n_samples=300,centers=4,cluster_std=1.2,random_state=42)

class KMedoids:
    def __init__(self,k=4,max_iters=100):
        self.k = k
        self.max_iters = max_iters
        
    def init_med(self,X):
        idx = np.random.choice(len(X),self.k,replace=False)
        return X[idx]
    
    def assign_cluster(self,X,medoid):
        dis = np.linalg.norm(X[:,None] - medoid, axis=2)
        return np.argmin(dis,axis=1)
    
    def update_medoid(self,X,labels):
        new_med = []
        
        for i in range(self.k):
            cluster_points = X[labels == i]
            
            if len(cluster_points) == 0:
                new_med.append(X[np.random.randint(0,len(X))])
                continue
            
            distances = np.sum(np.linalg.norm(cluster_points[:,None] - cluster_points,axis=2),axis=1)
            
            med = cluster_points[np.argmin(distances)]
            new_med.append(med)
            
        return np.array(new_med)
    
    def fit(self,X):
        self.medoid = self.init_med(X)
        
        for _ in range(self.max_iters):
            labels = self.assign_cluster(X,self.medoid)
            new_mod = self.update_medoid(X,labels)
            
            if np.all(self.medoid == new_mod):
                break
            
            self.medoid = new_mod
            
        self.label_ = labels
        
    def predict(self,X):
        return self.assign_cluster(X,self.medoid)
    
km = KMedoids(k=3)
km.fit(X)

plt.scatter(X[:,0],X[:,1], c=km.label_)
plt.scatter(km.medoid[:,0], km.medoid[:,1], s=200,marker='X')
plt.title("K-medoids from Scratch")
plt.show()