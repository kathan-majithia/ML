import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,_ = make_blobs(n_samples=300,centers=4,cluster_std=1.2,random_state=42)

class DBSCAN:
    def __init__(self,eps=0.8,min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        
    def fit(self,X):
        n = len(X)
        labels = np.full(n,-1)
        visited = np.zeros(n,dtype=bool)
        
        cluster_id = 0
        
        for i in range(n):
            if visited[i]:
                continue
            
            visited[i] = True
            neighbors = self.region_query(X,i)
            
            if len(neighbors) < self.min_samples:
                labels[i] = -1
                
            else:
                self.expand_cluster(X,labels,visited,i,neighbors,cluster_id)
                cluster_id += 1
                
        self.label_ = labels
        
    def region_query(self,X,idx):
        distances = np.linalg.norm(X - X[idx], axis=1)
        return np.where(distances <= self.eps)[0]
    
    def expand_cluster(self,X,labels,visited,idx,neighbors,cluster_id):
        labels[idx] = cluster_id
        
        i = 0
        while i < len(neighbors):
            point = neighbors[i]
            
            if not visited[point]:
                visited[point] = True
                new_neighbor = self.region_query(X,point)
                
                if len(new_neighbor) >= self.min_samples:
                    neighbors = np.concatenate((neighbors,new_neighbor))
                    
            if labels[point] == -1:
                labels[point] = cluster_id
                
            i += 1
            
    def predict(self,X):
        return self.label_
    
dbscan = DBSCAN(eps=0.8,min_samples=5)
dbscan.fit(X)

plt.scatter(X[:,0],X[:,1],c=dbscan.label_)
plt.title("DBSCAN")
plt.show()