import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs

X,_ = make_blobs(n_samples=300,centers=4,cluster_std=1.2,random_state=42)

class Optics:
    def __init__(self,eps=2.0,min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        
    def fit(self,X):
        n = len(X)
        
        self.reachability = np.full(n,np.inf)
        self.core_dist = np.full(n,np.inf)
        self.processed = np.zeros(n,dtype=bool)
        
        self.ordering = []
        
        for i in range(n):
            if not self.processed[i]:
                self.expand_cluster_order(X,i)
        
    def region_query(self,X,idx):
        distances = np.linalg.norm(X - X[idx], axis=1)
        return np.where(distances <= self.eps)[0]
    
    def expand_cluster_order(self,X,idx):
        neighbors = self.region_query(X,idx)
        self.processed[idx] = True
        self.ordering.append(idx)
        
        if len(neighbors) >= self.min_samples:
            self.core_dist[idx] = self.core_distance(X,idx,neighbors)
            seeds = []
            
            self.update(X,idx,neighbors,seeds)
            
            while seeds:
                seeds.sort(key=lambda x:x[1])
                current,_ = seeds.pop(0)
                
                if self.processed[current]:
                    continue
                
                neighbors2 = self.region_query(X,current)
                self.processed[current] = True
                self.ordering.append(current)
                
                if len(neighbors2) >= self.min_samples:
                    self.core_dist[current] = self.core_distance(X,current,neighbors2)
                    self.update(X,current,neighbors2,seeds)
                    
    def core_distance(self,X,idx,neighbors):
        d = np.linalg.norm(X[neighbors] - X[idx],axis=1)
        return np.sort(d)[self.min_samples - 1]
    
    def update(self,X,idx,neighbors,seeds):
        for n in neighbors:
            if not self.processed[n]:
                new_reach = max(self.core_dist[idx], np.linalg.norm(X[n] - X[idx]))
                
                if self.reachability[n] == np.inf:
                    self.reachability[n] = new_reach
                    seeds.append((n,new_reach))
                    
                elif new_reach < self.reachability[n]:
                    self.reachability[n] = new_reach
                    
    def extract_clusters(self,threshold):
        labels = np.full(len(X),-1)
        cluster_id = 0
        
        for i in self.ordering:
            if self.reachability[i] > threshold:
                cluster_id += 1
            labels[i] = cluster_id
            
        self.labels_ = labels
        return labels
            

    
optics = Optics(eps=2.0,min_samples=5)
optics.fit(X)

plt.scatter(X[:,0],X[:,1],c=optics.extract_clusters(threshold=1.0))
plt.title("Optics")
plt.show()