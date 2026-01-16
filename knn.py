import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = datasets.load_iris()

X = iris.data[:,:2]
y = iris.target

X = StandardScaler().fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.3,random_state=42)

class KNN:
    def __init__(self,k=3):
        self.k = k
        
    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train
        
    def _e_dis(self,x1,x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X_test):
        predictions = []
        for x in X_test:
            distances = []
            
            for i,x_train in enumerate(self.X_train):
                dist = self._e_dis(x,x_train)
                distances.append((dist,self.y_train[i]))
                
            distances.sort(key= lambda x :x[0])
            
            k_nn = distances[:self.k]
            
            labels = [label for _,label in k_nn]
            
            pred = max(set(labels),key=labels.count)
            
            predictions.append(pred)
            
        return np.array(predictions)
    
knn = KNN(k=5)
knn.fit(X_train,y_train)

y_pred = knn.predict(X_test)

accu = np.sum(y_pred == y_test) / len(y_test)

print("Accuracy : ",accu)

x_min,x_max = X[:,0].min() - 1,X[:,0].max() + 1
y_min,y_max = X[:,1].min() - 1,X[:,1].max() + 1

xx,yy = np.meshgrid(np.linspace(x_min,x_max,200),np.linspace(y_min,y_max,200))

grid = np.c_[xx.ravel(), yy.ravel()]

preds = knn.predict(grid)
preds = preds.reshape(xx.shape)

plt.contourf(xx,yy,preds,alpha=0.3)
plt.scatter(X[:,0],X[:,1],c=y,edgecolors='k')
plt.show()