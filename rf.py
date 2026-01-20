import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.metrics import confusion_matrix

def gini(y):
    counts = np.bincount(y)
    probs = counts / len(y)
    return 1 - np.sum(probs ** 2)

def split(X,y,feature,threshold):
    left = X[:,feature] <= threshold
    right = X[:,feature] > threshold
    
    return X[left],X[right],y[left],y[right]

class DecisionTree:
    def __init__(self,max_depth=10,n_features=None):
        self.max_depth = max_depth
        self.n_features = n_features
        self.tree = None
        
    def best_split(self,X,y):
        best_gini = 1
        best_feature, best_thres = None,None
        
        features = np.random.choice(X.shape[1], self.n_features, replace=False)
        
        for f in features:
            thr = np.unique(X[:,f])
            for t in thr:
                _,_,yl,yr = split(X,y,f,t)
                if len(yl) == 0 or len(yr) == 0:
                    continue
                g = (len(yl)/len(y))*gini(yl) + (len(yr)/len(y))*gini(yr)
                
                if g < best_gini:
                    best_gini = g
                    best_feature = f
                    best_thres = t
                    
        return best_feature,best_thres
    
    def build(self,X,y,depth=0):
        if(len(set(y)) == 1) or depth >= self.max_depth:
            return Counter(y).most_common(1)[0][0]
        
        fea,thr = self.best_split(X,y)
        
        if fea is None:
            return Counter(y).most_common(1)[0][0]
        
        Xl,Xr,yl,yr = split(X,y,fea,thr)
        
        return {
            "feature":fea,
            "thres":thr,
            "left":self.build(Xl,yl,depth+1),
            "right":self.build(Xr,yr,depth+1)
        }
        
    def fit(self,X,y):
        self.tree = self.build(X,y)
        
    def predict_one(self,X,node):
        if not isinstance(node,dict):
            return node
        
        if X[node["feature"]] <= node["thres"]:
            return self.predict_one(X,node["left"])
        else:
            return self.predict_one(X,node["right"])
        
    def predict(self,X):
        return np.array([self.predict_one(x,self.tree) for x in X])
            
class RandomForest:
    def __init__(self,n_trees=10,max_depth=10):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []
        
    def bootstrap(self,X,y):
        idx = np.random.choice(len(X),len(X),replace=True)
        return X[idx],y[idx]
    
    def fit(self,X,y):
        self.trees = []
        n_features = int(np.sqrt(X.shape[1]))
        
        for _ in range(self.n_trees):
            Xs,ys = self.bootstrap(X,y)
            tree = DecisionTree(max_depth=self.max_depth, n_features=n_features)
            tree.fit(Xs,ys)
            
            self.trees.append(tree)
            
    def predict(self,X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])
        finals_preds = []
        
        for i in range(len(X)):
            votes = Counter(tree_preds[:,i])
            finals_preds.append(votes.most_common(1)[0][0])
            
        return np.array(finals_preds)
    
iris = load_iris()
X,y = iris.data, iris.target

X_train, X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

rf = RandomForest(n_trees=15,max_depth=6)

rf.fit(X_train,y_train)

y_pred = rf.predict(X_test)

print("Accuracy : ",np.mean(y_pred == y_test))
print("Confusion Matrix \n",confusion_matrix(y_test,y_pred))