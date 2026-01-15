import numpy as np
from sklearn.datasets import  load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(iris.data,iris.target,test_size=0.3, random_state=42)

dtc = DecisionTreeClassifier()

dtc.fit(X_train,y_train)

y_pred = dtc.predict(X_test)

print("Accuracy : ",np.sum(y_pred == y_test) / len(y_test))

plt.figure(figsize=(20,10))
plot_tree(dtc,filled=True,feature_names=iris.feature_names,class_names=iris.target_names)
plt.show()