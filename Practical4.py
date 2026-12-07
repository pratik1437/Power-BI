from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

iris = load_iris()
X = iris.data

model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

plt.scatter(X[:,0], X[:,1], c=model.labels_,
            cmap='rainbow', marker='o', s=50)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("K-Means Clustering")
plt.show()