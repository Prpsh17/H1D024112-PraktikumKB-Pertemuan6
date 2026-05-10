# Import library
import numpy as np

# Inisialisasi input dan target
X = np.array([[1,1], [1,-1], [-1,1], [-1,-1]])
t = np.array([[1], [1], [1], [-1]])
# Pemanggilan model Perceptron
model = Perceptron(alpha=0.01, epoch=50)
model.fit(X, t)