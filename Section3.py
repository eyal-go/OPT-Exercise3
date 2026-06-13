import numpy as np
from scipy.sparse import random
import scipy.sparse as sparse
import matplotlib.pyplot as plt

def GMRES(A: np.array, b: np.array, maxIter: int):
    x = np.zeros(A.shape[0])
    residuals = []
    for k in range(0, maxIter, 1):
        rk = b - A @ x
        residuals.append(np.linalg.norm(rk))
        Ark = A @ rk
        ak = np.dot(rk, Ark)/np.dot(Ark, Ark)
        x = x + ak*rk
    return x, residuals

A = np.array([[5, 4, 4, -1, 0],
            [3, 12, 4, -5, -5], 
            [-4, 2, 6, 0, 3], 
            [4, 5, -7, 10, 2], 
            [1, 2, 5, 3, 10]])
b = np.array([1, 1, 1, 1, 1])

x, res = GMRES(A, b, 50)

plt.semilogy(res)
plt.xlabel("Iteration Number")
plt.ylabel("Residual Norm")
plt.grid(True)
plt.show()
