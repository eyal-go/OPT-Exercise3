import numpy as np
from scipy.sparse import random
import scipy.sparse as sparse
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular

def FwdSub(L: np.array, b: np.array) -> np.array:
#Assume L is square lower triangular with no 0s on the diagonal

    n = L.shape[0]
    x = np.zeros(n)
    for i in range(0, n, 1):
        row_sum = 0
        for j in range(0, i, 1):
            row_sum += L[i,j]*x[j]
        x[i] = (b[i] - row_sum)/L[i,i]

    return x


def Jacobi(A: np.array, w: float, b: np.array, maxIter: int, e: float, cc: float) -> tuple[np.array, int, list]:
    #Preprocess info, assume A has no 0's on the diagonal.
    n = A.shape[0]
    A_diag = A.diagonal()
    D = w * (1 / A_diag)
    errors = []

    x = np.zeros(n)
    for k in range(0, maxIter, 1):
        x_k = np.copy(x)
        col_sum = (A @ x_k) - (A_diag * x_k)
        x = (1-w)*x_k + D*(b - col_sum)
        errors.append(np.linalg.norm((A @ x) - b))    
        if(CheckConvergence(x, x_k, e)):
            return x, k, errors       
    return x, maxIter, errors

def GaussSeidel(A: np.array, b: np.array, maxIter: int, e: float, cc: float) -> tuple[np.array, int, list]:
    n = A.shape[0]
    x = np.zeros(n)
    errors = []
    A = A.toarray()
    LD = np.tril(A)

    for k in range(0, maxIter, 1):
        x_k = np.copy(x)
        x = x_k + solve_triangular(LD, (b - (A @ x_k)), lower=True)
        errors.append(np.linalg.norm((A @ x) - b))     
        if(CheckConvergence(x, x_k, e)):
            return x, k, errors      
    return x, maxIter, errors 

def SteepestDescent(A: np.array, b: np.array, maxIter: int, e: float, cc: float) -> tuple[np.array, int, list]:
    n = A.shape[0]
    x = np.zeros(n)
    r = np.copy(b)
    errors = []

    for k in range(0, maxIter, 1):
        x_k = np.copy(x)
        Ar_prev = np.matmul(A, r)
        alpha = (np.dot(r, r)) / (np.dot(r, Ar_prev))
        x = x + alpha*r
        r = r - alpha*Ar_prev
        errors.append(np.linalg.norm(A @ x - b))
        if(CheckConvergence(x, x_k, e)):
            return x, k, errors       
    return x, maxIter, errors 

def CheckConvergence(x_curr: np.array, x_prev: np.array, e: float) -> bool:
    dist = x_curr - x_prev
    if(np.linalg.norm(dist)/np.linalg.norm(x_curr) < e):
        return True
    
    return False

n = 256
A = random(n, n, 5 / n, dtype=float)
v = np.random.rand(n)
v = sparse.spdiags(v, 0, v.shape[0], v.shape[0], 'csr')
A = A.transpose() * v * A + 0.1*sparse.eye(n)
b = np.random.randn(n)

wj = 0.8
xj, kj, ej = GaussSeidel(A, b, 100, 0.1, 5)

plt.semilogy(ej)
plt.xlabel("Iteration No.")
plt.ylabel("||Ax - b||")
plt.title("Gauss Seidel convergence")
plt.show()

