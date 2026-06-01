import numpy as np

def Jacobi(A: np.array, w: float, b: np.array, maxIter: int) -> tuple[np.array, int]:
    #Preprocess info, assume A has no 0's on the diagonal.
    n = A.shape[0]
    A_diag = A.diagonal()
    D = w * (1 / A_diag)

    x = np.zeros(n)
    for k in range(0, maxIter, 1):
        x_k = np.copy(x)
        for i in range(0, n, 1):
            col_sum = 0
            for j in range(0, n, 1):
                if(j != i):
                    col_sum += A[i, j]*x_k[j]
            x[i] = (1-w)*x_k[i] + D[i]*(b[i] - col_sum)
        #add here stop condition check        

def GaussSeidel(A: np.array, b: np.array, maxIter: int) -> tuple[np.array, int]:
    n = A.shape[0]
    x = np.zeros(n)

    for k in range(0, maxIter, 1):
        for i in range(0, n, 1):
            col_sum = 0
            for j in range(0, n, 1):
                if(j != i):
                    col_sum += A[i, j]*x[j]
                    #As opposed to Jacobi, in GaussSeidel we use the already calculated
                    #entries of x to determine the remaining ones, exempting us from relying
                    #on a seperate copy of our previous guess.
            x[i] = (1/A[i,i]) * (b[i] - col_sum)       
        #Add here stop condition check

def SteepestDescent(A: np.array, b: np.array, maxIter: int) -> tuple[np.array, int]:
    n = A.shape[0]
    x = np.zeros(n)
    r = np.copy(b)

    for k in range(0, maxIter, 1):
        Ar_prev = np.matmul(A, r)
        alpha = (np.dot(r, r)) / (np.dot(r, Ar_prev))
        x = x + alpha*r
        r = r - alpha*Ar_prev
        #Add stop condition check