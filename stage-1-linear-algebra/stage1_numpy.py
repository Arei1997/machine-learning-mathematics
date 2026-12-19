"""Stage 1 companion exercises: linear algebra in NumPy.

Each section matches a section of the Stage 1 notes. Run with: python stage1_numpy.py
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def section(title):
    print(f"\n=== {title} ===")


# 1. Matrix multiplication by hand (three nested loops = the sigma formula)
section("Matrix multiplication by hand")


def matmul(A, B):
    m, n = A.shape
    n2, p = B.shape
    assert n == n2, "inner dimensions must match"
    C = np.zeros((m, p))
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i, j] += A[i, k] * B[k, j]
    return C


A = np.array([[1, 2], [3, 4]], dtype=float)
B = np.array([[5, 6], [7, 8]], dtype=float)
print(matmul(A, B))
print("matches A @ B:", np.allclose(matmul(A, B), A @ B))


# 2. Gaussian elimination with back substitution
section("Gaussian elimination")


def gaussian_solve(A, b):
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)
    for col in range(n):
        # partial pivoting: swap in the row with the largest pivot
        pivot = col + np.argmax(np.abs(A[col:, col]))
        A[[col, pivot]] = A[[pivot, col]]
        b[[col, pivot]] = b[[pivot, col]]
        for row in range(col + 1, n):
            factor = A[row, col] / A[col, col]
            A[row, col:] -= factor * A[col, col:]
            b[row] -= factor * b[col]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


A = np.array([[1, 1, 1], [2, 1, -1], [1, -1, 2]])
b = np.array([6, 1, 5])
print("x =", gaussian_solve(A, b), " (expected [1, 2, 3])")


# 3. Rank and null space
section("Rank and null space")
M = np.array([[1, 2], [2, 4]])
print("rank:", np.linalg.matrix_rank(M))
print("M @ [2, -1] =", M @ np.array([2, -1]), " (null space vector)")


# 4. Projection onto a line
section("Projection onto a line")
a = np.array([1.0, 1.0])
b = np.array([2.0, 3.0])
p = (a @ b) / (a @ a) * a
print("projection p =", p)
print("error . a =", (b - p) @ a, " (should be 0)")


# 5. Least squares: normal equations vs lstsq
section("Least squares line fit")
X = np.array([[1, 0], [1, 1], [1, 2]], dtype=float)
y = np.array([1, 2, 2], dtype=float)
theta_normal = np.linalg.solve(X.T @ X, X.T @ y)
theta_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
print("normal equations:", theta_normal)
print("np.linalg.lstsq: ", theta_lstsq)


# 6. Gram-Schmidt
section("Gram-Schmidt")


def gram_schmidt(V):
    Q = []
    for v in V.T:
        w = v - sum((q @ v) * q for q in Q)
        Q.append(w / np.linalg.norm(w))
    return np.column_stack(Q)


V = np.array([[1, 1], [1, 0], [0, 1]], dtype=float)
Q = gram_schmidt(V)
print(Q)
print("Q^T Q =\n", Q.T @ Q)


# 7. Eigenvalues and diagonalisation
section("Eigendecomposition")
S = np.array([[3, 1], [1, 3]], dtype=float)
vals, vecs = np.linalg.eigh(S)
print("eigenvalues:", vals)
print("eigenvectors (columns):\n", vecs)
print("rebuild Q Lambda Q^T:\n", vecs @ np.diag(vals) @ vecs.T)
print("trace = sum of eigenvalues:", np.trace(S), vals.sum())
print("det = product of eigenvalues:", np.linalg.det(S), vals.prod())


# 8. SVD and low-rank approximation
section("SVD")
A = np.array([[3, 0], [4, 5]], dtype=float)
U, s, Vt = np.linalg.svd(A)
print("singular values:", s, " (expected 3*sqrt(5), sqrt(5))")
print("rebuild U Sigma V^T:\n", U @ np.diag(s) @ Vt)
A1 = s[0] * np.outer(U[:, 0], Vt[0])
print("best rank-1 approximation:\n", A1)


# 9. PCA from scratch
section("PCA")
rng = np.random.default_rng(0)
data = rng.normal(size=(200, 2)) @ np.array([[3, 0], [2, 0.5]])
centred = data - data.mean(axis=0)
_, s, Vt = np.linalg.svd(centred, full_matrices=False)
explained = s**2 / np.sum(s**2)
print("principal directions (rows):\n", Vt)
print("variance explained:", explained)
projected = centred @ Vt[0]
print("first 5 points on PC1:", projected[:5])
