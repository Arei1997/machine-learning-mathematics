"""Stage 2: run python stage2_numpy.py with NumPy installed."""
import numpy as np

np.set_printoptions(precision=5, suppress=True)


def numerical_gradient(f, x, h=1e-5):
    """Perturb one input at a time. f returns a scalar."""
    x = np.asarray(x, dtype=float)
    grad = np.empty_like(x)
    for index in np.ndindex(x.shape):
        step = np.zeros_like(x)
        step[index] = h
        grad[index] = (f(x + step) - f(x - step)) / (2 * h)
    return grad


def check_gradient(f, x, expected):
    measured = numerical_gradient(f, x)
    print("Numerical gradient:", measured)
    np.testing.assert_allclose(measured, expected, atol=1e-7)


# 1-3. Slopes and a maximum
print("\n=== Scalar derivatives ===")
check_gradient(lambda x: x**2, 2, 4)
check_gradient(lambda x: 1 / (1 + np.exp(-x)), 0, 0.25)


def log_likelihood(theta):
    return 3 * np.log(theta) + 2 * np.log1p(-theta)


for theta in (0.5, 0.6, 0.7):
    print("theta:", theta, "log likelihood:", log_likelihood(theta))
    check_gradient(log_likelihood, theta, 3 / theta - 2 / (1 - theta))


# 4 and 6. First- and second-order changes
def loss(point):
    x, y = point
    return x**2 + x*y + 2*y**2


print("\n=== Gradient, curvature and step size ===")
point = np.array([1., 2.])
grad = np.array([4., 9.])
H = np.array([[2., 1.], [1., 4.]])
check_gradient(loss, point, grad)
for h in (np.array([0.09, -0.04]), -0.1 * grad, -grad):
    linear = loss(point) + grad @ h
    quadratic = linear + 0.5 * h @ H @ h
    print("step:", h, "linear:", linear, "actual:", loss(point + h))
    np.testing.assert_allclose(quadratic, loss(point + h))


# 5. One Jacobian row per output
def features(point):
    x, y = point
    return np.array([x*y, x + y**2])


print("\n=== Jacobian and backward pass ===")
J = np.stack([numerical_gradient(lambda p: features(p)[i], point) for i in range(2)])
print("Jacobian:\n", J)
np.testing.assert_allclose(J, [[2, 1], [1, 4]])
upstream = np.array([3., -1.])
check_gradient(lambda p: upstream @ features(p), point, J.T @ upstream)

# 7. Least squares
print("\n=== The Stage 1 line ===")
A = np.array([[1, 0], [1, 1], [1, 2]])
b = np.array([1, 2, 2])
fit = np.linalg.lstsq(A, b, rcond=None)[0]
print("Intercept and slope:", fit)
np.testing.assert_allclose(fit, [7/6, 1/2])
for w in (point, fit):
    check_gradient(lambda v: 0.5 * np.sum((A @ v - b)**2), w, A.T @ (A @ w - b))

# 8. A binary label of one gives loss log(1 + exp(-z)).
print("\n=== Backpropagation ===")
x = np.array([2., -1.])
check_gradient(lambda w: np.logaddexp(0, -(w @ x)), point, -0.5 * x)

# Test the matrix rule with a scalar loss g.T @ (W @ x).
W = np.arange(6.).reshape(2, 3)
x = np.array([3., 0., 1.])
g = np.array([2., -1.])
check_gradient(lambda weights: g @ (weights @ x), W, np.outer(g, x))

# 9. Right-endpoint rectangles for 2x on [0, 1]
print("\n=== Integration ===")
for n in (4, 40, 400, 4000):
    endpoints = np.arange(1, n + 1) / n
    area = (2 * endpoints).sum() / n
    print(n, "rectangles give", area)
    np.testing.assert_allclose(area, 1 + 1/n)
