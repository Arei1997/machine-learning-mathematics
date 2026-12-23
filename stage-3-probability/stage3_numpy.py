"""Stage 3: run python stage3_numpy.py with NumPy installed."""
from itertools import product
from math import comb

import numpy as np

rng = np.random.default_rng(42)
np.set_printoptions(precision=5, suppress=True)

# 1-3. Condition on a column, then change the base rate.
print("\n=== Spam and the word ===")
counts = np.array([[80, 20], [90, 810]])  # rows: spam, other
word_rates = counts[:, 0] / counts.sum(axis=1)
print("P(word | class):", word_rates)


def spam_given_word(prior):
    joint = np.array([prior, 1 - prior]) * word_rates
    return joint[0] / joint.sum()


for prior in (0.1, 0.01):
    print("P(spam):", prior, "P(spam | word):", spam_given_word(prior))
np.testing.assert_allclose(spam_given_word(0.1), 80 / 170)

# 4. Sum probabilities of individual strings, then compare with the formula.
print("\n=== All five-flip outcomes ===")
theta = 0.6
n = 5
mass = np.zeros(n + 1)
for flips in product([0, 1], repeat=n):
    mass[sum(flips)] += np.prod([theta if x else 1 - theta for x in flips])
formula = [comb(n, k) * theta**k * (1 - theta)**(n - k) for k in range(n + 1)]
np.testing.assert_allclose(mass, formula)
np.testing.assert_allclose(mass.sum(), 1)
experiments = 100_000
heads = rng.binomial(n, theta, size=experiments)
print("Exact PMF:    ", mass)
print("Simulated PMF:", np.bincount(heads, minlength=n + 1) / experiments)
print("P(K = 3):", mass[3], "Monte Carlo:", np.mean(heads == 3))

# 5 and 7. Generate values with CDF F(x) = x**2 using inverse sampling.
print("\n=== Density 2x on [0, 1] ===")
samples = np.sqrt(rng.random(100_000))
print("P(0.5 < X <= 0.9):", np.mean((samples > 0.5) & (samples <= 0.9)))
print("Mean and variance:", samples.mean(), samples.var())
print("Exact values:", 2/3, 1/18)

# 6-8. Marginalisation and probability-weighted covariance
print("\n=== Two binary features ===")
joint = np.array([[0.4, 0.1], [0.2, 0.3]])
px, py = joint.sum(axis=1), joint.sum(axis=0)
print("Marginals:", px, py)
print("P(Y=1 | X=x):", joint[:, 1] / px)
points = np.array(list(product([0, 1], repeat=2)))
weights = joint.ravel()
mean = weights @ points
centred = points - mean
cov = centred.T @ (weights[:, None] * centred)
print("Covariance:\n", cov)
np.testing.assert_allclose(cov, np.cov(points.T, aweights=weights, ddof=0))
for direction in (np.array([1, 1]), np.array([1, -1])):
    variance = direction @ cov @ direction
    print("Variance along", direction, ":", variance)
    np.testing.assert_allclose(variance, weights @ (centred @ direction)**2)

# 9. Evaluate the zero-mean Gaussian density without forming an inverse.
print("\n=== Gaussian contours ===")
sigma = np.diag([4., 1.])


def density(x):
    distance_squared = x @ np.linalg.solve(sigma, x)
    return np.exp(-distance_squared / 2) / (2 * np.pi * np.sqrt(np.linalg.det(sigma)))


for x in np.array([[2, 0], [0, 1], [0, 2]]):
    print(x, density(x))
np.testing.assert_allclose(density(np.array([2, 0])), density(np.array([0, 1])))

# 10. Each experiment tests the same classifier on fresh cases.
print("\n=== Standard error of accuracy ===")
for size in (100, 400):
    accuracy = rng.binomial(size, 0.8, size=50_000) / size
    se = np.sqrt(0.8 * 0.2 / size)
    print("n:", size, "observed SD:", accuracy.std(), "predicted:", se)
