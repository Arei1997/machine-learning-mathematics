"""Stage 4: run python stage4_numpy.py with NumPy installed."""
import numpy as np

rng = np.random.default_rng(42)
np.set_printoptions(precision=5, suppress=True)

# 1-2. Exact sequence versus count
print("\n=== Coin MLE ===")
grid = np.arange(1, 100_000) / 100_000
log_likelihood = 3 * np.log(grid) + 2 * np.log1p(-grid)
for log_data in (log_likelihood, log_likelihood + np.log(10)):
    mle = grid[np.argmax(log_data)]
    print("MLE:", mle, "maximum likelihood:", np.exp(log_data.max()))
    np.testing.assert_allclose(mle, 3/5)

# 3. Same sample, two variance estimates
print("\n=== Gaussian MLE ===")
data = np.array([1., 2., 3.])
sse = np.sum((data - data.mean())**2)
print("Mean:", data.mean())
for ddof in (0, 1):
    estimate = sse / (len(data) - ddof)
    print("ddof:", ddof, "variance:", estimate)
    np.testing.assert_allclose(estimate, data.var(ddof=ddof))

# 4-5. A Beta(2, 2) prior and equally spaced grid points.
# Normalising by the sum gives approximate probability mass per grid cell.
print("\n=== MAP and posterior prediction ===")
log_prior = np.log(grid) + np.log1p(-grid)  # additive constants cancel
log_posterior = log_likelihood + log_prior
mass = np.exp(log_posterior - log_posterior.max())
mass /= mass.sum()
mode = grid[mass.argmax()]
predictive = mass @ grid
two_heads = mass @ (grid**2)
print("Mode:", mode, "P(next head):", predictive, "P(next two heads):", two_heads)
np.testing.assert_allclose([mode, predictive, two_heads], [4/7, 5/9, 1/3], atol=1e-5)

# 6. Change theta and n. Does shrinkage reduce squared error?
print("\n=== Repeated sampling ===")
theta, n = 0.6, 5
heads = rng.binomial(n, theta, size=100_000)
mle = heads / n
map_estimate = (heads + 1) / (n + 2)
for name, estimates in (("MLE", mle), ("MAP", map_estimate)):
    bias = estimates.mean() - theta
    mse = np.mean((estimates - theta)**2)
    print(name, "bias:", bias, "variance:", estimates.var(), "MSE:", mse)
    np.testing.assert_allclose(mse, bias**2 + estimates.var())

# 7. These intervals use different datasets, as in the notes.
print("\n=== Uncertainty ===")
credible = grid[np.searchsorted(np.cumsum(mass), [0.025, 0.975])]
print("Coin: equal-tailed 95% credible interval:", credible)
accuracy = 320 / 400
se = np.sqrt(accuracy * (1 - accuracy) / 400)
print("Accuracy: approximate 95% confidence interval:", accuracy + np.array([-1, 1])*1.96*se)

# 8-9. Compare direct solutions with least squares on an augmented dataset.
# Appending penalty rows R and zero targets adds ||R @ w||^2 to the loss.
print("\n=== The three-point line ===")
A = np.array([[1, 0], [1, 1], [1, 2]])
y = np.array([1., 2., 2.])
fit = np.linalg.lstsq(A, y, rcond=None)[0]
print("Least squares:", fit, "noise variance MLE:", np.mean((y - A @ fit)**2))
np.testing.assert_allclose(fit, [7/6, 1/2])
for R in (np.eye(2), np.diag([0., 1.])):
    w = np.linalg.solve(A.T @ A + R.T @ R, A.T @ y)
    augmented = np.vstack([A, R])
    targets = np.concatenate([y, np.zeros(2)])
    np.testing.assert_allclose(w, np.linalg.lstsq(augmented, targets, rcond=None)[0])
    print("Penalty diagonal:", R.diagonal(), "intercept and slope:", w)

# 10. Compare probabilities of the observed labels with a logit calculation.
print("\n=== Binary cross-entropy ===")
labels = np.array([1, 0, 1])
for p in (np.array([0.9, 0.2, 0.4]), np.array([0.9, 0.2, 0.01])):
    true_prob = np.where(labels == 1, p, 1 - p)
    scores = np.log(p) - np.log1p(-p)
    loss = np.mean(np.logaddexp(0, scores) - labels * scores)
    np.testing.assert_allclose(loss, -np.log(true_prob).mean())
    print("Accuracy:", np.mean((p >= 0.5) == labels), "loss:", loss)
