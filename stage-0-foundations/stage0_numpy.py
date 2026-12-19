"""Stage 0 companion exercises: foundations in NumPy.

Each section matches a section of the Stage 0 notes. Run with: python stage0_numpy.py
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def section(title):
    print(f"\n=== {title} ===")


# 1. Functions, composition, inverses
section("Functions")


def f(x):
    return x**2


def g(x):
    return 2 * x + 1


def g_inv(y):
    return (y - 1) / 2


print("(f o g)(1) =", f(g(1)), "  (g o f)(1) =", g(f(1)), "  -> order matters")
print("g_inv(g(3)) =", g_inv(g(3)))

relu = lambda z: np.maximum(0, z)
net = lambda x: relu(3 * x) - 2
print("tiny network at x = 2 and x = -1:", net(2), net(-1))


section("ReLU")
print("ReLU(5, 0.3, 0, -3) =", relu(np.array([5, 0.3, 0, -3])))
f1, f2, f3 = (lambda x: 3 * x), (lambda z: 2 * z - 1), (lambda h: -h + 4)
xs = np.array([-1.0, 0.0, 1.0, 2.0])
print("three linear layers:", f3(f2(f1(xs))), " = -6x + 5:", -6 * xs + 5)
print("|x| from ReLUs:", relu(xs) + relu(-xs))
bump = lambda x: relu(x) - 2 * relu(x - 1) + relu(x - 2)
print("bump at x = 0, 0.5, 1, 1.5, 2, 3:", bump(np.array([0, 0.5, 1, 1.5, 2, 3])))

# 2. Exponentials and logs
section("Exponentials and logs")
print("2^3 * 2^4 =", 2**3 * 2**4, "= 2^7 =", 2**7)
print("log2(8 * 4) =", np.log2(8 * 4), "= log2(8) + log2(4) =", np.log2(8) + np.log2(4))
print("change of base: log2(10) = ln(10)/ln(2) =", np.log(10) / np.log(2))
for n in [1, 10, 1000, 1_000_000]:
    print(f"(1 + 1/{n})^{n} = {(1 + 1 / n) ** n:.6f}", end="   ")
print("\ne =", np.e)

section("Underflow: why we use log-likelihoods")
probs = np.full(400, 0.1)
print("product of 400 x 0.1 =", np.prod(probs), " (underflowed to zero)")
print("sum of logs          =", np.sum(np.log(probs)))


# 3. Sigmoid and softmax, naive vs stable
section("Sigmoid and softmax")
sigmoid = lambda z: 1 / (1 + np.exp(-z))
print("sigmoid(0, 2, -2) =", sigmoid(np.array([0.0, 2.0, -2.0])))
print("check sigmoid(-z) = 1 - sigmoid(z):", np.isclose(sigmoid(-2), 1 - sigmoid(2)))


def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()


def softmax_stable(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


def logsumexp(z):
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m)))


z = np.array([1.0, 2.0, 3.0])
print("softmax(1, 2, 3)          =", softmax_stable(z))
big = np.array([1000.0, 1001.0, 1002.0])
with np.errstate(over="ignore", invalid="ignore"):
    print("naive softmax(1000, ...)  =", softmax_naive(big), " (overflow)")
print("stable softmax(1000, ...) =", softmax_stable(big))
print("logsumexp(1000, ...)      =", logsumexp(big))


# 4. Sums and products: loops vs vectorised
section("Sums and products")
x = np.array([2.0, 4.0, 6.0])
total = 0.0
for xi in x:
    total += xi
print("loop sum =", total, "  np.sum =", np.sum(x), "  mean =", np.mean(x))

w = np.array([1.0, -1.0, 2.0])
v = np.array([3.0, 5.0, 1.0])
print("dot product w.v =", sum(wi * vi for wi, vi in zip(w, v)), "=", w @ v)

y, y_hat = np.array([3.0, 5.0]), np.array([2.0, 7.0])
print("MSE =", np.mean((y - y_hat) ** 2))

double = sum(i + j for i in range(1, 3) for j in range(1, 4))
print("double sum of (i + j) =", double)

a, b = np.array([1.0, 2.0]), np.array([3.0, 4.0])
print("pitfall: sum(a*b) =", np.sum(a * b), " but sum(a)*sum(b) =", np.sum(a) * np.sum(b))

p = np.array([0.5, 0.4, 0.2])
print("log(prod p) =", np.log(np.prod(p)), "  sum(log p) =", np.sum(np.log(p)))


# 5. Sets
section("Sets")
A, B = {1, 2, 3}, {2, 3, 4}
print("A | B =", A | B, "  A & B =", A & B, "  2 in A:", 2 in A, "  {2,3} <= A:", {2, 3} <= A)


# 6. argmin vs min, and a proof checked numerically
section("argmin vs min")
thetas = np.linspace(0, 6, 601)
L = (thetas - 3) ** 2 + 1
print("min L =", L.min(), "  argmin L =", thetas[np.argmin(L)])

section("Induction formula, checked for n = 1..10")
print(all(sum(range(1, n + 1)) == n * (n + 1) // 2 for n in range(1, 11)))


# 7. Maximum likelihood for a coin: 3 heads, 2 tails
section("Maximum likelihood")
theta = np.linspace(0.01, 0.99, 99)
log_L = 3 * np.log(theta) + 2 * np.log(1 - theta)
for t in [0.5, 0.6, 0.7]:
    print(f"log L({t}) = {3 * np.log(t) + 2 * np.log(1 - t):.4f}")
print("grid argmax =", theta[np.argmax(log_L)], " (exact answer 3/5)")
