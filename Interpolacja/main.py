
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange

X = np.array([-1, 0, 1, 2], dtype=float)
Y = np.array([0, 1, 2, 9], dtype=float)
n = len(X)

# Metoda Lagrange'a
def lagrange_wlasny(x):
    p = 0
    for i in range(n):
        L = Y[i]
        for j in range(n):
            if i != j:
                L = L * (x - X[j]) / (X[i] - X[j])
        p = p + L
    return p

# Metoda Newtona
def newton(x):
    b = Y.copy()
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            b[i] = (b[i] - b[i-1]) / (X[i] - X[i-j])
    p = b[-1]
    for i in range(n - 2, -1, -1):
        p = b[i] + (x - X[i]) * p
    return p

# Metoda Neville'a
def neville(x):
    p = list(Y)
    for j in range(1, n):
        for i in range(n - j):
            p[i] = ((x - X[i]) * p[i+1] - (x - X[i+j]) * p[i]) / (X[i+j] - X[i])
    return p[0]

# Sprawdzenie wyników
x = np.linspace(-1.25, 2.25, 500)
scipy_p = lagrange(X, Y)

for f in [lagrange_wlasny, newton, neville]:
    print(f.__name__, "P(0.5) =", f(0.5))
    print("Węzły:", f(X), np.allclose(f(X), Y))
    print("Zgodność z SciPy:", np.allclose(f(x), scipy_p(x)))

# Wykres
plt.plot(x, lagrange_wlasny(x), label="Lagrange")
plt.plot(x, newton(x), "--", label="Newton")
plt.plot(x, neville(x), ":", label="Neville")
plt.scatter(X, Y, color="red", label="Węzły", zorder=3)
plt.xlabel("x")
plt.ylabel("P(x)")
plt.title("Interpolacja wielomianowa")
plt.grid()
plt.legend()
plt.show()
