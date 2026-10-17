
import numpy as np
import matplotlib.pyplot as plt

# Dane
x = np.array([-1, 0, 1, 2], dtype=float)
y = np.array([0, 1, 2, 9], dtype=float)


# 1. Metoda Lagrange'a
def lagrange(x, y, t):
    wynik = 0.0

    for i in range(len(x)):
        iloczyn = y[i]

        for j in range(len(x)):
            if i != j:
                iloczyn *= (t - x[j]) / (x[i] - x[j])

        wynik += iloczyn

    return wynik


# 2. Metoda Newtona
def newton(x, y, t):
    n = len(x)
    a = y.copy()

    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            a[i] = (a[i] - a[i - 1]) / (x[i] - x[i - j])

    wynik = a[n - 1]

    for i in range(n - 2, -1, -1):
        wynik = wynik * (t - x[i]) + a[i]

    return wynik


# 3. Metoda Neville'a
def neville(x, y, t):
    p = y.copy()
    n = len(x)

    for j in range(1, n):
        for i in range(n - j):
            p[i] = (
                (t - x[i + j]) * p[i]
                + (x[i] - t) * p[i + 1]
            ) / (x[i] - x[i + j])

    return p[0]


# Sprawdzenie wyników
print("Sprawdzenie interpolacji:")

for i in range(len(x)):
    print(
        x[i],
        lagrange(x, y, x[i]),
        newton(x, y, x[i]),
        neville(x, y, x[i])
    )

# Wykres
xx = np.linspace(-1, 2, 200)

plt.scatter(x, y, color="red", label="Dane")
plt.plot(xx, [lagrange(x, y, t) for t in xx],
         label="Lagrange")
plt.plot(xx, [newton(x, y, t) for t in xx],
         "--", label="Newton")
plt.plot(xx, [neville(x, y, t) for t in xx],
         ":", label="Neville")

plt.xlabel("x")
plt.ylabel("P(x)")
plt.title("Interpolacja wielomianowa")
plt.legend()
plt.grid()
plt.show()
