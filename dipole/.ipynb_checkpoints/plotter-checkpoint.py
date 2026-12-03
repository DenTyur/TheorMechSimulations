import warnings

import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

T = np.load("T.npy")

g = 9.8
m = 1
l1 = 1

v0_arr = np.linspace(0.05, 12, 1000)


def phi_m(v0):
    return np.arccos((m * l1**2 * v0**2 / 2 - m * g * l1) / (-m * g * l1))


v0 = np.sqrt(4 * g / l1)
print(v0)
print(m**2 / 2 * l1**2 * v0**2 - m * g * l1)
print((m**2 / 2 * l1**2 * v0**2 - m * g * l1) / (m * g * l1))
print(phi_m(v0))
# exit()


def T_1(v0):
    T_1 = None
    if v0 < 5:
        T_1 = 2 * np.pi * np.sqrt(l1 / g) * (1 + phi_m(v0) ** 2 / 16)
    return T_1


def T_2(v0):
    T_2 = None
    if 5.3 < v0 < 6.26:
        T_2 = 4 * np.sqrt(l1 / g) * np.log(8 / (np.pi - phi_m(v0)))
    return T_2


def T_3(v0):
    T_3 = None
    if 6.259 < v0 < 8:
        T_3 = np.sqrt(l1 / g) * np.log(
            32 * m * g * l1 / (m * l1 * v0**2 / 2 - 2 * m * g * l1)
        )
    return T_3


def T_4(v0):
    T_4 = None
    if 8 < v0 < 12:
        T_4 = (
            2
            * np.pi
            * np.sqrt(m * l1**2 / (2 * (m * l1**2 * v0**2 / 2 - m * g * l1)))
            * (1 + 3 * m * g * l1 / (16 * (m * l1**2 * v0**2 / 2 - m * g * l1)))
        )
    return T_4


T_1v = np.vectorize(T_1)
T_2v = np.vectorize(T_2)
T_3v = np.vectorize(T_3)
T_4v = np.vectorize(T_4)

fig, ax = plt.subplots()
ax.plot(v0_arr, T, color="blue", linewidth=2)
ax.plot(v0_arr, T_1v(v0_arr), color="red", linestyle="--", linewidth=3)
ax.plot(v0_arr, T_2v(v0_arr), color="orange", linestyle="--", linewidth=3)
ax.plot(v0_arr, T_3v(v0_arr), color="green", linestyle="--", linewidth=3)
ax.plot(v0_arr, T_4v(v0_arr), color="brown", linestyle="--", linewidth=3)
ax.set_xlabel(r"$\Omega_0$")
ax.set_ylabel(r"$T$")
# ax.grid()
plt.show()
