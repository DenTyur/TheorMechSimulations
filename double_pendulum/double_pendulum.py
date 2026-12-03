import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")
global m1, m2, l1, l2, g

m1 = 1
m2 = 1
l1 = 2
l2 = 1
g = 9.8

initial_state = [np.pi / 2, np.pi / 2, 0, 0]  # phi1, phi2, dphi1, dphi2


def Lagrange_Equation(state, t):
    phi1, phi2, dphi1, dphi2 = state

    # вспомогательные величины
    A1 = (m1 + m2) * l1**2
    A2 = m2 * l2**2
    B = m2 * l1 * l2 * np.cos(phi1 - phi2)
    C1 = (
        -m2 * l1 * l2 * dphi1 * dphi2 * np.sin(phi1 - phi2)
        - (m1 + m2) * g * l1 * np.sin(phi1)
        + m2 * l1 * l2 * dphi2 * np.sin(phi1 - phi2) * (dphi1 - dphi2)
    )
    C2 = (
        m2 * l1 * l2 * dphi1 * dphi2 * np.sin(phi1 - phi2)
        - m2 * g * l2 * np.sin(phi2)
        + m2 * l1 * l2 * dphi1 * np.sin(phi1 - phi2) * (dphi1 - dphi2)
    )

    # система дифференциальных уравнений
    der_phi1 = dphi1

    der_phi2 = dphi2

    der_dphi1 = (C2 * B - A2 * C1) / (B**2 - A1 * A2)

    der_dphi2 = 1 / B * (C1 - A1 * der_dphi1)

    return [der_phi1, der_phi2, der_dphi1, der_dphi2]


Nt = 1001
t = np.linspace(0, 40, Nt)

state = odeint(Lagrange_Equation, initial_state, t)

phi1_arr = state[:, 0]
phi2_arr = state[:, 1]


x1 = l1 * np.sin(phi1_arr)
y1 = -l1 * np.cos(phi1_arr)

x2 = l1 * np.sin(phi1_arr) + l2 * np.sin(phi2_arr)
y2 = -l1 * np.cos(phi1_arr) - l2 * np.cos(phi2_arr)


def animate(i):
    line.set_data([0, x1[i], x2[i]], [0, y1[i], y2[i]])
    line2.set_data(x1[0:i], y1[0:i])
    line3.set_data(x2[0:i], y2[0:i])


fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(10, 10))

(line2,) = plt.plot([], [], "g-", linewidth=0.3)
(line3,) = plt.plot([], [], "r-", linewidth=0.3)
(line,) = plt.plot([], [], "bo-", linewidth=10, markersize=20)
ax.set_ylim(-3.5, 3.5)
ax.set_xlim(-3.5, 3.5)
ax.get_xaxis().set_ticks([])
ax.get_yaxis().set_ticks([])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)
anim = animation.FuncAnimation(fig, animate, frames=Nt - 1, interval=50)
plt.show()
anim.save("dbl_pen.gif", writer="pillow", fps=25)
