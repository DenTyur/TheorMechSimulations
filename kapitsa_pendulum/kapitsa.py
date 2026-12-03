import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")
global m1, l1, a, omega, g

m1 = 1
l1 = 1
a = 0.2
omega = 100
g = 9.8

initial_state = [0.7 * np.pi, 0]  # phi1, phi2, dphi1, dphi2


def Lagrange_Equation(state, t):
    phi1, dphi1 = state

    def omg(t):
        alpha = 10
        return alpha * t

    def domg(t):
        alpha = 10
        return alpha

    der_phi1 = dphi1

    der_dphi1 = (
        a * (1 - np.exp(-t * 0.01)) / l1 *
        omega**2 * np.sin(omega * t) - g / l1
    ) * np.sin(phi1)

    return [der_phi1, der_dphi1]


Nt = 2501
t = np.linspace(0, 60, Nt)

state = odeint(Lagrange_Equation, initial_state, t)

phi1_arr = state[:, 0]
print(phi1_arr)

y0 = a * (1 - np.exp(-t * 0.01)) * np.sin(omega * t)

x1 = l1 * np.sin(phi1_arr)
y1 = y0 - l1 * np.cos(phi1_arr)


def animate(i):
    line.set_data([0 * x1[i], x1[i]], [y0[i], y1[i]])
    line2.set_data(x1[0:i], y1[0:i])
    line3.set_data(t[0:i], phi1_arr[0:i])


fig, ax = plt.subplots(ncols=2, nrows=1, figsize=(18, 8))

ax[0].plot([0], [0], "bo", markersize=10)
(line2,) = ax[0].plot([], [], "g-", linewidth=0.5)
(line,) = ax[0].plot([], [], "bo-", linewidth=10, markersize=20)
ax[0].set_ylim(-1.5, 1.5)
ax[0].set_xlim(-1.5, 1.5)
ax[0].get_xaxis().set_ticks([])
ax[0].get_yaxis().set_ticks([])
(line3,) = ax[1].plot([], [])
ax[1].set_ylim(-2 * np.pi, 2 * np.pi)
ax[1].set_xlim(t[0], t[-1])
ax[1].set_ylabel(r"$\theta~[rad]$")
ax[1].set_xlabel(r"$t~[sec]$")
# ax[0].spines["top"].set_visible(False)
# ax[0].spines["right"].set_visible(False)
# ax[0].spines["bottom"].set_visible(False)
# ax[0].spines["left"].set_visible(False)

anim = animation.FuncAnimation(fig, animate, frames=Nt - 1, interval=1)
plt.show()
# anim.save("kapitsa_test.gif", writer="pillow", fps=25)
