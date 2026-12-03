import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")
global m1, l1, a, omega, g

m1 = 1
l1 = 2
a = 1
omega = 2
g = 9.8

initial_state = [np.pi / 2, 0]  # phi1, phi2, dphi1, dphi2


def Lagrange_Equation(state, t):
    phi1, dphi1 = state

    der_phi1 = dphi1

    der_dphi1 = a / l1 * omega**2 * np.cos(phi1 - omega * t) - g / l1 * np.sin(phi1)

    return [der_phi1, der_dphi1]


Nt = 1001
t = np.linspace(0, 40, Nt)

state = odeint(Lagrange_Equation, initial_state, t)

phi1_arr = state[:, 0]

x0 = a * np.cos(omega * t)
y0 = a * np.sin(omega * t)

x1 = x0 + l1 * np.sin(phi1_arr)
y1 = y0 - l1 * np.cos(phi1_arr)


def animate(i):
    line.set_data([x0[i], x1[i]], [y0[i], y1[i]])
    line2.set_data(x1[0:i], y1[0:i])


fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(10, 10))

(line2,) = plt.plot([], [], "g-", linewidth=0.5)
(line,) = plt.plot([], [], "bo-", linewidth=10, markersize=20)
t_circ = np.linspace(0, 2 * np.pi / omega, 100)
ax.plot(a * np.cos(omega * t_circ), a * np.sin(omega * t_circ), "b", linewidth=5)
ax.set_ylim(-3.5, 3.5)
ax.set_xlim(-3.5, 3.5)
ax.get_xaxis().set_ticks([])
ax.get_yaxis().set_ticks([])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.spines["left"].set_visible(False)
anim = animation.FuncAnimation(fig, animate, frames=Nt - 1, interval=50)
# plt.show()
anim.save("circ_pen.gif", writer="pillow", fps=25)
