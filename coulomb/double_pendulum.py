import warnings

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")
global m, alpha

m = 1
alpha = 1

initial_state = [0, 10, 10, 0]  # phi1, phi2, dphi1, dphi2


def Lagrange_Equation(state, t):
    r, phi, dr, dphi = state

    # система дифференциальных уравнений
    der_r = dr

    der_phi = dphi

    der_dr = r * dphi - alpha / (m * r**2)

    der_dphi = -2 * dr / r

    return [der_r, der_phi, der_dr, der_dphi]


Nt = 1001
t = np.linspace(0, 40, Nt)

state = odeint(Lagrange_Equation, initial_state, t)

r_arr = state[:, 0]
phi_arr = state[:, 1]


x = r_arr * np.cos(phi_arr)
y = r_arr * np.sin(phi_arr)

plt.plot(x, y)
plt.show()

# def animate(i):
#     line.set_data([0, x1[i], x2[i]], [0, y1[i], y2[i]])
#     line2.set_data(x1[0:i], y1[0:i])
#     line3.set_data(x2[0:i], y2[0:i])
#
#
# fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(10, 10))
#
# (line2,) = plt.plot([], [], "g-", linewidth=0.3)
# (line3,) = plt.plot([], [], "r-", linewidth=0.3)
# (line,) = plt.plot([], [], "bo-", linewidth=10, markersize=20)
# ax.set_ylim(-3.5, 3.5)
# ax.set_xlim(-3.5, 3.5)
# ax.get_xaxis().set_ticks([])
# ax.get_yaxis().set_ticks([])
# ax.spines["top"].set_visible(False)
# ax.spines["right"].set_visible(False)
# ax.spines["bottom"].set_visible(False)
# ax.spines["left"].set_visible(False)
# anim = animation.FuncAnimation(fig, animate, frames=Nt - 1, interval=50)
# plt.show()
# anim.save("dbl_pen.gif", writer="pillow", fps=25)
