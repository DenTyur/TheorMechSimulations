import warnings

import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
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

initial_state = [0.2 * np.pi, 0]  # phi1, phi2, dphi1, dphi2

# a_s = smp.symbols("a_s")
# omegas = smp.symbols("omegas")
ts = smp.symbols("ts")

y0s = smp.symbols(r"y0s", cls=smp.Function)

y0s = 0 * ts
x0s = a * (1 - smp.exp(-ts * 0.01)) * smp.sin(omega * ts)

dy0s = smp.diff(y0s, ts)
ddy0s = smp.diff(dy0s, ts)


y_0 = smp.lambdify(ts, y0s)
dy_0 = smp.lambdify(ts, dy0s)
ddy_0 = smp.lambdify(ts, ddy0s)


dx0s = smp.diff(x0s, ts)
ddx0s = smp.diff(dx0s, ts)


x_0 = smp.lambdify(ts, x0s)
dx_0 = smp.lambdify(ts, dx0s)
ddx_0 = smp.lambdify(ts, ddx0s)


def Lagrange_Equation(state, t):
    phi, dphi = state

    dy0 = dy_0(t)
    ddy0 = ddy_0(t)

    dx0 = dx_0(t)
    ddx0 = ddx_0(t)

    der_phi1 = dphi

    der_dphi1 = (
        dphi / l1 * (-dx0 * np.sin(phi) + dy0 * np.cos(phi))
        - g / l1 * np.sin(phi)
        - 1
        / l1
        * (
            ddx0 * np.cos(phi)
            - dx0 * dphi * np.sin(phi)
            + ddy0 * np.sin(phi)
            + dy0 * dphi * np.cos(phi)
        )
    )

    return [der_phi1, der_dphi1]


Nt = 2501
t = np.linspace(0, 60, Nt)

state = odeint(Lagrange_Equation, initial_state, t)

phi1_arr = state[:, 0]
print(phi1_arr)

y_0v = np.vectorize(y_0)
x_0v = np.vectorize(x_0)
y0 = y_0v(t)
x0 = x_0v(t)

x1 = x0 + l1 * np.sin(phi1_arr)
y1 = y0 - l1 * np.cos(phi1_arr)


def animate(i):
    line.set_data([x0[i], x1[i]], [y0[i], y1[i]])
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
# anim.save("kapitsa_x_07.gif", writer="pillow", fps=25)
