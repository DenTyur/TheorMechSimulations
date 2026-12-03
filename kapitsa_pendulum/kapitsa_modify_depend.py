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

N = 10
ys_in = 0 * np.ones((N, 2))
ys_in[:, 0] = np.linspace(0, np.pi * 0.75, N)
ys_in[1, 0] = 0.26
print(ys_in)


fig, ax = plt.subplots(figsize=(15, 9))
for y_in in ys_in:
    state = odeint(Lagrange_Equation, y_in, t)

    phi1_arr = state[:, 0]

    ax.plot(t, phi1_arr, linewidth=0.5)
ax.set_xlim(t[0], t[-1])
ax.set_xlabel(r"$t$", size=15)
ax.set_ylabel(r"$\varphi_0$", size=15)
ax.tick_params(axis="both", labelsize=15)
ax.yaxis.offsetText.set_fontsize(15)
ax.xaxis.offsetText.set_fontsize(15)
plt.show()
fig.savefig("depend.png")
