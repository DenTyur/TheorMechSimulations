import warnings

import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint, solve_ivp

warnings.filterwarnings("ignore")

m1 = smp.symbols("m1")
# l1 = smp.symbols("l1")
a = smp.symbols("a")
b = smp.symbols("b")
l1 = smp.symbols("l1")
omega = smp.symbols("omega")
g = smp.symbols("g")
t = smp.symbols("t")

phi = smp.symbols(r"\varphi", cls=smp.Function)

phi = phi(t)


dphi = smp.diff(phi, t)
ddphi = smp.diff(dphi, t)

# b = 6.26 * 0.7
tay = 0.001

x1 = (l1 + a * (1 - smp.exp(-tay * t**2)) * smp.cos(b * t)) * smp.sin(phi)
y1 = -(l1 + a * (1 - smp.exp(-tay * t**2)) * smp.cos(b * t)) * smp.cos(phi)

T = 1 / 2 * m1**2 * (smp.diff(x1, t) ** 2 + smp.diff(y1, t) ** 2)
U = m1 * g * y1
L = T - U

Eq_of_motion = smp.diff(L, phi) - smp.diff(smp.diff(L, dphi), t).simplify()

sols = smp.solve([Eq_of_motion], (ddphi), simplify=False, rational=False)

dzdt_f = smp.lambdify((t, g, a, b, omega, m1, l1, phi, dphi), sols[ddphi])
dphidt_f = smp.lambdify(dphi, dphi)


def dSdt(S, t, g, a, b, omega, m1, l1):
    phi, z = S
    return [dphidt_f(z), dzdt_f(t, g, a, b, omega, m1, l1, phi, z)]


def ivp_dSdt(t, S, g, a, b, omega, m1, l1):
    phi, z = S
    return [dphidt_f(z), dzdt_f(t, g, a, b, omega, m1, l1, phi, z)]


Nt = 1001
t = np.linspace(0, 100, Nt)
g = 9.8
m1 = 1
l1 = 1
a = 0.1
b = 6.26


# -----------------
v0 = 0  # 2 * np.sqrt(g / l1)
ans = odeint(dSdt, [0.1, v0], t, args=(g, a, b, omega, m1, l1))
phi1_arr = ans[:, 0]
d_phi1_arr = ans[:, 1]
# ans = solve_ivp(ivp_dSdt, [0, 20], [0, v0], args=(g, a, omega, m1, l1), rtol=1e-12)
# phi1_arr = ans.y[0]
# d_phi1_arr = ans.y[1]
plt.plot(t, phi1_arr)
plt.show()
plt.plot(phi1_arr, d_phi1_arr)
plt.show()
exit()
# -----------------


# v0_arr = np.linspace(0.05, 12, 10)
# v0_arr = np.arange(-10, 10) * 0.5 + 2 * np.sqrt(g / l1)
b_arr = np.arange(-10, 10) * 0.5 + 6.26  # np.linspace(1, 10, 20)
print(b_arr)
phi_max = np.zeros_like(b_arr)
# T = np.zeros_like(v0_arr)
for i in range(len(b_arr)):
    print(i)
    ans = odeint(dSdt, [0.1, 0], t, args=(g, a, b_arr[i], omega, m1, l1))

    phi1_arr = ans[:, 0]
    phi_max[i] = np.max(phi1_arr)
    # d_phi1_arr = ans[:, 1]
    # plt.plot(phi1_arr, d_phi1_arr, color="blue")

    # ind = 0
    # for k in range(len(phi1_arr) - 1):
    #     if (phi1_arr[k + 1] * phi1_arr[k] < 0) and (np.max(phi1_arr) < np.pi):
    #         ind += 1
    #     if phi1_arr[k] > 2 * np.pi:
    #         T[i] = t[k]
    #         break
    #     if ind == 2:
    #         T[i] = t[k]
    #         # plt.plot(t, phi1_arr)
    #         # plt.plot(t[k], phi1_arr[k], "ro-")
    #         # plt.show()
    #         break
    #
    # print(ind)

plt.plot(b_arr, phi_max)
plt.show()
exit()

plt.gca().set_xlim(-3, 10)
plt.show()
exit()
plt.plot(v0_arr, T)
plt.show()
np.save("T", T)
exit()

# ans = odeint(dSdt, [0, 6.25], t, args=(g, a, omega, m1, l1))
#
# phi1_arr = ans[:, 0]
#
# y0 = a * (1 - np.exp(-t * 0.01)) * np.sin(omega * t)
#
# x1 = l1 * np.sin(phi1_arr)
# y1 = y0 - l1 * np.cos(phi1_arr)
#
#
# def animate(i):
#     line.set_data([0 * x1[i], x1[i]], [y0[i], y1[i]])
#     line2.set_data(x1[0:i], y1[0:i])
#     line3.set_data(t[0:i], phi1_arr[0:i])
#
#
# fig, ax = plt.subplots(ncols=2, nrows=1, figsize=(18, 8))
#
# ax[0].plot([0], [0], "bo", markersize=10)
# (line2,) = ax[0].plot([], [], "g-", linewidth=0.5)
# (line,) = ax[0].plot([], [], "bo-", linewidth=10, markersize=20)
# ax[0].set_ylim(-1.5, 1.5)
# ax[0].set_xlim(-1.5, 1.5)
# ax[0].get_xaxis().set_ticks([])
# ax[0].get_yaxis().set_ticks([])
# (line3,) = ax[1].plot([], [])
# ax[1].set_ylim(-2 * np.pi, 2 * np.pi)
# ax[1].set_xlim(t[0], t[-1])
# ax[1].set_ylabel(r"$\theta~[rad]$")
# ax[1].set_xlabel(r"$t~[sec]$")
# # ax[0].spines["top"].set_visible(False)
# # ax[0].spines["right"].set_visible(False)
# # ax[0].spines["bottom"].set_visible(False)
# # ax[0].spines["left"].set_visible(False)
#
# anim = animation.FuncAnimation(fig, animate, frames=Nt - 1, interval=1)
# plt.show()
# # anim.save("pendulum.gif", writer="pillow", fps=25)
