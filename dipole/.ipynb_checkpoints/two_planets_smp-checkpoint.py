import warnings

import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")

m0 = smp.symbols("m0")
m1 = smp.symbols("m1")
m2 = smp.symbols("m2")
k = smp.symbols("k")
t = smp.symbols("t")
omega = smp.symbols(r"\omega")

phi2 = smp.symbols(r"\varphi_2", cls=smp.Function)
r2 = smp.symbols(r"r_2", cls=smp.Function)

phi1 = smp.symbols(r"\varphi_1", cls=smp.Function)
r1 = smp.symbols(r"r_1", cls=smp.Function)

phi2 = phi2(t)
r2 = r2(t)

phi1 = phi1(t)
r1 = r1(t)

dphi2 = smp.diff(phi2, t)
ddphi2 = smp.diff(dphi2, t)
dr2 = smp.diff(r2, t)
ddr2 = smp.diff(dr2, t)

dphi1 = smp.diff(phi1, t)
ddphi1 = smp.diff(dphi1, t)
dr1 = smp.diff(r1, t)
ddr1 = smp.diff(dr1, t)

x2 = r2 * smp.cos(phi2)
y2 = r2 * smp.sin(phi2)

x1 = r1 * smp.cos(phi1)
y1 = r1 * smp.sin(phi1)

T1 = 1 / 2 * m1 * (smp.diff(x1, t) ** 2 + smp.diff(y1, t) ** 2)
T2 = 1 / 2 * m2 * (smp.diff(x2, t) ** 2 + smp.diff(y2, t) ** 2)

U1 = -k * m0 * m1 / r1
U2 = -k * m0 * m2 / r2

U12 = -k * m1 * m2 / smp.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

L = T1 + T2 - U1 - U2 - U12

Eq_of_motion_phi1 = smp.diff(
    L, phi1) - smp.diff(smp.diff(L, dphi1), t).simplify()
Eq_of_motion_r1 = smp.diff(L, r1) - smp.diff(smp.diff(L, dr1), t).simplify()
Eq_of_motion_phi2 = smp.diff(
    L, phi2) - smp.diff(smp.diff(L, dphi2), t).simplify()
Eq_of_motion_r2 = smp.diff(L, r2) - smp.diff(smp.diff(L, dr2), t).simplify()

sols = smp.solve(
    [Eq_of_motion_phi1, Eq_of_motion_r1, Eq_of_motion_phi2, Eq_of_motion_r2],
    (ddphi1, ddr1, ddphi2, ddr2),
    simplify=False,
    rational=False,
)


dz_phi1_dt_f = smp.lambdify(
    (t, k, m0, m1, m2, phi1, dphi1, r1, dr1,
     phi2, dphi2, r2, dr2), sols[ddphi1]
)
dphi1_dt_f = smp.lambdify(dphi1, dphi1)

dz_r1_dt_f = smp.lambdify(
    (t, k, m0, m1, m2, phi1, dphi1, r1, dr1, phi2, dphi2, r2, dr2), sols[ddr1]
)
dr1_dt_f = smp.lambdify(dr1, dr1)
# ---------------------------------#---------------------------------#---------------------------------
dz_phi2_dt_f = smp.lambdify(
    (t, k, m0, m1, m2, phi1, dphi1, r1, dr1,
     phi2, dphi2, r2, dr2), sols[ddphi2]
)
dphi2_dt_f = smp.lambdify(dphi2, dphi2)

dz_r2_dt_f = smp.lambdify(
    (t, k, m0, m1, m2, phi1, dphi1, r1, dr1, phi2, dphi2, r2, dr2), sols[ddr2]
)
dr2_dt_f = smp.lambdify(dr2, dr2)


def dSdt(S, t, k, m0, m1, m2):
    phi1, z_phi1, r1, z_r1, phi2, z_phi2, r2, z_r2 = S
    return [
        dphi1_dt_f(z_phi1),
        dz_phi1_dt_f(t, k, m0, m1, m2, phi1, z_phi1,
                     r1, z_r1, phi2, z_phi2, r2, z_r2),
        dr1_dt_f(z_r1),
        dz_r1_dt_f(t, k, m0, m1, m2, phi1, z_phi1,
                   r1, z_r1, phi2, z_phi2, r2, z_r2),
        dphi2_dt_f(z_phi2),
        dz_phi2_dt_f(t, k, m0, m1, m2, phi1, z_phi1,
                     r1, z_r1, phi2, z_phi2, r2, z_r2),
        dr2_dt_f(z_r2),
        dz_r2_dt_f(t, k, m0, m1, m2, phi1, z_phi1,
                   r1, z_r1, phi2, z_phi2, r2, z_r2),
    ]


# m0 = 100
# m1 = 10
# m2 = 1
# r1 = 0.5
# k = 0.005
# omega = 10
#
#
# phi_r_initial_arr = [[0, 0.8, 1, 0]]  # phi, dphi, r, dr
#

Nt = 551
t = np.linspace(0, 90, Nt)

m0 = 1
m1 = 0.01
m2 = 0.001
k = 1

eps = 0.3
r0 = 2.5 * (1 - eps)
phi0 = np.sqrt((1 + eps) / r0**3)
print(r0)
print(phi0)  # 0.4342977555392064
# phi, dphi, r, dr
r1 = 1
omega1 = 1 / np.sqrt(r1**3)
print(r1, omega1)
phi_r_initial_arr = [[np.pi / 2, omega1, r1, 0, 0, phi0, r0, 0]]

# print(dSdt(phi_r_initial_arr[0], 1, k, m0, m1, m2, r1, omega))
# exit()
for init in phi_r_initial_arr:
    ans = odeint(dSdt, init, t, args=(k, m0, m1, m2))
    phi1_arr = ans[:, 0]
    r1_arr = ans[:, 2]
    phi2_arr = ans[:, 4]
    r2_arr = ans[:, 6]
    plt.plot(r1_arr * np.cos(phi1_arr), r1_arr * np.sin(phi1_arr), color="red")
    plt.plot(init[2] * np.cos(init[0]), init[2] * np.sin(init[0]), "ro")
    plt.plot(r2_arr * np.cos(phi2_arr), r2_arr *
             np.sin(phi2_arr), color="blue")
    plt.plot(init[6] * np.cos(init[4]), init[6] * np.sin(init[4]), "bo")
    plt.plot(0, 0, "go")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid()
    plt.show()

    # plt.plot(t, r1_arr)
    # plt.axvline(x=np.pi * 2)
    # plt.axvline(x=np.pi * 4)
    # plt.axvline(x=np.pi * 6)
    # plt.plot(t, np.mod(phi_arr, 2 * np.pi))
    # plt.show()

#
# ans = odeint(dSdt, [0, phi0, r0, 0], t, args=(k, m0, 0, m2, r1, omega))
# phi_arr = ans[:, 0]
# r_arr = ans[:, 2]
# plt.plot(t, r_arr)
#
# ans = odeint(dSdt, [0, phi0, r0, 0], t, args=(k, m0, 0.01, m2, r1, omega))
# phi_arr = ans[:, 0]
# r_arr = ans[:, 2]
# plt.plot(t, r_arr)
# plt.show()
