import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")

m = smp.symbols("m")
alpha = smp.symbols("alpha")
t = smp.symbols("t")

phi = smp.symbols(r"\varphi", cls=smp.Function)
r = smp.symbols(r"r", cls=smp.Function)

phi = phi(t)
r = r(t)

dphi = smp.diff(phi, t)
ddphi = smp.diff(dphi, t)

dr = smp.diff(r, t)
ddr = smp.diff(dr, t)

x = r * smp.cos(phi)
y = r * smp.sin(phi)

T = 1 / 2 * m * (dr**2 + r**2 * dphi**2)
U = -alpha / r ** (2)  # 1.15

L = T - U

Eq_of_motion_phi = smp.diff(L, phi) - smp.diff(smp.diff(L, dphi), t).simplify()
Eq_of_motion_r = smp.diff(L, r) - smp.diff(smp.diff(L, dr), t).simplify()

# sols = smp.solve([Eq_of_motion], (ddphi), simplify=False, rational=False)
sols = smp.solve(
    [Eq_of_motion_phi, Eq_of_motion_r], (ddphi, ddr), simplify=False, rational=False
)

ddphi_ddt_f = smp.lambdify((t, alpha, m, phi, dphi, r, dr), sols[ddphi])
ddr_ddt_f = smp.lambdify((t, alpha, m, phi, dphi, r, dr), sols[ddr])
dphi_dt_f = smp.lambdify(dphi, dphi)
dr_dt_f = smp.lambdify(dr, dr)


def dSdt(S, t, alpha, m):
    phi, dphi, r, dr = S
    return [
        dphi_dt_f(dphi),
        ddphi_ddt_f(t, alpha, m, phi, dphi, r, dr),
        dr_dt_f(dr),
        ddr_ddt_f(t, alpha, m, phi, dphi, r, dr),
    ]


Nt = 501
t = np.linspace(0, 70, Nt)
alpha = 1  # 1.05  # 1.12
m = 1

# phi_r_initial_arr = [[0, 1, 1.2, 0]]  # phi, dphi, r, dr
phi_r_initial_arr = [[0, 1, 1.2, 0]]  # phi, dphi, r, dr
for init in phi_r_initial_arr:
    ans = odeint(dSdt, init, t, args=(alpha, m))
    phi_arr = ans[:, 0]
    r_arr = ans[:, 2]
    plt.plot(r_arr * np.cos(phi_arr), r_arr * np.sin(phi_arr))
    plt.plot(init[2] * np.cos(init[0]), init[2] * np.sin(init[0]), "ro")
    plt.plot(0, 0, "go")
    # plt.plot(t, r_arr)
plt.gca().set_aspect("equal", adjustable="box")
plt.grid()
plt.show()

with h5py.File("infinit.hdf5", "w") as f:
    f.create_dataset("phi_arr", data=phi_arr)
    f.create_dataset("r_arr", data=r_arr)
    f.create_dataset("t", data=t)
    f.create_dataset("alpha", data=alpha)
    f.create_dataset("initial_state", data=[0, 1, 1.2, 0])
