import warnings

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

x = smp.symbols(r"x", cls=smp.Function)
y = smp.symbols(r"y", cls=smp.Function)

x = x(t)
y = y(t)

dx = smp.diff(x, t)
ddx = smp.diff(dx, t)

dy = smp.diff(y, t)
ddy = smp.diff(dy, t)

T = 1 / 2 * m * (dy**2 + dx**2)
U = -alpha / y

L = T - U

Eq_of_motion_x = smp.diff(L, x) - smp.diff(smp.diff(L, dx), t).simplify()
Eq_of_motion_y = smp.diff(L, y) - smp.diff(smp.diff(L, dy), t).simplify()

sols = smp.solve(
    [Eq_of_motion_x, Eq_of_motion_y], (ddx, ddy), simplify=False, rational=False
)

ddx_ddt_f = smp.lambdify((t, alpha, m, x, dx, y, dy), sols[ddx])
ddy_ddt_f = smp.lambdify((t, alpha, m, x, dx, y, dy), sols[ddy])
dx_dt_f = smp.lambdify(dx, dx)
dy_dt_f = smp.lambdify(dy, dy)


def dSdt(S, t, alpha, m):
    x, dx, y, dy = S
    return [
        dx_dt_f(dx),
        ddx_ddt_f(t, alpha, m, x, dx, y, dy),
        dy_dt_f(dy),
        ddy_ddt_f(t, alpha, m, x, dx, y, dy),
    ]


Nt = 10001
t = np.linspace(0, 400, Nt)
alpha = 1
m = 1

x_y_initial_arr = [[1, 0, 0, 1]]  # x, dx, y, dy
for init in x_y_initial_arr:
    ans = odeint(dSdt, init, t, args=(alpha, m))
    x_arr = ans[:, 0]
    y_arr = ans[:, 2]
    plt.plot(x_arr, y_arr)
    plt.plot(init[0], init[2], "ro")
    # plt.plot(t, r_arr)
plt.gca().set_aspect("equal")
plt.grid()
plt.show()
