import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
import sympy as smp
from matplotlib import animation
from matplotlib.animation import PillowWriter
from scipy.integrate import odeint

warnings.filterwarnings("ignore")

with h5py.File("precession.hdf5", "r") as f:
    precession_phi_arr = f["phi_arr"][:]
    precession_r_arr = f["r_arr"][:]
    init = f["initial_state"][:]
    t = f["t"][:]
    # precession_alpha = f["alpha"][:]

with h5py.File("infinit.hdf5", "r") as f:
    infinit_phi_arr = f["phi_arr"][:]
    infinit_r_arr = f["r_arr"][:]
    # ellipse_alpha = f["alpha"][:]

with h5py.File("ellipse.hdf5", "r") as f:
    ellipse_phi_arr = f["phi_arr"][:]
    ellipse_r_arr = f["r_arr"][:]

with h5py.File("falling.hdf5", "r") as f:
    falling_phi_arr = f["phi_arr"][:]
    falling_r_arr = f["r_arr"][:]
#     falling_alpha = f["alpha"]
#
# print(falling_alpha)
# exit()
#
# plt.plot(
#     precession_r_arr * np.cos(precession_phi_arr),
#     precession_r_arr * np.sin(precession_phi_arr),
#     "b-",
#     linewidth="3",
#     markersize="10",
# )
# plt.plot(
#     ellipse_r_arr * np.cos(ellipse_phi_arr),
#     ellipse_r_arr * np.sin(ellipse_phi_arr),
#     "r-",
#     linewidth="3",
#     markersize="10",
# )
# plt.plot(
#     falling_r_arr * np.cos(falling_phi_arr),
#     falling_r_arr * np.sin(falling_phi_arr),
#     color="orange",
#     linewidth="5",
#     markersize="10",
# )
plt.plot(
    infinit_r_arr * np.cos(infinit_phi_arr),
    infinit_r_arr * np.sin(infinit_phi_arr),
    "b-",
    linewidth="3",
    markersize="10",
)
plt.plot([0], [0], "ro")
plt.plot(init[2] * np.cos(init[0]), init[2] * np.sin(init[0]), "ro", markersize=10)
plt.gca().set_aspect("equal", adjustable="box")
plt.gca().set_xlim(-4, 4.5)
plt.gca().set_ylim(-2.5, 16.5)
plt.show()


def get_x(r, phi):
    return r * np.cos(phi)


def get_y(r, phi):
    return r * np.sin(phi)


def animate(i):
    # line11.set_data(
    #     get_x(ellipse_r_arr, ellipse_phi_arr)[0:i],
    #     get_y(ellipse_r_arr, ellipse_phi_arr)[0:i],
    # )
    # line1.set_data(
    #     get_x(ellipse_r_arr, ellipse_phi_arr)[i],
    #     get_y(ellipse_r_arr, ellipse_phi_arr)[i],
    # )

    # line22.set_data(
    #     get_x(falling_r_arr, falling_phi_arr)[0:i],
    #     get_y(falling_r_arr, falling_phi_arr)[0:i],
    # )
    # line2.set_data(
    #     get_x(falling_r_arr, falling_phi_arr)[i],
    #     get_y(falling_r_arr, falling_phi_arr)[i],
    # )

    # line33.set_data(
    #     get_x(precession_r_arr, precession_phi_arr)[0:i],
    #     get_y(precession_r_arr, precession_phi_arr)[0:i],
    # )
    # line3.set_data(
    #     get_x(precession_r_arr, precession_phi_arr)[i],
    #     get_y(precession_r_arr, precession_phi_arr)[i],
    # )
    #
    #
    line44.set_data(
        get_x(infinit_r_arr, infinit_phi_arr)[0:i],
        get_y(infinit_r_arr, infinit_phi_arr)[0:i],
    )
    line4.set_data(
        get_x(infinit_r_arr, infinit_phi_arr)[i],
        get_y(infinit_r_arr, infinit_phi_arr)[i],
    )


fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(9, 8))

ax.plot([0], [0], "bo", markersize=15)
# (line11,) = ax.plot([], [], "r-", linewidth=3)
# (line1,) = ax.plot([], [], "bo-", linewidth=10, markersize=15)
(line44,) = ax.plot([], [], "r-", linewidth=3)
(line4,) = ax.plot([], [], "bo-", linewidth=10, markersize=10)
# (line33,) = ax.plot([], [], "b-", linewidth=3)
# (line3,) = ax.plot([], [], "ro-", linewidth=10, markersize=15)
ax.set_xlim(-8, 8)
ax.set_ylim(-2.5, 16.5)
ax.set_aspect("equal", adjustable="box")
ax.grid()
# ax[0].get_xaxis().set_ticks([])
# ax[0].get_yaxis().set_ticks([])
# ax[0].spines["top"].set_visible(False)
# ax[0].spines["right"].set_visible(False)
# ax[0].spines["bottom"].set_visible(False)
# ax[0].spines["left"].set_visible(False)

anim = animation.FuncAnimation(fig, animate, frames=len(t) - 1, interval=1)
plt.show()
# anim.save("pendulum.gif", writer="pillow", fps=25)
