import matplotlib.pyplot as plt
import numpy as np

global a, omega, lenth

# начальные условия
v0 = np.linspace(0.1, 2, 10)
x0 = 0.5

# шаг сетки
dx = 0.01
dt = 0.1

# движение стенки
a = 0.1
omega = 0.01
lenth = 1


def l(t):
    return lenth + a * np.sin(omega * t)


def V(t):
    return a * omega * np.cos(omega * t)


class motion(object):
    def __init__(self, x0, v0, dt, dx, l, V):
        self.x = x0
        self.v = v0
        self.t = 0
        self.dt = dt
        self.dx = dx
        self.l = l
        self.V = V

    def time_step(self):
        self.x += self.v * self.dt
        self.t += self.dt

        # отражение от стенки
        if self.x > self.l(self.t):
            self.v = -self.v + 2 * self.V(self.t)

        # отражение от покоящейся стенки
        if self.x < 0:
            self.v = -self.v


fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
ax = ax.flatten()
omega_arr = [0, 0.001, 0.01, 0.5, 5, 15]
N_arr = [100, 100000, 100000, 1000, 1000, 5000]
a = 0.05
for k in range(6):
    print(k)
    omega = omega_arr[k]
    for i in range(len(v0)):
        move = motion(x0, v0[i], dt, dx, l, V)

        N = N_arr[k]
        x_arr = np.zeros(N)
        v_arr = np.zeros(N)
        t_arr = np.zeros(N)
        for i in range(N):
            x_arr[i] = move.x
            v_arr[i] = move.v
            t_arr[i] = move.t

            move.time_step()

        ax[k].plot(np.pi * np.abs(v_arr) * t_arr / lenth, np.abs(v_arr))
        ax[k].axhline(2, color="black", linestyle="--")
        ax[k].axhline(0.1, color="black", linestyle="--")
        ax[k].set_title(f"a={a}, omega={omega}")
        ax[k].set(xlabel="угол", ylabel="скорость")

plt.show()
