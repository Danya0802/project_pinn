import numpy as np
import matplotlib.pyplot as plt

t = np.linspace(0, 100, 15900)

x = np.cos(t)
v = -np.sin(t)

"""
plt.plot(t, x)
plt.show()
plt.plot(t, v)
plt.show()
"""
xn = [i for i in range(15900)]
vn = [i for i in range(15900)]
xn[0], vn[0] = 1, 0
delta_t = t[1]-t[0]
En = [0.5]
for i in range(1, 15900):
    xn[i] = xn[i-1] + delta_t * vn[i-1]
    vn[i] = vn[i-1] - delta_t * xn[i-1]
    En += [0.5*(xn[i]**2 + vn[i]**2)]
"""
plt.plot(x, v)
plt.plot(xn, vn)
plt.show()
"""
"""
plt.plot(t, En)
plt.show()
plt.plot(x, v)
plt.show()
"""
